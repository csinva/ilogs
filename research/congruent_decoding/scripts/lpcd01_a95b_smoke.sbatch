#!/usr/bin/env bash
# Smoke test + throughput/MFU probe for Qwen3.8-2.4T-A95B-FP8 on 5 H100 nodes (TP8 x PP5, EP8 inside each stage).
# Starts the multi-node vLLM server as a background srun step, waits for /health, runs research/congruent_decoding/bench_server.py
# (one logprob check, then a short concurrency sweep), samples GPU utilization on every node, then exits so the
# nodes are released right away. Submit from logpile/:  sbatch research/congruent_decoding/scripts/lpcd01_a95b_smoke.sbatch
#SBATCH --job-name=lpcd01-a95b-smoke
#SBATCH --partition=P4
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data/chandan.singh/misc/logpile/reports/slurm_scripts/slurm_logs/%x_%j.out
set -euo pipefail
LC=/data/chandan.singh/misc/logpile
export SQSH="${SQSH:-/data19/chengchengpei/vllm-openai-v0.31.0.sqsh}"
export MODEL_PATH="${MODEL_PATH:-/data20/chandan.singh/models/Qwen3.8-2.4T-A95B-FP8}"
export HF_HOME=/data20/chandan.singh/.cache/huggingface VLLM_CACHE_ROOT=/data20/chandan.singh/.cache/vllm-0.31.0
export IFACE_NAME="${IFACE_NAME:-ens7}" PORT="${PORT:-8000}" LOAD_THREADS="${LOAD_THREADS:-16}"
export RUN_DIR="${RUN_DIR:-/data20/chandan.singh/runs/lpcd01_a95b_smoke/${SLURM_JOB_ID}}"
# Job 2646303 (GMU 0.90, MBT 16384) failed: the 19-layer stages had -0.5 GiB for KV (59.8 GiB weights + ~11.5 GiB overhead).
# Now GMU 0.95 + MBT 8192; if the engine still dies during startup, retry in the same allocation with each FALLBACKS entry
# appended (fp8 KV doubles KV capacity), so a config failure does not cost another multi-hour queue wait.
FALLBACKS=("" "--kv-cache-dtype fp8")
# 92 layers over 5 stages; stages 0 and 4 also hold the 248k-row embedding / lm_head (+ MTP), so they get fewer layers.
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-18,19,19,18,18}"
export VLLM_ARGS="${VLLM_ARGS:---tensor-parallel-size 8 --pipeline-parallel-size 5 --enable-expert-parallel \
--gpu-memory-utilization 0.95 --max-model-len 65536 --max-num-seqs 256 --max-num-batched-tokens 8192 \
--async-scheduling --disable-custom-all-reduce --max-logprobs 64 \
--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
--served-model-name qwen3.8-a95b ${EXTRA_VLLM_ARGS:-}}"
mkdir -p "$RUN_DIR" "$HF_HOME" "$VLLM_CACHE_ROOT"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
HEAD_IP="$(getent ahostsv4 "${NODES[0]}" | awk 'NR==1{print $1}')"
URL="http://${NODES[0]}:$PORT"
echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST head=${NODES[0]} ($HEAD_IP) url=$URL start=$(TZ=America/New_York date)" | tee "$RUN_DIR/server.txt"
echo "VLLM_ARGS=$VLLM_ARGS" >> "$RUN_DIR/server.txt"

# GPU utilization sampler on every node (1 s interval), so the report can give measured util, not just MFU.
srun --overlap --export=ALL --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --gres=gpu:0 --cpus-per-task=1 --mem=1G \
  bash -c 'nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 1 > '"$RUN_DIR"'/gpu_util_$(hostname -s).csv' &
UTIL_PID=$!
SERVER_PID=
trap 'kill $UTIL_PID $SERVER_PID 2>/dev/null || true; wait 2>/dev/null || true' EXIT
BASE_ARGS="$VLLM_ARGS"; READY=0
for i in "${!FALLBACKS[@]}"; do
  export VLLM_ARGS="$BASE_ARGS ${FALLBACKS[$i]}"
  echo "attempt $i: VLLM_ARGS=$VLLM_ARGS at $(TZ=America/New_York date)" | tee -a "$RUN_DIR/server.txt"
  srun --overlap --kill-on-bad-exit=1 --export=ALL --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    --gres=gpu:8 --cpus-per-task=40 --mem=0 bash "$LC/research/congruent_decoding/scripts/lp_serve_node.sh" "$SQSH" "$HEAD_IP" \
    > "$RUN_DIR/server_attempt$i.log" 2>&1 &
  SERVER_PID=$!
  T0=$(date +%s)
  while ! curl -sf "$URL/health" >/dev/null; do
    if ! kill -0 $SERVER_PID 2>/dev/null; then
      echo "attempt $i died during startup:"; grep -m3 -E 'ValueError|Error:' "$RUN_DIR/server_attempt$i.log" || tail -20 "$RUN_DIR/server_attempt$i.log"
      sleep 30; continue 2
    fi
    [ $(( $(date +%s) - T0 )) -lt 3000 ] || { echo "attempt $i not ready after 50 min"; exit 1; }
    sleep 20
  done
  READY=1; break
done
[ "$READY" = 1 ] || { echo "all attempts failed"; exit 1; }
echo "server ready after $(( $(date +%s) - T0 )) s at $(TZ=America/New_York date)" | tee -a "$RUN_DIR/server.txt"

python3 "$LC/research/congruent_decoding/bench_server.py" --url "$URL" --model qwen3.8-a95b --nodes "$SLURM_NNODES" --active-params 95e9 \
  --out "$RUN_DIR/bench.json" ${BENCH_ARGS:-}
cp "$RUN_DIR/bench.json" "$LC/research/congruent_decoding/results/lpcd01_a95b_smoke_${SLURM_JOB_ID}.json"
echo "done at $(TZ=America/New_York date)"
