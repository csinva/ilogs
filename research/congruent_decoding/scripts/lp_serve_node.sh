#!/usr/bin/env bash
# Per-node vLLM launcher (one srun task per node) for multi-node serving inside the vLLM 0.31.0 enroot image.
# Adapted from Andrew Gaut's /data/agaut/perf-study/configs/kimi-k3/serve_node.sh (read-only template): native vLLM multi-node
# (--nnodes/--node-rank/--master-addr, no Ray), NCCL over the 8 mlx5 IB HCAs, node 0 serves HTTP, others run headless.
# Env in: VLLM_ARGS, MODEL_PATH, RUN_DIR, PORT, IFACE_NAME, VLLM_PP_LAYER_PARTITION (optional), EXTRA_ENV (optional, "K=V K=V").
set -euo pipefail
[ "$#" -eq 2 ] || { echo "Usage: $0 SQSH HEAD_IP" >&2; exit 2; }
SQSH="$1"; HEAD_IP="$2"
NODE_RANK="${SLURM_NODEID:?}"; NNODES="${SLURM_NNODES:?}"; HOST="$(hostname -s)"; JOB_ID="${SLURM_JOB_ID:?}"
: "${VLLM_ARGS:?}" "${MODEL_PATH:?}" "${RUN_DIR:?}"

# Container rootfs: node-local /scratch when it has room (it is 99% full on some nodes), else /data20.
if [ "$(df --output=avail -B1G /scratch | tail -1)" -gt 80 ]; then ENROOT_BASE=/scratch/$USER; else ENROOT_BASE=/data20/$USER/enroot; fi
ENROOT_LOCAL="$ENROOT_BASE/lp_enroot/$JOB_ID/rank$NODE_RANK"
export ENROOT_DATA_PATH="$ENROOT_LOCAL/data" ENROOT_CACHE_PATH="$ENROOT_LOCAL/cache" ENROOT_TEMP_PATH="$ENROOT_LOCAL/tmp" \
       ENROOT_RUNTIME_PATH="$ENROOT_LOCAL/run" TMPDIR="$ENROOT_LOCAL/tmpdir"
mkdir -p "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$TMPDIR" "$RUN_DIR"
CONT="lp_${USER}_${JOB_ID}_r${NODE_RANK}"
cleanup() { enroot remove -f "$CONT" >/dev/null 2>&1 || true; rm -rf -- "$ENROOT_LOCAL"; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM

echo "=== [rank $NODE_RANK/$NNODES] $HOST -> $HEAD_IP, rootfs under $ENROOT_BASE ==="
enroot remove -f "$CONT" >/dev/null 2>&1 || true
enroot create -n "$CONT" "$SQSH"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv > "$RUN_DIR/gpus_rank${NODE_RANK}_${HOST}.csv" 2>&1 || true

read -r -a VARGS <<< "$VLLM_ARGS"
CMD=(vllm serve "$MODEL_PATH" "${VARGS[@]}" --nnodes "$NNODES" --node-rank "$NODE_RANK" --master-addr "$HEAD_IP"
     --model-loader-extra-config "{\"enable_multithread_load\":true,\"num_threads\":${LOAD_THREADS:-16}}"
     --host 0.0.0.0 --port "${PORT:-8000}")
[ "$NODE_RANK" -eq 0 ] || CMD+=(--headless)

ENVS=(NVIDIA_VISIBLE_DEVICES=all HF_HOME="$HF_HOME" VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
  GLOO_SOCKET_IFNAME="$IFACE_NAME" NCCL_SOCKET_IFNAME="$IFACE_NAME"
  NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
  NCCL_CUMEM_ENABLE=1 NCCL_IB_DISABLE=0 NCCL_NET_GDR_LEVEL=SYS NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
  VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
  VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
[ -z "${VLLM_PP_LAYER_PARTITION:-}" ] || ENVS+=(VLLM_PP_LAYER_PARTITION="$VLLM_PP_LAYER_PARTITION")
for kv in ${EXTRA_ENV:-}; do ENVS+=("$kv"); done
EARGS=(); for kv in "${ENVS[@]}"; do EARGS+=(--env "$kv"); done
{ printf '%s\n' "${ENVS[@]}"; printf '%q ' "${CMD[@]}"; echo; } > "$RUN_DIR/cmd_rank${NODE_RANK}.txt"

enroot start --rw --rc "${ENROOT_EXEC_RC:-/data19/chengchengpei/enroot_exec.rc}" "${EARGS[@]}" \
  --mount /data19:/data19 --mount /data20:/data20 --mount /scratch:/scratch \
  --mount /dev/infiniband:/dev/infiniband --mount /dev/shm:/dev/shm \
  "$CONT" "${CMD[@]}"
