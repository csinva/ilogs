#!/usr/bin/env bash
# Runs the GPT-2 / GPT-2-XL congruent-decoding grid on the local 8 GPUs (one process per GPU lane), writing JSON to
# /data20/chandan.singh/runs/gpt2_small/ (large text dumps stay off /data).  Usage: bash research/congruent_decoding/run_gpt2_grid.sh
cd "$(dirname "$0")/../.."
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore
OUT=/data20/chandan.singh/runs/gpt2_small; mkdir -p "$OUT"
JOBS=()
for s in 0 1; do for v in base poe1 poe2 poe4 argmax small; do JOBS+=("gen $v $s 128"); done; done
for v in greedy base poe1 poe2 poe4 argmax small; do JOBS+=("lambada $v 0 256"); done
lane() { for ((j=$1; j<${#JOBS[@]}; j+=8)); do read -r t v s b <<< "${JOBS[$j]}"
  CUDA_VISIBLE_DEVICES=$1 /data/chandan.singh/misc/ilogs/.venv/bin/python research/congruent_decoding/gpt2_small.py --task $t --variant $v --seed $s --batch $b \
    --out "$OUT/${t}_${v}_s${s}.json" > "$OUT/${t}_${v}_s${s}.log" 2>&1 || echo "FAILED $t $v $s"; done; }
for g in 0 1 2 3 4 5 6 7; do lane $g & done; wait
echo "grid done $(TZ=America/New_York date)"
