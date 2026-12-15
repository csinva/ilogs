#!/bin/bash
# Fine-tune MODEL on each task's train split, one task per GPU (round robin over $NGPU GPUs, default 8).
# Usage: gpu_finetune.sh MODEL "EXTRA ARGS" TASK [TASK...]
cd ~/misc/ilogs/research/aug-linear
W=${NGPU:-8}
M=$1; EXTRA=$2; shift 2
i=0
for t in "$@"; do
  [ -f /data20/chandan.singh/models/aug-linear/${M}__${t}/finetune_info.json ] && { echo "skip $M $t"; continue; }
  (CUDA_VISIBLE_DEVICES=$((i % W)) ATTN_IMPL=sdpa .venv/bin/python -m al.finetune --task $t --model $M $EXTRA \
     > /data20/chandan.singh/runs/slurm_logs/finetune_${M}_${t}.log 2>&1; tail -1 /data20/chandan.singh/runs/slurm_logs/finetune_${M}_${t}.log) &
  i=$((i + 1))
  [ $((i % W)) -eq 0 ] && wait
done
wait
