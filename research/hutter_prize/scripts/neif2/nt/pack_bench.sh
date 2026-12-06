#!/bin/bash
# GPU packing benchmark: k = 1, 2, 3 concurrent QAT (or bf16) runs on one GPU, with CUDA MPS; reports each run's
# steps/s (log.jsonl) and nvidia-smi SM utilisation.  usage: pack_bench.sh <pkg dir> <base> '<json ov>' <tag>
set -uo pipefail
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt; P=$1; BASE=$2; OV=$3; T=$4
R=/data20/chandan.singh/hutter/neif2/runs
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d
for k in ${KS:-1 2 3}; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -lms 2000 > "$R/pack_${T}_k$k.smi" &
  SMI=$!
  for i in $(seq 1 $k); do bash "$HERE/run_one.sh" "pack_${T}_k${k}_$i" "$BASE" "$OV" "" "$P" > "$R/pack_${T}_k${k}_$i.out" 2>&1 & done
  wait $(jobs -p | grep -v "^$SMI$") 2>/dev/null
  kill $SMI
  tot=0
  for i in $(seq 1 $k); do l=$(tail -1 "$R/pack_${T}_k${k}_$i/log.jsonl" 2>/dev/null); echo "k=$k run $i: $l" | cut -c1-200; done
  echo "k=$k SM util (median of samples after 60 s): $(tail -n +30 "$R/pack_${T}_k$k.smi" | cut -d, -f1 | sort -n | awk '{a[NR]=$1} END{print a[int(NR/2)+1]}')"
done
echo quit | nvidia-cuda-mps-control
