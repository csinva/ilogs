#!/usr/bin/env bash
# Throughput of N concurrent training processes on one H100 (with and without CUDA MPS), data-5, for report 01's
# compute section: aggregate tokens/s = sum of each run's measured tokens_per_s (after warmup/compile).
# usage: sbatch --gres=gpu:1 --cpus-per-task=32 --mem=200G ilhp01_conc_bench.sh
#SBATCH --job-name=ilhp01-bench
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
R=/data20/chandan.singh/hutter; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python; S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts
OUTJ=/data/chandan.singh/misc/ilogs/research/hutter_prize/results/conc_bench.jsonl
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $R/train/fx2-cmix-T; cat $R/data-5/ppmd-* > /dev/null
B=$R/runs/bench/$SLURM_JOB_ID; mkdir -p $B
start_mps() { export CUDA_MPS_PIPE_DIRECTORY=$B/mps_pipe CUDA_MPS_LOG_DIRECTORY=$B/mps_log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d; }
stop_mps() { echo quit | nvidia-cuda-mps-control; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; sleep 3; }
run() {  # kind n pack mps
  kind=$1 n=$2 pack=$3 mps=$4; tag=${kind}_n${n}_p${pack}_mps${mps}
  [ $mps = 1 ] && start_mps
  for i in $(seq 1 $n); do
    o=$B/$tag/$i; mkdir -p $o
    if [ $kind = scratch ]; then a="$S/train_scratch.py --epochs 4 --pack $pack --ckpt-every 0 --seed $i"
    else a="$S/qat_train.py --epochs 4 --pack $pack --ckpt-every 0 --init $R/runs/qat/q02_e16_lrh/model.tch"; fi
    $PY $a --data $R/data-5 --out $o --workers 3 > $o/log.txt 2>&1 &
  done
  wait
  [ $mps = 1 ] && stop_mps
  $PY - <<PY >> $OUTJ
import json,glob
rs=[json.load(open(f)) for f in glob.glob('$B/$tag/*/result.json')]
print(json.dumps(dict(tag='$tag', kind='$kind', n=$n, pack=$pack, mps=$mps, ok=len(rs), agg_tokens_per_s=sum(r.get('tokens_per_s') or 0 for r in rs),
 per_run=[r.get('tokens_per_s') for r in rs], peak_mem_gib=[r.get('peak_mem_gib') for r in rs], job='$SLURM_JOB_ID')))
PY
  tail -n 1 $OUTJ
}
run scratch 1 4 0; run scratch 2 2 0; run scratch 2 2 1; run scratch 3 1 1; run scratch 4 1 1
run qat 1 2 0; run qat 2 1 0; run qat 2 1 1; run qat 3 1 1; run qat 4 1 1
echo done $(TZ=America/New_York date)
