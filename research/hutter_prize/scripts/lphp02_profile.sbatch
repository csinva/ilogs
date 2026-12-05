#!/usr/bin/env bash
# torch.profiler of 2 training steps of train_bench.py (ARGS), table written to research/hutter_prize/results/profile_<TAG>.txt
#SBATCH --job-name=lphp02-profile
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --exclude=voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-uvpy/bin/python}
L=/data/chandan.singh/misc/logpile; S=$L/research/hutter_prize/scripts
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W; echo "host $(hostname) $(TZ=America/New_York date)"
$PY -m torch.distributed.run --standalone --nproc_per_node 1 $S/train_bench.py --data $R/data-5 --out $L/research/hutter_prize/results/bench.jsonl \
  --micro-tokens 131072 --accum 8 --steps 6 --warmup 12 --profile $L/research/hutter_prize/results/profile_${TAG}.txt $ARGS 2>&1 | grep -E 'BENCH|Error'
