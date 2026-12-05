#!/usr/bin/env bash
# GPU scoring (nats/token of the transformer alone) of a checkpoint on a data dir; appends to results/eval.jsonl.
# usage: CKPT=models/6m-q4-fp32.tch DATA=/data20/chandan.singh/hutter/data-5 TAG=base sbatch lphp01_eval.sbatch
#SBATCH --job-name=lphp01-eval
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-uvpy/bin/python}
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts
CKPT=${CKPT:-models/6m-q4-fp32.tch}; DATA=${DATA:-$R/data-5}; TAG=${TAG:-base}
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date)"
cd $W && $PY $S/eval_model.py --data $DATA --checkpoint $CKPT --tag $TAG --out /data/chandan.singh/misc/logpile/research/hutter_prize/results/eval.jsonl 2>&1 | grep -vE 'Warn|warn\(|it/s'
