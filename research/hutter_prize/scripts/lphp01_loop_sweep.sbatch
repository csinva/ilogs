#!/usr/bin/env bash
# Looped-transformer sweep on data-5: fine-tune the shipped model (QAT recipe) without a loop (control) and with gated
# second passes over several layer sets, then score each with the shipped fp32 cooldown config (eval_model.py).
# usage: VARIANTS="none 0-11 6-11 9-11" EPOCHS=4 LR=2.5e-5 sbatch lphp01_loop_sweep.sbatch
#SBATCH --job-name=lphp01-loop
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-uvpy/bin/python
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts; RES=/data/chandan.singh/misc/logpile/research/hutter_prize/results/eval.jsonl
VARIANTS=${VARIANTS:-"none 0-11 6-11 9-11"}; EPOCHS=${EPOCHS:-4}; LR=${LR:-2.5e-5}; GLR=${GLR:-1}
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date)"
D=$R/data-5  # read in place (page cache); a /dev/shm copy made the loader workers die with SIGBUS (job 2649775)
cd $W
for v in $VARIANTS; do
  name=loop_${v}_e${EPOCHS}_lr${LR}_g${GLR}; OUT=$R/runs/data-5/$name
  L=""; [ "$v" != none ] && L="--loop $v"
  echo "=== $name $(TZ=America/New_York date)"
  $PY $S/finetune.py --data $D --out $OUT $L --epochs $EPOCHS --lr $LR --gate-lr-mult $GLR 2>&1 | grep -vE 'Warn|warn\(|it/s'
  $PY $S/eval_model.py --data $D --checkpoint $OUT/model.tch --tag $name --out $RES 2>&1 | grep -vE 'Warn|warn\(|it/s'
done
