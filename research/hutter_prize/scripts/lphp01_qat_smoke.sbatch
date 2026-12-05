#!/usr/bin/env bash
# Smoke test of qat_train.py on data-5 (plain, distilled, int8 head), each scored with the cooldown recipe.
#SBATCH --job-name=lphp01-qatsmoke
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts; export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W
H8="unembedding_quantization=MQ(weight=W8, activation=A8)"
for v in plain distill head8; do
  O=$R/runs/qat/smoke_$v; mkdir -p $O; a=""; c=""
  [ $v = distill ] && a="--distill 0.5"
  [ $v = head8 ] && c="$H8"
  if [ -n "$c" ]; then $PY $S/qat_train.py --data $R/data-5 --out $O --epochs 0.5 --init-steps 16 --log-every 5 $a --cfg-set "$c" > $O/log.txt 2>&1
  else $PY $S/qat_train.py --data $R/data-5 --out $O --epochs 0.5 --init-steps 16 --log-every 5 $a > $O/log.txt 2>&1; fi
  grep -E "RESULT|Error|error" $O/log.txt | grep -v BufferError | cut -c1-400
  if [ -n "$c" ]; then $PY $S/score_model.py --data $R/data-5 --checkpoint $O/model.tch --recipe training_recipes.cooldown --cfg-set "$c" --tag qsmoke_$v 2>&1 | grep -E "^SCORE|Error" | cut -c1-250
  else $PY $S/score_model.py --data $R/data-5 --checkpoint $O/model.tch --recipe training_recipes.cooldown --tag qsmoke_$v 2>&1 | grep -E "^SCORE|Error" | cut -c1-250; fi
done
