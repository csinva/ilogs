#!/usr/bin/env bash
# which module of the QAT model does torch.compile change (qat_compile_diag.py)
#SBATCH --job-name=lphp02-qatdiag
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --exclude=voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python}
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W
if [ "${DIAG:-1}" = 6 ]; then $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_init_diag.py 2>&1 | grep -E "loss|missing|unexpected|scale|Error"
elif [ "${DIAG:-1}" = 5 ]; then $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_compile_diag5.py ${FIX:-} 2>&1 | grep -E "^rel|loss|share|median|Error"
elif [ "${DIAG:-1}" = 4 ]; then $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_compile_diag4.py ${FIX:-} 2>&1 | grep -vi "warn\|triton"
elif [ "${DIAG:-1}" = 3 ]; then $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_compile_diag3.py 2>&1 | grep -E "levels|Error|error"
elif [ "${DIAG:-1}" = 2 ]; then $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_compile_diag2.py --data $R/data-5 2>&1 | grep -E "^rel|^---|recorded|differ|Error|error"
else $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/qat_compile_diag.py --data $R/data-5 --fix "${FIX:-}" 2>&1 | grep -E "loss|error|module types"; fi
