#!/usr/bin/env bash
# QAT speed / equivalence variants (qat_bench.py), results appended to research/hutter_prize/results/qat_bench.jsonl
#SBATCH --job-name=lphp02-qatbench
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=110G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python}
L=/data/chandan.singh/misc/logpile; S=$L/research/hutter_prize/scripts
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W; echo "host $(hostname) $(TZ=America/New_York date)"
eval "set -- ${VARIANTS:-'\"\" \"--no-ckpt\" \"--no-ckpt --pack 2\" \"--no-ckpt --compile\" \"--no-ckpt --compile --pack 2\"'}"
for v in "$@"; do
  echo "== $v"; $PY $S/qat_bench.py --data $R/data-5 --out $L/research/hutter_prize/results/qat_bench.jsonl $v 2>&1 | grep -E 'QAT|reference|Error' | cut -c1-600
done
