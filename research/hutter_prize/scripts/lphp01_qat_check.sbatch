#!/usr/bin/env bash
# Does compiled QAT train like eager QAT? 4-epoch QAT fine-tunes of the shipped model on data-5 (finetune.py, no loop),
# eager (no checkpointing) on GPU 0 and compiled (qat_compile_fix 'pre') on GPU 1, each scored with eval_model.py.
#SBATCH --job-name=lphp01-qatcheck
#SBATCH --partition=P4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts; EV=/data/chandan.singh/misc/logpile/research/hutter_prize/results/eval.jsonl
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W
for v in eager compiled; do
  g=0; a="--no-ckpt"; [ $v = compiled ] && { g=1; a="--compile"; }
  ( O=$R/runs/data-5/qatcheck_$v
    CUDA_VISIBLE_DEVICES=$g $PY $S/finetune.py --data $R/data-5 --out $O --epochs 4 $a > $O.log 2>&1
    CUDA_VISIBLE_DEVICES=$g $PY $S/eval_model.py --data $R/data-5 --checkpoint $O/model.tch --tag qatcheck_$v --out $EV 2>&1 | grep EVAL
    echo "$v: $(python3 -c "import json;m=json.load(open('$O/model.json'));print(round(m['tokens_per_s']/1e6,3),'M tok/s', round(m['wall_s']/60,1),'min')")" ) &
  sleep 2
done
wait
