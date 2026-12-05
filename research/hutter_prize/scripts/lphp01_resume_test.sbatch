#!/usr/bin/env bash
# Resume test of train_scratch.py: 1 epoch of data-5 uninterrupted (A) vs killed after the step-10 checkpoint and rerun (B).
#SBATCH --job-name=lphp01-resumetest
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts; export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W; A=$R/runs/scratch/smoke_resume_A; B=$R/runs/scratch/smoke_resume_B
mkdir -p $A $B; rm -f $A/ckpt.pt $B/ckpt.pt $A/result.json $B/result.json
$PY $S/train_scratch.py --data $R/data-5 --out $A --epochs 1 --ckpt-every 10 --log-every 1 > $A/log.txt 2>&1
$PY $S/train_scratch.py --data $R/data-5 --out $B --epochs 1 --ckpt-every 10 --log-every 1 > $B/log.txt 2>&1 &
P=$!; until [ -f $B/ckpt.pt ]; do sleep 2; done; sleep 20; kill -9 $P; pkill -9 -f "out $B" ; sleep 5
echo "killed B after ckpt at step $(python3 -c "print(open('$B/train.jsonl').read().count('step'))") log lines"
$PY $S/train_scratch.py --data $R/data-5 --out $B --epochs 1 --ckpt-every 10 --log-every 1 >> $B/log.txt 2>&1
grep -h "resumed" $B/log.txt
for d in $A $B; do python3 -c "import json;r=json.load(open('$d/result.json'));print('$d'.split('/')[-1], r['nats_per_token'], r['steps'], r['segments'], r['resumed_from_step'])"; done
