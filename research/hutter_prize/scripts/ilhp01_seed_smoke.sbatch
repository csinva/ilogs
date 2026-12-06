#!/bin/bash
# Smoke test of --horizon / --data-seed / --resume-from (seed screens): on data-5, train_scratch and qat_train each run
# A = stop at 1 of a 4-epoch horizon (data seed 3), B = resume A to 2 epochs, C = 2 epochs uninterrupted; B's logged losses must match C's.
#SBATCH --job-name=ilhp01-seedsmoke
#SBATCH --partition=P4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=150G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts; O=$R/runs/seedsmoke2
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W; mkdir -p $O
run() { local g=$1 sc=$2 tag=$3; shift 3; CUDA_VISIBLE_DEVICES=$g $PY $S/$sc --data $R/data-5 --out $O/$tag --log-every 5 "$@" > $O/$tag.log 2>&1; }
( run 0 train_scratch.py sA --epochs 1 --horizon 4 --data-seed 3 --ckpt-every 100000
  run 0 train_scratch.py sB --epochs 2 --horizon 4 --data-seed 3 --resume-from $O/sA/ckpt.pt ) &
( run 1 train_scratch.py sC --epochs 2 --horizon 4 --data-seed 3
  Q="--init models/6m-q4-fp32.tch --lr 1.25e-6 --warmup-mult 1 --final-mult 0 --warmup-frac 0.05"
  run 1 qat_train.py qA --epochs 1 --horizon 4 --data-seed 3 $Q --ckpt-every 100000
  run 1 qat_train.py qB --epochs 2 --horizon 4 --data-seed 3 $Q --resume-from $O/qA/ckpt.pt
  run 1 qat_train.py qC --epochs 2 --horizon 4 --data-seed 3 $Q ) &
wait
for p in s q; do echo "== $p: last logged losses of B vs C"; tail -4 $O/${p}B/train.jsonl; tail -4 $O/${p}C/train.jsonl; done
