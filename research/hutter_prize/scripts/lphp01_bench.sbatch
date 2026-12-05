#!/usr/bin/env bash
# Throughput / MFU of fx2-cmix-T's train_6m recipe on one H100 on data-5 (scripts/train_bench.py): upstream loop vs the
# exact-math fast path (fastpath.py packing + batched Muon, fastloader.py worker processes), priors in node RAM (/dev/shm).
#SBATCH --job-name=lphp01-bench
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
W=/data20/chandan.singh/hutter/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-uvpy/bin/python
S=/data/chandan.singh/misc/logpile/research/hutter_prize/scripts; OUT=/data/chandan.singh/misc/logpile/research/hutter_prize/results/bench.jsonl
NFS=/data20/chandan.singh/hutter/data-5; SHM=/dev/shm/$USER-hutter-data-5
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
cd $W; echo "host $(hostname) $(TZ=America/New_York date)"
mkdir -p $SHM; cp $NFS/* $SHM/; trap "rm -rf $SHM" EXIT
run() { $PY -m torch.distributed.run --standalone --nproc_per_node 1 $S/train_bench.py --out $OUT "$@" 2>&1 | grep -E 'BENCH|OutOfMemoryError|Error:' | tail -3; }
B="--micro-tokens 131072 --accum 8 --steps 25 --warmup 6"
run --data $SHM $B
run --data $SHM $B --pack 2 --batched-muon
run --data $SHM $B --pack 2 --batched-muon --proc-loader 3
run --data $SHM $B --pack 2 --batched-muon --proc-loader 6
run --data $SHM $B --pack 4 --batched-muon --proc-loader 6
run --data $SHM $B --pack 2 --batched-muon --reuse-batch
