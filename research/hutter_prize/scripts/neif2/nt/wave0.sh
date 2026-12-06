#!/bin/bash
# Wave 0 on the full package (submit when Fable's pkg_full is complete): H1 strict eval, noquant (Step 0 gap anatomy),
# a mid-stream C++ dump, Fisher (48 batches) for T3, the L4 cool-down, and the subset doc lists (CPU).
# usage: wave0.sh <pkg dir>
set -eu
P=$1; HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt
C=/data20/chandan.singh/hutter/neif2/ckpt; S=/data20/chandan.singh/hutter/neif2/scores; L=/data20/chandan.singh/hutter/neif2/logs
SB=(sbatch -p P3 --gres=gpu:1 --cpus-per-task=16 --mem=200G --exclude=voyage-gpu-[1-2] -o "$L/%x_%j.log")
source "$HERE/env.sh" >/dev/null
mkdir -p $S/full_sub
# subset lists (also 4 mid-stream docs for the C++ check)
sbatch -p P4 -J ilhp01-nt-subsets --cpus-per-task=4 --mem=64G -o "$L/%x_%j.log" --wrap "bash -c 'source $HERE/env.sh; PKG=$P \$NT_PY $HERE/subsets.py make $P $S/full_sub && \$NT_PY -c \"import numpy as np; d=np.load(\\\"$S/full_sub/contig1.npy\\\"); np.save(\\\"$S/full_sub/mid4.npy\\\", d[:4])\"'"
"${SB[@]}" -J ilhp01-nt-h1 --time=3:00:00 --wrap "bash $HERE/score_job.sh $P $S/full_shipped_fp32.json --ckpt $C/shipped_strict.tch --phase fp32 --mixed $C/shipped_qrow.npz"
"${SB[@]}" -J ilhp01-nt-noq --time=3:00:00 --wrap "bash $HERE/score_job.sh $P $S/full_shipped_noquant.json --ckpt $C/shipped_strict.tch --phase fp32 --mixed $C/shipped_qrow.npz --noquant"
"${SB[@]}" -J ilhp01-nt-fish --time=3:00:00 --wrap "bash $HERE/run_one.sh fisher_full fisher '{}' '' $P"
"${SB[@]}" -J ilhp01-nt-l4 --time=12:00:00 --wrap "bash $HERE/run_one.sh l4_cool8 bf16_cool_b3 '{}' '' $P"
