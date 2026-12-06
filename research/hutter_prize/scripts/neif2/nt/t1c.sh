#!/bin/bash
# T1c: the author's QAT recipe (Fisher allocation 1/3/7 at budget 1.0 -> mlp_lift -> 06_qat with C1 rate term,
# lr 5e-4 cosine 1.0 -> 0.025) from the cooled L4 state, 16 epochs instead of 96, one GPU.
# usage (sbatch, 1 GPU): t1c.sh <pkg dir>
set -euo pipefail
P=$1; HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt
R=/data20/chandan.singh/hutter/neif2/runs/l4_cool8
export PKG=$P; source "$HERE/env.sh"
[ -s /data20/chandan.singh/hutter/neif2/runs/t1c_fisher/alloc_1.000.npz ] || bash "$HERE/run_one.sh" t1c_fisher fisher_bf16 '{}' '' "$P"
[ -s "$R/start.tch" ] || $NT_PY /data20/chandan.singh/hutter/neif2/train3/mlp_lift.py "$R/model.tch" "$R/start.tch"
bash "$HERE/run_one.sh" t1c_e16 qat_chain '{}' '' "$P"
