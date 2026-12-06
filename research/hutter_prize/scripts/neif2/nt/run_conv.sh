#!/bin/bash
# Convert the shipped NP2 container to trainer checkpoints (strict fp32-phase, warm bf16-phase, per-row qmax).
set -eu
source /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt/env.sh
cd /data20/chandan.singh/hutter/neif2/ckpt
$NT_PY /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt/np2_to_tch.py --container /data20/chandan.singh/hutter/ext/neif2/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 --cfg /data20/chandan.singh/hutter/neif2/ckpt/arch_cfg.json --strict /data20/chandan.singh/hutter/neif2/ckpt/shipped_strict.tch --warm /data20/chandan.singh/hutter/neif2/ckpt/shipped_bf16.tch --qrow /data20/chandan.singh/hutter/neif2/ckpt/shipped_qrow.npz --report /data20/chandan.singh/hutter/neif2/ckpt/shipped_conv.json
