#!/usr/bin/env bash
# Report 02: v15 = v14.1 + splice-robust rows (marker) + the K4 key cache of the global layers (ilogs-int-v4 draft, ilogs/finetune/intv4_k4_draft.py; ilogs-main's
# queue, 2026-12-09). Start: v14.1 ($R/v141_heal/merged, full Qwen3 vocabulary). Spec: v14.1's QAT keys plus g=k4 (qwen3.set_qat: K4 fake
# quantization of the keys of the global layers only, the draft's integer rounding, straight-through gradient) from step 0.
# Teacher = the base model, KD 0.5, lr 3e-5 cosine, mix v3 on the qwen3 token roots, SEED=4 (0 = v11's pass, 1 = v12's, 2 = v14's, 3 = v14.1's).
# Step 1 builds the data cache on CPUs (about 2 min on 32 CPUs), step 2 trains after it.
#   STEPS=500 WARMUP=50 NAME=v15_probe TIME=00:40:00 bash reports/slurm_scripts/il02_v15_heal.sh     # probe
#   STEPS=10000 TIME=04:00:00 bash reports/slurm_scripts/il02_v15_heal.sh                         # the heal (launched 2026-12-09): about 2.7 node-hours, merged midpoints every 2,500
#   (PART=P3 if P4 queues: 1 node)
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
R=/data20/chandan.singh/runs/lp03_ft
BASE=/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/
eval "$(.venv/bin/python -m ilogs.finetune.mix --tokens 4.76e9 --version v3 | grep -v '^#')"
export SOURCES GENERAL TOKONLY CAP_UNITS CAPS
X="--exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41"
STEPS=${STEPS:-5000}
NAME=${NAME:-v15_heal}
# Splice B (ilogs-main, 2026-12-09; ilogs/finetune/splice.py): every eligible long repeat of a training unit is replaced by one input-only
# marker token (id 151669, label masked), the parse seeing 65,536 tokens of shard context (the GB parse's hole density); the marker's
# input embedding row trains (qwen3.enable_marker; merged onto the m63 grid). SPLICE=none: the plain K4 heal (the 500-step K4 probe).
SPL="SPLICE=B SPLICE_RATE=1.0 SPLICE_CTX=65536 TRAIN_MARKER=1"; [ "${SPLICE:-B}" = none ] && SPL=""
COMMON="MODEL=$R/v141_heal/merged WINDOW_GLOBAL=1,6,11,21 TEACHER=$BASE GEN_TEACHER=$BASE KD_ALPHA=0.5 GEN_KD_ALPHA=0.5 SEED=4
    TOK_ROOT=qwen3_zip32 CUTS=logu:512:32768 B=3 STEPS=$STEPS WARMUP=${WARMUP:-100} LR=${LR:-3e-5}
    QAT=k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8,g=k4 QAT_START=0 PRIVATE_CACHE=1 ONE_LAYOUT=1 BALANCE_STEPS=64 STEP_STATS=1 LOG_EVERY=64
    MERGE_SAVES=1 SAVE_EVERY=${SAVE_EVERY:-2500} EVAL_EVERY=$STEPS DATA_CACHE=$R/data_cache OUT=$R/$NAME $SPL"
C=$(env $COMMON DATA_CACHE_ONLY=1 sbatch --parsable $X --job-name=il02-$NAME-cache --partition=P4 --gres=gpu:0 --cpus-per-task=32 --mem=200G --time=00:30:00 reports/slurm_scripts/il02_heal.sbatch)
echo "cache $C"
env $COMMON sbatch --parsable $X --dependency=afterok:$C --job-name=il02-$NAME --partition=${PART:-P4} --time=${TIME:-02:00:00} reports/slurm_scripts/il02_heal.sbatch
