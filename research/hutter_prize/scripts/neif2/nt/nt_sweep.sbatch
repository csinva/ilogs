#!/bin/bash
# One line of a neif2 sweep file per array task, one GPU each (run_one.sh). Sweep file lines (tab-separated):
#   run_name  base  json_overrides  [subset docs.npy]  [package dir]        ('#' comments and blank lines skipped)
# usage: nt/submit.sh <sweep file> [max concurrent GPUs, default 4] [partition, default P3]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/neif2/logs/%x_%A_%a.log
set -uo pipefail
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt
LINE=$(grep -v '^\s*#' "$SWEEP" | grep -v '^\s*$' | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
IFS=$'\t' read -r NAME BASE OV SUBSET PKGD <<< "$LINE"
[ -n "${OV:-}" ] || OV="{}"
bash "$HERE/run_one.sh" "$NAME" "$BASE" "$OV" "${SUBSET:-}" "${PKGD:-}"
