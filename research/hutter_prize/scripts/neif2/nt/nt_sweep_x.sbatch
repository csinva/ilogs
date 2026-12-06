#!/bin/bash
# nt_sweep.sbatch with run_one_x.sh (nt_ext.py opt-in extensions). usage: sbatch -p P3 -J ilhp01-nt-<x> --array=... --time=... --export=ALL,SWEEP=<file> nt_sweep_x.sbatch
# One line of a neif2 sweep file per array task, one GPU each (run_one_x.sh). Sweep file lines (tab-separated):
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
# split on single tabs with cut (bash read with IFS=tab merges empty fields)
F() { printf '%s' "$LINE" | cut -f"$1"; }
NAME=$(F 1); BASE=$(F 2); OV=$(F 3); SUBSET=$(F 4); PKGD=$(F 5)
[ "$(printf '%s' "$LINE" | awk -F'\t' '{print NF}')" -lt 4 ] && SUBSET="" PKGD=""
[ -n "${OV:-}" ] || OV="{}"
bash "$HERE/run_one_x.sh" "$NAME" "$BASE" "$OV" "${SUBSET:-}" "${PKGD:-}"
