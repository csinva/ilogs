#!/bin/bash
# Submit a neif2 sweep file as a slurm array of 1-GPU tasks (at most $2 at once, default 4), partition $3 (default P3).
set -eu
SW="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; MAXC=${2:-4}; PART=${3:-P3}
N=$(grep -v '^\s*#' "$SW" | grep -cv '^\s*$')
NAME=ilhp01-nt-$(basename "$SW" .txt)
sbatch -p "$PART" -J "$NAME" --array=0-$((N - 1))%$MAXC --time=${TIME:-24:00:00} --export=ALL,SWEEP="$SW" \
  "$(dirname "$0")/nt_sweep.sbatch"
