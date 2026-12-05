#!/usr/bin/env bash
# Convert a --save-probs file written before 2026-12-05 to cmix's row convention (fix_probs_shift.py), into a new file.
# usage: OLD=/data20/.../probs/6mq4.f16 NEW=/data20/.../probs/6mq4.v2.f16 sbatch ilhp01_probfix.sbatch
#SBATCH --job-name=ilhp01-probfix
#SBATCH --partition=P4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
echo "host $(hostname) $(TZ=America/New_York date) $OLD -> $NEW"
cd $W && $PY /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/fix_probs_shift.py $R/train_data $OLD $NEW
echo "end $(TZ=America/New_York date)"
