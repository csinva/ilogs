#!/bin/bash
# Report 02: rerun scripts/fail/03_analyze.py (CPU, about 2.5 h, 100 GB RAM) -> results/fail_profile.json
#SBATCH --job-name=ilhp01-fail
#SBATCH --partition=P4
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=05:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
cd /data/chandan.singh/misc/ilogs/research/hutter_prize && /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python scripts/fail/03_analyze.py
