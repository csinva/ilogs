#!/usr/bin/env bash
# Generic CPU job for the speed work: runs the command line given as arguments (build.sh, ab.sh, eval tools).
#SBATCH --job-name=ilhp01-speed
#SBATCH --partition=P4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
echo "host $(hostname) $(TZ=America/New_York date)"; eval "$@"; echo "exit $? $(TZ=America/New_York date)"
