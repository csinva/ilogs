#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-cpu-multi
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=09:00:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/cpu/logs/%x-%j.out
# Several cost-dump arms at once on ONE node (fair wall/CPU time comparison): ARMS="tag|bin|VAR=x VAR=y;tag|bin|..."
# Each arm runs ilhp01_cpu_cost.sbatch as a plain script (STOP and DUMP from the environment).
set -u
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/cpu
IFS=';' read -ra A <<< "$ARMS"
for a in "${A[@]}"; do
  IFS='|' read -r tag bin envs <<< "$a"
  ( export TAG=$tag BIN=$bin; for e in $envs; do export "$e"; done; bash $HERE/ilhp01_cpu_cost.sbatch > /data20/chandan.singh/hutter/build/neif2/cpu/logs/multi-$SLURM_JOB_ID-$tag.out 2>&1 ) &
done
wait; hostname; TZ=America/New_York date
