#!/usr/bin/env bash
# Pass-through test: compress enwik9 with the record's cmix, replaying transformer distributions from a file
# (score_model.py --save-probs) instead of running PPMd + the transformer. 1 CPU core. Differences in archive size between
# two probability files, against their difference in transformer nats, give the archive bytes per transformer nat.
# (In this mode PPMd's mixer input is a constant, so absolute sizes are above the real archive; use differences.)
# usage: PROBS=/data20/.../probs/6m.f16 TAG=6m sbatch lphp01_replay.sbatch
#SBATCH --job-name=lphp01-replay
#SBATCH --partition=P4
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; O=$R/replay/$TAG; mkdir -p $O; cd $O
cp $R/build/fx2-cmix-T/run/cmix .
echo "host $(hostname) $(TZ=America/New_York date) probs $PROBS"; lscpu | grep 'Model name'
/usr/bin/time -v -o time.txt ./cmix -e $R/enwik9/enwik9 enwik9.comp --load-transformer-probs $PROBS > log.txt 2>&1
B=$(stat -c %s enwik9.comp)
echo "{\"tag\": \"$TAG\", \"probs\": \"$PROBS\", \"archive_bytes\": $B, \"wall\": \"$(grep Elapsed time.txt | awk '{print $NF}')\", \"max_rss_kb\": $(grep 'Maximum resident' time.txt | awk '{print $NF}'), \"job\": \"$SLURM_JOB_ID\"}" | tee -a /data/chandan.singh/misc/logpile/research/hutter_prize/results/replay.jsonl
echo "end $(TZ=America/New_York date)"
