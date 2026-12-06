#!/usr/bin/env bash
# Pass-through test: compress enwik9 with the record's cmix, replaying transformer distributions from a file
# (score_model.py --save-probs) instead of running PPMd + the transformer. 1 CPU core. Differences in archive size between
# two probability files, against their difference in transformer nats, give the archive bytes per transformer nat.
# (In this mode PPMd's mixer input is a constant, so absolute sizes are above the real archive; use differences.)
# usage: PROBS=/data20/.../probs/6m.f16 TAG=6m sbatch ilhp01_replay.sbatch
#SBATCH --job-name=ilhp01-replay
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
/usr/bin/time -v -o time.txt ./cmix -e $R/enwik9/enwik9 enwik9.comp --load-transformer-probs $PROBS > log.txt 2>&1 &
CP=$!
# guard: cmix prints the replayed distributions' loss every 1M tokens; a misaligned file shows ~10 nats (2026-12-05 bug)
until grep -q "transformer loss" log.txt 2>/dev/null || ! kill -0 $CP 2>/dev/null; do sleep 30; done
L1=$(grep -m1 "transformer loss" log.txt | awk '{print $3}')
echo "first transformer loss: $L1"
if [ -n "$L1" ] && awk "BEGIN{exit !($L1 > 2.0)}"; then echo "replayed loss $L1 > 2 nats/token: probs file misaligned, aborting"; pkill -P $CP || true; kill $CP || true; exit 1; fi
wait $CP
B=$(stat -c %s enwik9.comp)
LF=$(grep "transformer loss" log.txt | tail -1 | awk '{print $3}')
# guard 2: a short read of the probs file (unchecked fread, seen 2026-12-05 by the speed work) misaligns every later row;
# the logged losses are running means every 1M tokens, so recover each interval's loss and flag any above 2.5 nats
MI=$(grep -ao "transformer loss: [0-9.]* nats/token over [0-9]*" log.txt | awk '{print $3, $6}' | python3 -c "
import sys
r = [tuple(map(float, l.split())) for l in sys.stdin]
iv = [(r[i][0] * r[i][1] - r[i - 1][0] * r[i - 1][1]) / (r[i][1] - r[i - 1][1]) for i in range(1, len(r))]
print(round(max(iv), 4) if iv else 0)")
INV=$(awk "BEGIN{print ($MI > 2.5) ? \"true\" : \"false\"}")
echo "{\"tag\": \"$TAG\", \"probs\": \"$PROBS\", \"archive_bytes\": $B, \"transformer_loss\": $LF, \"wall\": \"$(grep Elapsed time.txt | awk '{print $NF}')\", \"max_rss_kb\": $(grep 'Maximum resident' time.txt | awk '{print $NF}'), \"job\": \"$SLURM_JOB_ID\", \"max_interval_loss\": $MI, \"invalid\": $INV}" | tee -a /data/chandan.singh/misc/ilogs/research/hutter_prize/results/replay.jsonl
echo "end $(TZ=America/New_York date)"
