#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-neif-readat
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=12:00:00
# "Full run read at N %": run a neif2 comp9 on the whole enwik9 and stop it at STOP percent of the coder stream.
# The stream order is fixed (metadata block 0-0.75 %, census block to 2.6 %, text start, redirects, articles...), so
# two builds are compared at the same stream positions.  No source patch: the size of the growing archive9 is sampled
# at every "progress x %" line (every 500 KB of stream), which gives coded bytes against stream position
# (resolution = the coder's output buffer; compare curves, not single samples).
# usage: sbatch --export=ALL,COMP=<comp9>,TAG=<name>,STOP=<percent> ilhp01_neif_readat.sbatch
# Output: /data20/chandan.singh/hutter/build/neif2/runs/$TAG/curve.tsv (seconds, percent, archive bytes), comp.log
set -u
RUN=/data20/chandan.singh/hutter/build/neif2/runs/$TAG
rm -rf "$RUN"; mkdir -p "$RUN"; cd "$RUN"
ln -s /data20/chandan.singh/hutter/enwik9/enwik9 enwik9
cp "$COMP" ./comp9
T0=$(date +%s)
echo -e "seconds\tpercent\tarchive_bytes" > curve.tsv
./comp9 -e enwik9 archive9 2>&1 | tee comp.log | tr '\r' '\n' | while read -r line; do
  case "$line" in
    progress*) p=${line#progress }; p=${p% %}
      echo -e "$(( $(date +%s) - T0 ))\t$p\t$(stat -c %s archive9 2>/dev/null || echo 0)" >> curve.tsv
      if awk -v p="$p" -v s="$STOP" 'BEGIN{exit !(p>=s)}'; then break; fi ;;
  esac
done
# the loop left: comp9 ends with SIGPIPE at its next progress line; slurm reaps whatever is left at job end
sleep 60; tail -3 curve.tsv; rm -f ppm.page archive9.cmix.temp
TZ=America/New_York date
