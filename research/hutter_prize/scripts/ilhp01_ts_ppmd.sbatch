#!/bin/bash
# Report 02: PPMd priors of the tail for the timestamp transform (scripts/fail/ts_transform.py). For each mode
# (none = control, del, const): build the whole edited WRT stream, run the record's cmix PPMd over it (-n --ppmd-only,
# as lbpe/make_lbpe_data.py build) and keep only the tail's rows -> /data20/chandan.singh/hutter/fail/ts/<mode>/data.
# HISTORY (default 60M symbols) = body symbols kept before the tail: the whole stream takes about 7 h per mode (the
# 14.7 GB PPMd page file on NFS; job 2657178 ran at 23k symbols/s), so by default PPMd starts 60M symbols before the tail,
# for control and edits alike; ts/true = the control with the real full-history priors (slice of train_data).
# CPU only, 3 processes + 1 copy.
#SBATCH --job-name=ilhp01-ts-ppmd
#SBATCH --partition=P4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/fail
echo "host $(hostname) start $(TZ=America/New_York date)"
[ -f $R/fail/ts/true/meta.json ] || $PY $S/ts_tail_data.py true $R/fail/ts/true &
for m in ${MODES:-none del const}; do (
  D=$R/fail/ts/$m; mkdir -p $D/data; cd $D
  $PY $S/ts_transform.py build --mode $m --out $D --history ${HISTORY:-60000000} || exit 1
  rm -f probs.fifo; mkfifo probs.fifo
  $PY $S/ts_tail_data.py probs $D < probs.fifo & rd=$!
  /usr/bin/time -v -o cmix.time $R/build/fx2-cmix-T/run/cmix -n in.bin out.comp --ppmd-only --save-ppmd-bytes ppmd-bytes.uint8 --save-ppmd-probs probs.fifo > cmix.log 2>&1
  wait $rd; rm -f probs.fifo
  $PY $S/ts_tail_data.py finish $D && echo "done $m $(TZ=America/New_York date)" ) &
done
wait; echo "end $(TZ=America/New_York date)"
