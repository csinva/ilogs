#!/usr/bin/env bash
# Hutter-rule roundtrip for one entry on the first N bytes of enwik9 (N=1000000000 is the real task).
#   roundtrip.sh <entry: fx2-cmix-T|cmix-obias> <N bytes> <run dir> [enc|dec|both]
# enc: copy ONLY the packaged compressor (plus head.blob for cmix-obias, which counts in S1) into <run>/enc with the input,
#      run `cmix -e` under /usr/bin/time -v. Writes archive9.
# dec: copy ONLY archive9 into an empty <run>/dec and run it bare (env -i: no environment, no other files), then cmp
#      the output with the input.
# Run inside a 1-CPU slurm allocation (the cgroup pins the process to one core, as the prize requires). Peak temp disk
# of the run directory is sampled every 60 s. Results go to <run>/result_<mode>.json.
set -euo pipefail
ENTRY=$1; N=$2; RUN=$3; MODE=${4:-both}
R=${HUTTER_ROOT:-/data20/chandan.singh/hutter}
B=$R/build/$ENTRY/run
mkdir -p "$RUN"
IN=$RUN/enwik9            # same file name as the real task (fx2-cmix-T's README runs `cmix -e enwik9 ...`)
[ -f "$IN" ] || head -c "$N" "$R/enwik9/enwik9" > "$IN"

watch_disk() { # dir outfile
  local peak=0 cur
  while sleep 60; do cur=$(du -sb "$1" 2>/dev/null | cut -f1); [ "$cur" -gt "$peak" ] && peak=$cur && echo "$peak" > "$2"; done
}
timed() { # dir logprefix cmd...
  local d=$1 p=$2; shift 2
  ( watch_disk "$d" "$RUN/$p.peak_disk" ) & local w=$!
  local t0=$(date +%s.%N)
  local rc=0
  ( cd "$d" && /usr/bin/time -v -o "$RUN/$p.time" "$@" > "$RUN/$p.log" 2>&1 ) || rc=$?
  echo "$(python3 -c "import sys;print(f'{float(sys.argv[2])-float(sys.argv[1]):.1f}')" "$t0" "$(date +%s.%N)")" > "$RUN/$p.wall"
  kill $w 2>/dev/null || true
  du -sb "$d" | cut -f1 >> "$RUN/$p.peak_disk"
  return $rc
}

echo "host $(hostname) cpus_allowed $(grep Cpus_allowed_list /proc/self/status | cut -f2) $(lscpu | grep 'Model name' | sed 's/ \+/ /g')" | tee "$RUN/host_$MODE.txt"

if [ "$MODE" = enc ] || [ "$MODE" = both ]; then
  E=$RUN/enc; rm -rf "$E"; mkdir -p "$E"
  cp "$B/cmix" "$E/"; ln -s "$IN" "$E/enwik9"
  ENV=()
  if [ "$ENTRY" = cmix-obias ]; then cp "$B/head.blob" "$E/"; ENV=(KH_BITLSTM32="$E/head.blob"); fi
  echo "enc start $(TZ=America/New_York date)"
  timed "$E" enc env -i PATH=/usr/bin:/bin "${ENV[@]}" ./cmix -e enwik9 enwik9.comp
  echo "enc end $(TZ=America/New_York date)"
  ls -l "$E/archive9"
fi

if [ "$MODE" = dec ] || [ "$MODE" = both ]; then
  D=$RUN/dec; rm -rf "$D"; mkdir -p "$D"
  cp "$RUN/enc/archive9" "$D/"
  echo "dec start $(TZ=America/New_York date)"
  timed "$D" dec env -i ./archive9
  echo "dec end $(TZ=America/New_York date)"
  cmp "$D/enwik9_uncompressed" "$IN" && echo ROUNDTRIP_PASS | tee "$RUN/dec.pass"
fi

python3 "$(dirname "$0")/collect.py" "$ENTRY" "$RUN"
