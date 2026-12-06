#!/bin/bash
# Exactness test of the track-B eval path on a prefix (cmix -n INPUT):
#   reference: v1 submission binary, sequential, transformer in the loop -> archive REF and its transformer rows
#   eval path: (1) PPMd priors + tokens once (--ppmd-only), (2) tfprobs_par on THREADS cores, (3) eval cmix with the
#              rows loaded and the PPMd live (FX2_EVAL_REPLAY_PPMD=1), PPMd heap in RAM (FX2_PPMD_RAM=1), once on one
#              core and once with the side / fxcm / mixer pipeline on three cores (FX2_EVAL_PIPE=1)
# PASS = rows byte-identical and archive byte-identical. usage: test_prefix.sh INPUT OUTDIR [THREADS]
set -uo pipefail
IN=$(realpath $1); O=$2; T=${3:-8}; B=/data20/chandan.singh/hutter/build
W=$B/v1/weights/v1.tfwc2; EV=${EVAL_CMIX:-$B/speed_eval/bin/cmix_eval}; REF=${REF_CMIX:-$B/speed/bin/cmix_v1}
mkdir -p $O/ref $O/ppmd $O/ev $O/evp; O=$(realpath $O); cd $O
# one logical CPU per physical core (see ../ab.sh); needs >= 5 cores: ref on core 0, 1-core eval on core 1, pipeline on 2-4
CPUS=($(for c in $(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | while IFS=- read a b; do seq $a ${b:-$a}; done); do
  cut -d, -f1 /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list | cut -d- -f1; done | sort -un))
t() { local n=$1; shift; /usr/bin/time -f "$n: %e s" -o $O/$n.time "$@"; }
( cd ref && t ref_sequential taskset -c ${CPUS[0]} $REF -n $IN out.cmix --transformer $W --save-transformer-probs rows.f16 > log 2>&1 ) &
( cd ppmd && t ppmd_priors $EV -n $IN out.cmix --ppmd-only --save-ppmd-bytes tok.u8 --save-ppmd-probs ppmd.f16 > log 2>&1
  t tfprobs_par_$T $B/speed_eval/bin/tfprobs_par $W tok.u8 ppmd.f16 rows.f16 $T > par.log 2>&1 )
( cd ev && FX2_EVAL_REPLAY_PPMD=1 FX2_PPMD_RAM=1 t eval_cmix_rows_loaded_ppmd_live taskset -c ${CPUS[1]} $EV -n $IN out.cmix --load-transformer-probs ../ppmd/rows.f16 --transformer $W > log 2>&1 ) &
( cd evp && FX2_EVAL_PIPE=1 FX2_EVAL_REPLAY_PPMD=1 FX2_PPMD_RAM=1 t eval_cmix_rows_loaded_ppmd_live_3core_pipe taskset -c ${CPUS[2]},${CPUS[3]},${CPUS[4]} $EV -n $IN out.cmix --load-transformer-probs ../ppmd/rows.f16 --transformer $W > log 2>&1 )
wait
cat $O/*.time
grep -a -h pipeline: evp/log
cmp ref/rows.f16 ppmd/rows.f16 && echo "PASS rows: tfprobs_par == sequential cmix ($(stat -c %s ref/rows.f16) B)"
cmp ref/out.cmix ev/out.cmix && echo "PASS archive: eval path == sequential cmix ($(stat -c %s ref/out.cmix) B)"
cmp ref/out.cmix evp/out.cmix && echo "PASS archive: eval path with the 3-core pipeline == sequential cmix"
rm -f */ppm.temp */*.cmix.temp
