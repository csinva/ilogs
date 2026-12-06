#!/bin/bash
# A/B timing of cmix binaries on one input, all started together on the same node (the nodes are shared, so only
# concurrent runs are comparable), each pinned with taskset to its own physical core. Checks that all archives are identical.
# usage: ab.sh OUTDIR INPUT MODE(full|replay|dec) REPS name=binary [name=binary ...]
#   full   = cmix -n with the transformer (--transformer v1.tfwc2)
#   replay = cmix -n --load-transformer-probs INPUT.f16 (no PPMd, no transformer)
#   dec    = full, then cmix -d of the archive, output compared with the input (times both directions)
set -uo pipefail
O=$1; IN=$(realpath $2); MODE=$3; REPS=$4; shift 4
W=/data20/chandan.singh/hutter/build/v1/weights/v1.tfwc2
mkdir -p $O; echo "host $(hostname) $(TZ=America/New_York date) input $IN mode $MODE" | tee $O/host.txt
# one logical CPU per physical core of the allocation (two runs on the two hyperthreads of a core are about 40% slower
# each, which swamped the first A/B); ask slurm for 2 CPUs per run
CPUS=($(for c in $(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | while IFS=- read a b; do seq $a ${b:-$a}; done); do
  cut -d, -f1 /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list | cut -d- -f1; done | sort -un))
echo "physical cores available: ${#CPUS[@]}" | tee -a $O/host.txt; K=0
for spec in "$@"; do for r in $(seq $REPS); do
  CPU=${CPUS[$((K % ${#CPUS[@]}))]}; K=$((K+1)); [ $K -gt ${#CPUS[@]} ] && echo "WARNING: more runs than cores" | tee -a $O/host.txt
  n=${spec%%=*}; b=$(realpath ${spec#*=}); d=$O/$n.$r; mkdir -p $d
  ( cd $d
    if [ $MODE = replay ]; then A="--load-transformer-probs $IN.f16 --transformer $W"; else A="--transformer $W"; fi
    t0=$(date +%s.%N); taskset -c $CPU $b -n $IN out.cmix $A > c.log 2>&1; t1=$(date +%s.%N)
    echo "$t0 $t1" | awk '{printf "%.1f\n", $2-$1}' > c.s
    if [ $MODE = dec ]; then taskset -c $CPU $b -d out.cmix back $A > d.log 2>&1; t2=$(date +%s.%N); echo "$t1 $t2" | awk '{printf "%.1f\n", $2-$1}' > d.s
      cmp -s back $IN && echo ok > rt || echo FAIL > rt; rm -f back; fi
    md5sum < out.cmix | cut -c1-32 > md5; rm -f ppm.temp out.cmix.cmix.temp ) &
done; done; wait
N=$(stat -c %s $IN)
for spec in "$@"; do n=${spec%%=*}; for r in $(seq $REPS); do d=$O/$n.$r
  echo "$n.$r enc $(cat $d/c.s)s $(awk -v n=$N '{printf "%.1f", $1*1e6/n}' $d/c.s)us/tok $([ -f $d/d.s ] && echo "dec $(cat $d/d.s)s roundtrip $(cat $d/rt)") bytes $(stat -c %s $d/out.cmix) md5 $(cat $d/md5)"
done; done | tee $O/result.txt
[ $(cat $O/*/md5 | sort -u | wc -l) = 1 ] && echo "IDENTICAL archives" | tee -a $O/result.txt || echo "ARCHIVES DIFFER" | tee -a $O/result.txt
