#!/usr/bin/env bash
# Sampled profile of the real `cmix -e enwik9` (v1 weights, profiling build of the unmodified v1 tree) for HOURS hours,
# then SIGTERM (the sampler writes its samples). Reaches the steady state of cmix's hash tables (about 5% of the stream),
# which a small prefix does not. Output: build/speed/prof/long_e/{samples.u64,progress.log}
#SBATCH --job-name=ilhp01-speed-longprof
#SBATCH --partition=P4
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=05:30:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
B=/data20/chandan.singh/hutter/build; O=$B/speed/prof/${TAG:-long_e}; mkdir -p $O; cd $O
R=$B/v1/src_tree/run
cat $B/speed/prof_tree/cmix_dbg $R/comp_dict $R/comp_order $R/comp_tfweights $R/header.dat > cmix; chmod +x cmix
cp $B/speed/prof_tree/cmix_dbg cmix_dbg
echo "host $(hostname) $(lscpu | grep 'Model name' | sed 's/ \+/ /g') $(TZ=America/New_York date)" | tee host.txt
PC_SAMPLER_OUT=$O/samples.u64 timeout -s TERM ${HOURS:-4.5}h ./cmix -e /data20/chandan.singh/hutter/enwik9/enwik9 enwik9.comp ${ARGS:-} > log.txt 2>&1
echo "exit $? $(TZ=America/New_York date)"; tail -2 progress.log; rm -f ppm.temp .main* .ready4cmix un1 enwik9.comp.cmix.temp
