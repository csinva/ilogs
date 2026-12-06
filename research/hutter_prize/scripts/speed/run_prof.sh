#!/bin/bash
# Sampled profile of `cmix -n` on a prefix of the preprocessed stream (samples every 4 ms of CPU time: ITIMER_PROF is
# tick-based, 250 Hz). usage: run_prof.sh BINARY INPUT OUTDIR [WEIGHTS] [extra cmix args, e.g. "--load-transformer-probs IN.f16"]
set -euo pipefail
BIN=$(realpath $1); IN=$(realpath $2); O=$3; W=${4:-/data20/chandan.singh/hutter/build/v1/weights/v1.tfwc2}
mkdir -p $O; cd $O
echo "host $(hostname) $(lscpu | grep 'Model name' | sed 's/ \+/ /g') $(TZ=America/New_York date)" > host.txt
PC_SAMPLER_OUT=$PWD/samples.u64 /usr/bin/time -v -o time.txt $BIN -n $IN out.cmix --transformer $W ${5:-} > log.txt 2>&1
tail -c 200 log.txt | tr '\r' '\n' | tail -2; md5sum out.cmix
