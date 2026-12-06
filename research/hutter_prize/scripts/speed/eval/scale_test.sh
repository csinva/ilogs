#!/bin/bash
# tfprobs_par on the real stream prefix: 1 process on the first N1 tokens vs P processes on the first NP tokens; the
# first N1 rows must be identical (results do not depend on the process count), and the wall times give the scaling.
# usage: scale_test.sh OUTDIR [P=16] [NP=20000000] [N1=2000000]
set -uo pipefail
O=$1; P=${2:-16}; NP=${3:-20000000}; N1=${4:-2000000}; B=/data20/chandan.singh/hutter/build; D=/data20/chandan.singh/hutter/train_data
mkdir -p $O; cd $O
for spec in "1 $N1" "$P $NP"; do set -- $spec
  /usr/bin/time -f "%e" -o t$1.s $B/speed_eval/bin/tfprobs_par $B/v1/weights/v1.tfwc2 $D/ppmd-bytes.uint8 $D/ppmd-probs.float16 rows_p$1.f16 $1 $2 2> p$1.log
  echo "$1 processes, $2 tokens: $(cat t$1.s) s = $(awk -v n=$2 -v p=$1 '{printf "%.0f tok/s, %.0f us per token per core", n/$1, $1*1e6*p/n}' t$1.s)"
done | tee result.txt
cmp -n $((N1 * 410)) rows_p1.f16 rows_p$P.f16 && echo "PASS: first $N1 rows identical for 1 and $P processes" | tee -a result.txt
rm -f rows_p1.f16 rows_p$P.f16
