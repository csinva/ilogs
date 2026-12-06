#!/bin/bash
# Short end-to-end check of the v1 binary: cmix -n / -d with the transformer running on the v1 weights (--transformer).
# Input (798,768 B): the first 798,564 bytes of the stream that -e feeds the predictor for enwik9 (enwik9.comp.cmix.temp of
# a replay dir), then one copy of each of its distinct bytes except byte 3. cmix requires a 205-byte vocabulary; -n (no
# preprocessing) prepends a 5-byte segment header 00 00 0c 30 30, so the vocabulary is {0} + (enwik9's 205 - {3}) and
# every byte keeps the token index it has in enwik9 (3 is the smallest and does not occur in the prefix). The length
# is chosen so the header bytes 0c 30 are in the vocabulary. -e itself needs the whole enwik9: a prefix segfaults in
# the article reordering, record build too.
# Also compresses the same input with the record binary + shipped weights for the size comparison. 2 cores.
# Output: $V1/roundtrip_small/result.txt
V1=${V1:-/data20/chandan.singh/hutter/build/v1}; H=/data20/chandan.singh/hutter; R=$V1/roundtrip_small; mkdir -p $R/c_v1 $R/c_rec
rm -f $R/result.txt $R/c_v1/back
SRC=${SRC:-$H/replay/6mq4_v2/enwik9.comp.cmix.temp}
/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python -c "
import numpy as np, sys
a = np.memmap('$SRC', np.uint8, 'r'); v = np.nonzero(np.bincount(a, minlength=256))[0].astype(np.uint8); assert len(v) == 205 and v[0] == 3
L = 0x0C3030; assert 3 not in a[:L - 204]
open('$R/in', 'wb').write(a[:L - 204].tobytes() + v[1:].tobytes())" || exit 1
( cd $R/c_v1 && $V1/src_tree/run/cmix -n ../in out.cmix --transformer $V1/weights/v1.tfwc2 > c.log 2>&1 && $V1/src_tree/run/cmix -d out.cmix back --transformer $V1/weights/v1.tfwc2 > d.log 2>&1 ) &
( cd $R/c_rec && $H/build/fx2-cmix-T/run/cmix -n ../in out.cmix --transformer $H/build/fx2-cmix-T/models/6m-q4-fp32.tfwc2 > c.log 2>&1 ) &
wait
{ cmp $R/c_v1/back $R/in && echo "ROUNDTRIP_PASS v1: decompressed output identical ($(stat -c %s $R/in) B)"
  echo "compressed bytes: v1 $(stat -c %s $R/c_v1/out.cmix), record $(stat -c %s $R/c_rec/out.cmix)"; } | tee $R/result.txt
