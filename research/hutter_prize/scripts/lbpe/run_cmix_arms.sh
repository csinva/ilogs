#!/usr/bin/env bash
# CPU-only check of the cmix side: compress the first NART articles of every arm's stream (work/<arm>/in.bin from
# make_lbpe_data.py build, cut with the arm's article-boundaries.int32) with cmix in -n mode (no preprocessing, all 461
# models, its online LSTM in place of the transformer; cmix_ram build = upstream source with mmap_to_disk = false, no PGO).
# 1 core and about 5 GB each, 2-3k symbols/s. Result: work/<arm>/cmixfull/log.txt ("N bytes -> M bytes").
# usage: bash run_cmix_arms.sh ; then: grep -H bytes work/*/cmixfull/log.txt
# WORK = work dir of the builds (default ./work), CMIX = the cmix_ram binary (default ./cmix_ram/cmix)
cd "$(dirname "$(readlink -f "$0")")"; NART=${NART:-2400}; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
WORK=$(readlink -f "${WORK:-work}"); CMIX=$(readlink -f "${CMIX:-cmix_ram/cmix}")
for a in ${ARMS:-wrt raw wfreq wsub wphr lsub bpe}; do
  d=$WORK/$a/cmixfull; mkdir -p $d
  $PY -c "import numpy as np; b=np.fromfile('/data20/chandan.singh/hutter/data-lbpe-$a/article-boundaries.int32',dtype=np.int32); n=int(b[$NART])-5; open('$d/in.bin','wb').write(open('$WORK/$a/in.bin','rb').read(n)); print('$a',n)"
  ( cd $d && nohup $CMIX -n in.bin out.comp > log.txt 2> /dev/null & )
done
