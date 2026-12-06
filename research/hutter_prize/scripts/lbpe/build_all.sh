#!/usr/bin/env bash
# build every arm in parallel (after counts + dicts); logs in work/build_<arm>.log
cd "$(dirname "$(readlink -f "$0")")"; PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
for a in ${ARMS:-wrt raw wfreq wsub wphr lsub bpe}; do nohup $PY make_lbpe_data.py build --work work --arm $a --cmix $PWD/cmix_ram/cmix > work/build_$a.log 2>&1 & done
