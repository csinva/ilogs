#!/bin/bash
# prep-speed flags A/B (ABAB) on ilogs-gpu-v19.6 8K, one H100: t1 / rate sets and gb_enwik9 256 MB
set -e
cd /data/chandan.singh/misc/ilogs
SNAP=$(.venv/bin/python -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prepab_$SLURM_JOB_ID'))" | tail -1); rm -rf $SNAP/ilogs; git archive $1 ilogs ':(glob)data/benchmarks/*.py' | tar -x -C $SNAP
cp ilogs/_dedupf*.so $SNAP/ilogs/
cd $SNAP && nvidia-smi --query-gpu=name --format=csv,noheader && lscpu | grep "Model name" && nproc
for a in "t1_enwik8 1024" "t1_pairlogs 1024" "rate_enwik8 1024" "rate_pairlogs 1024" "gb_enwik9 244"; do
  /data/chandan.singh/misc/ilogs/.venv/bin/python data/benchmarks/prep_speed_ab.py $a ABAB 2>&1 | grep -v Warning
done
