#!/bin/bash
# Pruned-model per-GB bench (report 01b, 2026-12-12), one H100: ilogs-gpu-v20-p13-cand / -p12-cand (v19.10 with the 13- and
# 12-layer heals) against an ilogs-gpu-v19.10 control in the same job, at segment $SEG, from a snapshot of git HEAD's ilogs/
# (C extensions built in the snapshot). Sets: Table 1's t1_enwik8 / t1_pairlogs and the 64 MB rate sets
# (data/benchmarks/gb_archive_bench.py, GB_FMT0=1, 64 48/128/mk --no-base); the rate sets again in reverse order (time noise).
# MODE=smoke: t1_pairlogs twice per candidate (round trip + same sha over 2 zips); exits 1 on a failure.
# sbatch -J il01b-prn-sSEG -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=240G --time=.. --exclude=.. \
#   -o reports/slurm_scripts/slurm_logs/%x_%j.out --export=ALL,SEG=8192,MODE=bench reports/slurm_scripts/il01b_prn_gb.sh
set -eu
cd /data/chandan.singh/misc/ilogs
PY=/data/chandan.singh/misc/ilogs/.venv/bin/python
SNAP=$($PY -c "import sys;sys.path.insert(0,'data/benchmarks');import ab;print(ab.snapshot('prn_'+__import__('os').environ.get('SLURM_JOB_ID','x')))" | tail -1)
[ -d "$SNAP" ] || exit 1
rm -rf $SNAP/ilogs; git archive HEAD ilogs | tar -x -C $SNAP
for f in ilogs/*.so ilogs/invariant/*.so; do cp -p $f $SNAP/$f 2>/dev/null || true; done
cd $SNAP
rm -f setup.py; cp /data/chandan.singh/misc/ilogs/setup.py . ; $PY setup.py build_ext --inplace > build_ext.log 2>&1 || (tail build_ext.log; exit 1)
cat SNAPSHOT; git -C /data/chandan.singh/misc/ilogs rev-parse HEAD
export PYTHONPATH=$PWD HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton/job_$SLURM_JOB_ID TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor/job_$SLURM_JOB_ID \
       GB_FMT0=1 GB_SEGMENT=$SEG
B=data/benchmarks/gb_archive_bench.py
run() { GB_VERSION=$1 $PY $B $2 64 48/128/mk --no-base 2>&1 | grep -E '^\{|Error|error' | cut -c1-300; }
P13=ilogs-gpu-v20-p13-cand; P12=ilogs-gpu-v20-p12-cand; C=ilogs-gpu-v19.10
echo "start $(TZ=America/New_York date) on $(hostname) SEG=$SEG MODE=$MODE"
if [ "$MODE" = smoke ]; then
  out=$(for v in $P13 $P12; do for i in 1 2; do run $v t1_pairlogs; done; done); echo "$out"
  $PY - "$out" <<'EOF'
import json, sys
rows = [json.loads(l) for l in sys.argv[1].splitlines() if l.startswith("{")]
ok = len(rows) == 4 and all(r["roundtrip"] for r in rows) and rows[0]["sha"] == rows[1]["sha"] and rows[2]["sha"] == rows[3]["sha"]
print("SMOKE", "OK" if ok else "FAIL", [(r["ratio"], r["sha"], r["roundtrip"]) for r in rows])
sys.exit(0 if ok else 1)
EOF
else
  for s in t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8; do run $C $s; run $P13 $s; run $P12 $s; done
  for s in rate_pairlogs rate_enwik8; do run $P12 $s; run $P13 $s; run $C $s; done
fi
echo "end $(TZ=America/New_York date)"
