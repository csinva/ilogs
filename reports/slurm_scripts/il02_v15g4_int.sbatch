#!/bin/bash
# Probe B int path (ilogs/finetune/intv3_ref.py with per-layer KV heads). MODE=test: rebuild v15b's int (its original args and note)
# and check the sha256 against 6beb9bde..., then build/vector/engine-check the 500-step probe (v15_gkv4_probe) as a smoke test.
# MODE=final: build SRC into /data20/chandan.singh/models/ilogs-int-v3-$TAG (TAG default v15g4; v15w512 for the 512-window heal),
# test vector (cpu, cuda), engine check (SKIP_CHECK=1: none, e.g. d_block before IntV3Fast has it), intv3_ref eval.
# Submit: MODE=final TAG=v15w512 SRC=<merged> NOTE="..." sbatch --job-name=il02-v15w512-int reports/slurm_scripts/il02_v15g4_int.sbatch
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/models/tmp_intv3_check/%x_%j.log
set -euo pipefail
cd /data/chandan.singh/misc/ilogs
PY=.venv/bin/python; T=/data20/chandan.singh/models/tmp_intv3_check; R11=data/agent_logs/results/v11
if [ "${MODE:-test}" = test ]; then
  NOTE=$($PY -c "import json,sys; print(json.load(open(sys.argv[1])))" /home/chandan.singh/.claude/jobs/f00a1f6d/tmp/v15b_note.json)
  $PY -m ilogs.finetune.intv3_ref build --src /data20/chandan.singh/runs/lp03_ft/v15b_heal/merged --out $T/v15b_rebuild --vocab 151669 --input-rows 151669 --note "$NOTE"
  echo "v15b rebuild sha: $(cut -d' ' -f1 $T/v15b_rebuild/model.safetensors.sha256) (want 6beb9bdeaa89b1686e64a55241d0ae1a7cee5b588c1440e1bd7d5461f03c8bf4)"
  $PY -m ilogs.finetune.intv3_ref build --src /data20/chandan.singh/runs/lp03_ft/v15_gkv4_probe/merged --out $T/probe --vocab 151669 --input-rows 151669 --note "probe B smoke test"
  $PY -m ilogs.finetune.intv3_ref vector --model $T/probe/model.safetensors --out $T/probe_vector.json --devices cpu cuda
  $PY data/benchmarks/intv3_check.py --vec $T/probe_vector.json --out $T/probe_engine_check.json
else
  TAG=${TAG:-v15g4}; O=/data20/chandan.singh/models/ilogs-int-v3-$TAG
  $PY -m ilogs.finetune.intv3_ref build --src $SRC --out $O --vocab 151669 --input-rows 151669 ${NOTE:+--note "$NOTE"}
  $PY -m ilogs.finetune.intv3_ref vector --model $O/model.safetensors --out $R11/int_v3_${TAG}_test_vector.json --devices cpu cuda
  [ -z "${SKIP_CHECK:-}" ] && $PY data/benchmarks/intv3_check.py --vec $R11/int_v3_${TAG}_test_vector.json --out data/benchmarks/results/v14_int/intv3_${TAG}_check.json
  $PY -m ilogs.finetune.intv3_ref eval --model $O/model.safetensors --src $SRC --out $R11/int_v3_${TAG}_heldout_subset.json
fi
