#!/bin/bash
# Score a finished neif2 run whose run_one.sh died after training (2026-12-06: "Stale file handle" because run_one.sh
# was edited while those jobs ran; bash reads scripts incrementally). Same scoring and result row as run_one.sh's tail.
# usage: sbatch -p P3 --gres=gpu:1 -c 12 --mem=160G -t 2:00:00 rescore.sh <run_name> <base> [pkg dir]
#SBATCH --job-name=ilhp01-nt-rescore
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/neif2/logs/%x_%j.log
set -euo pipefail
NAME=$1; BASE=$2; export PKG=${3:-/data20/chandan.singh/hutter/build/neif2/trainwork/pkg_full/pkg_check}
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/nt
source "$HERE/env.sh"
export TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
RD=$NT_ROOT/runs/$NAME
[ -s "$RD/model.tch" ] || { echo "no model.tch in $RD"; exit 1; }
echo "$(TZ=America/New_York date) $(hostname) rescore $NAME"
MIXED=$($NT_PY -c "import json;print(json.load(open('$RD/cfg.json')).get('mixed',''))")
SARGS=(--ckpt "$RD/model.tch" --out "$RD/score.json" --cfg "$RD/cfg.json")
if [ -n "$MIXED" ]; then SARGS+=(--phase fp32 --mixed "$MIXED"); else SARGS+=(--phase bf16); fi
$NT_PY "$HERE/score.py" "${SARGS[@]}" 2>&1 | tee -a "$RD/stdout.log" | grep -E "RESULT|Error|error" || true
TS=$($NT_PY -c "import json;r=[json.loads(l) for l in open('$RD/log.jsonl') if l.strip()];print(int(r[-1].get('time',0)-r[0].get('time',0)) if r else 0)" 2>/dev/null || echo 0)
$NT_PY - "$RD" "$NAME" "$BASE" "$TS" >> /data/chandan.singh/misc/ilogs/research/hutter_prize/results/neif2_runs.jsonl <<'PY'
import json, sys
rd, name, base, secs = sys.argv[1:5]
s = json.load(open(rd + "/score.json"))
cfg = json.load(open(rd + "/cfg.json"))
print(json.dumps({"run": name, "base": base, "subset": "all", "train_s": int(secs), "score_phase": s["phase"],
                  "nats_per_tok": s["scored"]["nats_per_tok"], "n_scored": s["scored"]["n_scored"],
                  "note": "rescored by rescore.sh after run_one.sh died post-training"}))
PY
echo "$(TZ=America/New_York date) done $NAME"
