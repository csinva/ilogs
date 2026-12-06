#!/bin/bash
# run_one.sh with launch_x.py / score_x.py (opt-in nt_ext.py extensions: nt_distill, arch.nt_loop). Same arguments.
# usage: run_one.sh <run_name> <base name (bases/<b>.json)> '<json overrides>' [subset docs.npy] [package dir]
# Run dir: /data20/chandan.singh/hutter/neif2/runs/<run_name> (cfg.json, state/, log.jsonl, model.tch, score.json).
# Resumes automatically (rx7q/rx7r resume from <run dir>/state). Result line -> results/neif2_runs.jsonl.
set -euo pipefail
NAME=$1; BASE=$2; OV=${3:-"{}"}; SUBSET=${4:-}; PKGARG=${5:-}
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -n "$PKGARG" ] && export PKG=$PKGARG
source "$HERE/env.sh"
export TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton WANDB_MODE=disabled
RD=$NT_ROOT/runs/$NAME; mkdir -p "$RD"
eval "$($NT_PY "$HERE/mkcfg.py" "$HERE/bases/$BASE.json" "$OV" "$RD")"
[ -n "$SUBSET" ] && export NT_SUBSET=$SUBSET
echo "$(TZ=America/New_York date) host $(hostname) run $NAME base $BASE script $SCRIPT pkg $PKG subset ${SUBSET:-all} ov $OV"
PORT=$((20000 + RANDOM % 20000))
cd "$NT_TRAIN3/tree"
T0=$(date +%s)
$NT_PY -m torch.distributed.run --nproc_per_node 1 --master_port $PORT "$HERE/launch_x.py" $SCRIPT "$RD/cfg.json" 2>&1 | tee -a "$RD/stdout.log"
T1=$(date +%s)
[ -s "$RD/model.tch" ] || { echo "no model.tch (stopped early?)"; exit 0; }
SARGS=(--ckpt "$RD/model.tch" --out "$RD/score.json" --cfg "$RD/cfg.json")   # the run's architecture (e.g. window_size)
[ -n "$SUBSET" ] && SARGS+=(--only "$SUBSET")
if [ "$PHASE" = qat ]; then SARGS+=(--phase fp32 --mixed "$(python3 -c "import json;print(json.load(open('$RD/cfg.json'))['mixed'])" 2>/dev/null || $NT_PY -c "import json;print(json.load(open('$RD/cfg.json'))['mixed'])")"); else SARGS+=(--phase bf16); fi
$NT_PY "$HERE/score_x.py" "${SARGS[@]}" 2>&1 | tee -a "$RD/stdout.log" | grep -E "RESULT|Error|error" || true
$NT_PY - "$RD" "$NAME" "$BASE" "$OV" "${SUBSET:-all}" "$((T1 - T0))" >> /data/chandan.singh/misc/ilogs/research/hutter_prize/results/neif2_runs.jsonl <<'PY'
import json, sys
rd, name, base, ov, subset, secs = sys.argv[1:7]
s = json.load(open(rd + "/score.json"))
print(json.dumps({"run": name, "base": base, "overrides": json.loads(ov), "subset": subset, "train_s": int(secs),
                  "score_phase": s["phase"], "nats_per_tok": s["scored"]["nats_per_tok"], "n_scored": s["scored"]["n_scored"]}))
PY
echo "$(TZ=America/New_York date) done $NAME"
