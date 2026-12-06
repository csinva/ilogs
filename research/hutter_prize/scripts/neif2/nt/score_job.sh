#!/bin/bash
# Score a checkpoint on a package with nt/score.py (one GPU).  usage: score_job.sh <pkg dir> <out json> <score.py args...>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PKG=$1; OUT=$2; shift 2
source "$HERE/env.sh"
export TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "$(TZ=America/New_York date) $(hostname) score $OUT $*"
$NT_PY "$HERE/score.py" --out "$OUT" "$@"
