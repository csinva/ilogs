#!/usr/bin/env bash
# Second Python env for MFU experiments: the upstream env (hutter-fx2-uvpy, from upstream uv.lock) with only
# flash-linear-attention upgraded 0.5.1 -> 0.6.1. fla 0.6 moved fla.modules.conv.causal_conv1d to
# fla.modules.causal_conv1d (same function and signature), so a 2-line shim keeps upstream's import working.
set -euo pipefail
export UV_CACHE_DIR=/data20/chandan.singh/cache/uv UV_PYTHON_INSTALL_DIR=/data20/chandan.singh/cache/uv-python
BASE=/data20/chandan.singh/venvs/hutter-fx2-uvpy; V=/data20/chandan.singh/venvs/hutter-fx2-fla061
T=$(mktemp -d); uv pip freeze --python $BASE/bin/python | grep -v '^flash-linear-attention\|^fla-core\|^-e\|@ file' > $T/req.txt
[ -x $V/bin/python ] || uv venv -q --python $BASE/bin/python $V
uv pip install -q --python $V/bin/python -r $T/req.txt 'flash-linear-attention==0.6.1'
D=$($V/bin/python -c 'import fla, os; print(os.path.dirname(fla.__file__))')/modules/conv
mkdir -p $D
echo 'from fla.modules.causal_conv1d import causal_conv1d  # shim: fla 0.6 moved this module' > $D/causal_conv1d.py
echo '' > $D/__init__.py
$V/bin/python -c 'from fla.modules.conv.causal_conv1d import causal_conv1d; import fla; print("fla", fla.__version__, "ok")'
