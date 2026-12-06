#!/usr/bin/env python3
"""score.py with nt_ext's looping arch (arch.nt_loop in the --cfg json) installed; otherwise exactly score.py."""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
sys.path.insert(0, T3 + "/tree")
import rx3a  # noqa: E402,F401
import nt_ext  # noqa: E402

cfgp = sys.argv[sys.argv.index("--cfg") + 1] if "--cfg" in sys.argv else None
if cfgp:
    nt_ext.install(json.load(open(cfgp)), distill=False)
sys.argv = [os.path.join(HERE, "score.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
