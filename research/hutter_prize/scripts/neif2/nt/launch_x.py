#!/usr/bin/env python3
"""launch.py + the opt-in extensions of nt_ext.py (distillation, looping), selected by keys of the config:
    torchrun --nproc_per_node 1 launch_x.py <script.py> <config.json>
Without nt_distill / arch.nt_loop in the config this is exactly launch.py."""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
sys.path.insert(0, T3 + "/tree")
import rx3  # noqa: E402,F401  (puts TFT_TREE on sys.path, same module object launch.py and rx7r use)
import nt_ext  # noqa: E402

nt_ext.install(json.load(open(sys.argv[2])))
sys.argv = [os.path.join(HERE, "launch.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
