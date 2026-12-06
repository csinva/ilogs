#!/usr/bin/env python3
"""Shipped neif2 weight container (format NP2, .c5) -> trainer state dicts.

Runs neif2's own training/tf/3_train/container_to_tch.py (copy in $NT_TRAIN3) with its container reader
swapped for the NP/NP2 reader of export/np2/np2_container.py (container_to_tch only reads v3-v5).
The NP2 permutation of interchangeable neuron groups is applied to the stored tensors, so the model
function is the same (up to float summation order).  Arguments are those of container_to_tch.py, e.g.
  np2_to_tch.py --container weights.c5 --cfg cfg.json --strict strict.tch --warm warm_bf16.tch --qrow qrow.npz --report r.json
"""
import os
import sys

T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
for p in (T3 + "/export/np2", T3 + "/export/export4", T3 + "/tree", T3):
    sys.path.insert(0, p)
import np2_container as npc  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402

_orig = wc.read_tensor_file_v3


def _read_any(path):
    with open(path, "rb") as f:
        magic = f.read(8)
    if magic in (npc.MAGIC_NP, npc.MAGIC_NP2):
        return {e.name: (e.code, e.a) for e in npc.read_container(path)}
    return _orig(path)


wc.read_tensor_file_v3 = _read_any
import container_to_tch  # noqa: E402

sys.argv = ["container_to_tch.py"] + sys.argv[1:]
container_to_tch.main()
