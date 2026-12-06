#!/usr/bin/env python3
"""Shipped neif2 container (NP2, FX2TFWP5) -> plain v5 container (FX2TFWC5) that
training/tf/3_train/container_to_tch.py reads (its decoder handles v3 to v5 only).
Same tensors as stored in the NP2 file (units in the stored, permuted order; dead KDA key dims zeroed):
the function equals the shipped engine's up to the order of some floating-point sums.

usage: python -I np2_to_v5.py <neif2 src dir> <in.np2> <out.c5>
Checks: the written file decodes to tensors with the same sha256 as the input.
"""
import os, sys
src, inp, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(src, "training/tf/3_train/export/np2"))
import np2_container as n2
es = n2.read_container(inp)
sha = n2.tensors_sha(es)
blob = None
for k in (True, False):          # ENC_F32HC needs a WC5K reader; fall back to ENC_F32HI
    try:
        blob = n2.encode_plain(es, k)
        open(out, "wb").write(blob)
        back = n2.ents_of(n2.wc.read_tensor_file_v3(out))
        assert n2.tensors_sha(back) == sha, "round trip differs"
        print(f"wrote {out}: {len(blob)} B (k={k}), {len(es)} tensors, tensors sha256 {sha}")
        break
    except Exception as e:      # noqa: BLE001
        print(f"k={k} failed: {type(e).__name__}: {e}")
        blob = None
sys.exit(0 if blob else 1)
