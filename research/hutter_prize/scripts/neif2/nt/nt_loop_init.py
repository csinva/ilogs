#!/usr/bin/env python3
"""Warm start for the looping arm (nt_ext.py nt_loop): a 16-layer checkpoint + qrow npz -> 17-layer versions where
layer p is run twice with shared weights.  State-dict keys blocks.i.* (i > p) move to blocks.(i+1).*; blocks.(p+1)
gets the shared attention/MLP tensors of blocks.p (same values; the model ties them), copies of blocks.p's AttnRes
queries, and the per-pass gains nt_g_mix = nt_g_mlp = 0 (function-preserving).  The npz (keys = deduplicated module
names, as install_mixed sees them) only shifts i > p.
usage: nt_loop_init.py <in.tch> <in_qrow.npz> <p> <out.tch> <out_qrow.npz>"""
import re
import sys

import numpy as np
import torch

ck, qr, p, oc, oq = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
R = re.compile(r"^blocks\.(\d+)\.(.*)$")


def shift(k):
    m = R.match(k)
    if not m or int(m.group(1)) <= p:
        return k
    return "blocks.%d.%s" % (int(m.group(1)) + 1, m.group(2))


sd = torch.load(ck, map_location="cpu", weights_only=True)
out = {}
for k, v in sd.items():
    out[shift(k)] = v
    m = R.match(k)
    if m and int(m.group(1)) == p and not m.group(2).startswith("q_final"):
        out["blocks.%d.%s" % (p + 1, m.group(2))] = v.clone()
out["blocks.%d.nt_g_mix" % (p + 1)] = torch.zeros(1)
out["blocks.%d.nt_g_mlp" % (p + 1)] = torch.zeros(1)
torch.save(out, oc)
Q = np.load(qr)
np.savez(oq, **{shift(k): Q[k] for k in Q.files})
print("%d -> %d keys, npz %d keys; repeat layer %d" % (len(sd), len(out), len(Q.files), p))
