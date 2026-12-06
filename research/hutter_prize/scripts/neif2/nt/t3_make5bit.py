#!/usr/bin/env python3
"""T3 start state: give the most Fisher-sensitive 4-bit rows a 5-bit grid (qmax 15), function-preserving.

    t3_make5bit.py <fisher.npz (fisher_alloc_a.py, levels incl. 7 and 15)> <strict.tch> <qrow.npz> <frac> <out prefix>

Rows with qmax 7 are ranked by Fisher distortion saved per extra bit, (D7 - D15) / (R15 - R7), from fisher.npz;
the top <frac> of all quantized rows get qmax 15 and half their bf16 scale (exact in bf16), so the codes become 2q and
the dequantized weights are unchanged.  Writes <out>_strict.tch and <out>_qrow.npz (use as init / mixed of qat_cont).
"""
import json
import sys

import numpy as np
import torch

fz, ck, qr, frac, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
F = np.load(fz)
Q = dict(np.load(qr))
sd = torch.load(ck, map_location="cpu", weights_only=True)
levels_note = None
rows = []
for qn in Q:
    D, R = F[qn + "|D"], F[qn + "|Rc"] if (qn + "|Rc") in F.files else F[qn + "|R"]
    # levels of fisher_alloc_a are in the config order; we use [1, 3, 7, 15] -> indices 2 and 3
    gain = (D[:, 2] - D[:, 3]) / np.maximum(R[:, 3] - R[:, 2], 1.0)
    for r in np.flatnonzero(Q[qn] == 7):
        rows.append((gain[r], qn, int(r)))
n_all = sum(len(v) for v in Q.values())
k = int(round(frac * n_all))
rows.sort(key=lambda t: -t[0])
up = {}
for g, qn, r in rows[:k]:
    up.setdefault(qn, []).append(r)
for qn, rs in up.items():
    Q[qn] = Q[qn].astype(np.float32).copy()
    Q[qn][rs] = 15
    key = qn + ".scale"
    s = sd[key].view(-1).clone()
    s[rs] = s[rs] / 2
    sd[key] = s.view(sd[key].shape)
torch.save(sd, out + "_strict.tch")
np.savez(out + "_qrow.npz", **{k_: v.astype(np.float32) for k_, v in Q.items()})
print(json.dumps({"rows_total": n_all, "rows_5bit": k, "tensors_touched": len(up)}))
