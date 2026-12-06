#!/usr/bin/env python3
"""Step 0, second half: order-0 entropy of int codes, shipped (QAT) weights vs b3_e0400 rounded to the same per-row grid.

For every quantized tensor of the shipped model (qrow from shipped_qrow.npz: qmax 1/3/7 per row) the codes are
  shipped: round(w / s) with the shipped bf16 scale,
  b3 absmax: round(w_b3 / s) with s = max|row| / qmax,
  b3 mse: per-row scale = f * max|row| / qmax, f from a grid in [0.3, 1] minimizing the row's squared error.
Entropy is order-0 per tensor (one histogram per tensor), reported as bits/weight over all quantized weights,
next to the container's measured 3.18 bits/weight (context-coded, so lower than order-0).
  $NT_PY step0_entropy.py <shipped_strict.tch> <shipped_qrow.npz> <b3_e0400_model.tch | -> <out.json>
With "-" instead of b3 only the codes of the given strict checkpoint are measured: since the container codes at
order-0 entropy (3.180 here vs 3.18 measured), "shipped" bits/weight x weights / 8 is a container size proxy for a
QAT run's model.tch (use the run's qrow).
"""
import json, sys
import numpy as np, torch

ck, qr, b3p, out = sys.argv[1:5]
sd = torch.load(ck, map_location="cpu", weights_only=True)
b3 = None if b3p == "-" else torch.load(b3p, map_location="cpu", weights_only=True)
Q = np.load(qr)


def ent(c):
    _, n = np.unique(c, return_counts=True)
    p = n / n.sum()
    return float(-(p * np.log2(p)).sum() * c.size)


def rmse_codes(w, qmax, fs=np.linspace(0.3, 1.0, 36)):
    am = np.abs(w).max(1, keepdims=True) + 1e-30
    best_e, best_c = None, None
    for f in fs:
        s = f * am / qmax
        c = np.clip(np.round(w / s), -qmax, qmax)
        e = ((c * s - w) ** 2).sum(1, keepdims=True)
        if best_e is None:
            best_e, best_c = e, c
        else:
            take = e < best_e
            best_e = np.where(take, e, best_e); best_c = np.where(take, c, best_c)
    return best_c


tot = {"n": 0, "shipped": 0.0, "b3_absmax": 0.0, "b3_mse": 0.0}
per = {}
for qn in Q.files:
    base = qn.rsplit(".quantize_weight", 1)[0]
    w = sd[base + ".weight"].float().numpy().astype(np.float64)
    s = sd[qn + ".scale"].to(torch.bfloat16).double().numpy().reshape(-1, 1)
    qm = Q[qn].astype(np.float64).reshape(-1, 1)
    cs = np.clip(np.round(w / s), -qm, qm)
    r = {"n": int(w.size), "shipped": ent(cs), "b3_absmax": 0.0, "b3_mse": 0.0}
    if b3 is not None:
        wb = b3[base + ".weight"].float().numpy().astype(np.float64)
        r["b3_absmax"] = ent(np.clip(np.round(wb / (np.abs(wb).max(1, keepdims=True) / qm + 1e-30)), -qm, qm))
        r["b3_mse"] = ent(rmse_codes(wb, qm))
    per[qn] = {k: (v / r["n"] if k != "n" else v) for k, v in r.items()}
    for k in tot:
        tot[k] += r[k]
res = {"weights": tot["n"], "code_bytes_order0": tot["shipped"] / 8, "bits_per_weight": {k: tot[k] / tot["n"] for k in ("shipped", "b3_absmax", "b3_mse")},
       "container_bits_per_weight": 3.18, "per_tensor": per}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_tensor"}))
