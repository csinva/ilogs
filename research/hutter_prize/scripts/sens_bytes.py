"""Bytes side of the mixed-precision sensitivity scan (sweeps/sens01.txt): for every site group of q02_e16_lrh, re-grid
its deployed int4 weights to L levels with per-row MSE-fit scales (as score_model.py --levels does) and report the static
code entropy (bits per weight, pooled per group) and the relative error energy. Writes results/sens_bytes.json, which
sens_table.py joins with the GPU scores in results/sens.jsonl.
Run: /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python scripts/sens_bytes.py
"""
import json, os, re
import numpy as np
import torch

CK = '/data20/chandan.singh/hutter/runs/qat/q02_e16_lrh/model.tch'
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'sens_bytes.json')
TYPES = dict(q=r'attention\.query_projection', k=r'attention\.key_projection', v=r'attention\.value_projection',
             o=r'attention\.output_projection', fg=r'forget_gate_projection', og=r'output_gate_projection',
             up=r'mlp\.up', dn=r'mlp\.down')
GROUPS = {f'{n}_L{L}': (r, L) for n, r in TYPES.items() for L in (7, 5, 3)}
for b in range(12):
    GROUPS[f'b{b}up_L5'] = (rf'blocks\.{b}\.mlp\.up', 5); GROUPS[f'b{b}dn_L5'] = (rf'blocks\.{b}\.mlp\.down', 5)
    GROUPS[f'b{b}att_L5'] = (rf'blocks\.{b}\.attention\.(query|key|value|output)_projection', 5)


def regrid(D, L, n_grid=48):
    """per-row MSE-optimal scale for L symmetric levels (grid search around max|row| / qmax); returns codes and error"""
    q = (L - 1) // 2; m = np.abs(D).max(1, keepdims=True) / q + 1e-12
    best_e = np.full((D.shape[0], 1), np.inf); best_c = None
    for f in np.linspace(0.25, 1.05, n_grid):
        s = m * f; c = np.clip(np.round(D / s), -q, q); e = ((D - s * c) ** 2).sum(1, keepdims=True)
        upd = e < best_e; best_e = np.where(upd, e, best_e)
        best_c = c if best_c is None else np.where(upd, c, best_c)
    return best_c.astype(np.int8), float(best_e.sum())


def H(codes):
    _, n = np.unique(np.concatenate([c.ravel() for c in codes]), return_counts=True); p = n / n.sum()
    return float(-(p * np.log2(p)).sum())


sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(CK, map_location='cpu').items()}
dep = {}
for k, v in sd.items():
    sk = k[:-6] + 'quantize_weight.scale'
    if k.endswith('.weight') and sk in sd:
        s = sd[sk].float().to(torch.bfloat16).float().view(-1, 1).numpy(); w = v.float().view(s.shape[0], -1).numpy()
        dep[k[:-7]] = s * np.clip(np.round(w / s), -7, 7)
res = {}
for g, (rx, L) in GROUPS.items():
    names = [n for n in dep if re.search(rx, n)]; n_w = sum(dep[n].size for n in names)
    c15 = [np.clip(np.round(dep[n] / (np.abs(dep[n]).max(1, keepdims=True) / 7 + 1e-12)), -7, 7) for n in names]  # only for counting; exact codes below
    cods, err, energy = [], 0.0, 0.0
    for n in names:
        c, e = regrid(dep[n], L); cods.append(c); err += e; energy += float((dep[n] ** 2).sum())
    base = []
    for n in names:
        s = sd[f'{n}.quantize_weight.scale'].float().to(torch.bfloat16).float().view(-1, 1).numpy()
        base.append(np.clip(np.round(sd[f'{n}.weight'].float().view(s.shape[0], -1).numpy() / s), -7, 7))
    h15, hL = H(base), H(cods)
    res[g] = dict(sites=len(names), weights=n_w, levels=L, bits15=h15, bitsL=hL, rel_err=err / energy,
                  bytes_saved_per_copy=n_w * (h15 - hL) / 8 * 1.0093)
    print(g, res[g], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
