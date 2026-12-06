#!/usr/bin/env python3
"""L3 gate: greedy +-1 flips of int4 codes on the exact strict objective (one GPU).

1. Strict fp32 model (shipped_strict.tch + per-row qmax).  Page sets: A = documents with index % 16 == a, B = % 16 == b.
2. On A: g = d(sum NLL)/dw and F = sum over micro-batches of (d NLL_mb / dw)^2 for the target weight matrices
   (STE: the gradient w.r.t. the dequantized weight passes to w, codes q = w / s).
3. Each +-1 code change d (within [-qmax, qmax]) gets the predicted change of the summed NLL on A,
   dL = g d s + 0.5 F (d s)^2; the best direction per weight is kept, flips with dL < 0 are ranked.
4. For K in --ks: apply the top-K flips, strict-evaluate on B (and A), report nats/token deltas and the change of the
   order-0 code entropy of the touched rows (a proxy for container bits; the exact size needs the container writer).
Writes <out>.json and, with --save-best, the state dict of the best K (on B) as <out>_bestK.tch.

  source nt/env.sh; PKG=<pkg> $NT_PY l3_polish.py --out R.json --layers 7 12 --ks 100 1000 5000 20000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
sys.path.insert(0, T3 + "/tree")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import rx3a  # noqa: E402
from tft import runner as tftrun  # noqa: E402
from score import build, prefetch  # noqa: E402


def eval_docs(raw, data, docs, device):
    groups = list(data._iter_micro_batch_articles(docs, drop_last=False))
    L = torch.zeros((), dtype=torch.float64, device=device)
    C = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for mb in prefetch(data._make_micro_batch(g) for g in groups):
            L += raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                     cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None).double()
            C += mb.loss_mask.sum().double()
    return (L / C).item(), int(C.item())


def code_entropy(q):
    """order-0 entropy (bits) of a code matrix, summed over rows (per-row histograms)"""
    tot = 0.0
    for r in q:
        c = np.bincount(r - r.min()).astype(np.float64)
        p = c[c > 0] / c.sum()
        tot += -(p * np.log2(p)).sum() * len(r)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data20/chandan.singh/hutter/neif2/ckpt/shipped_strict.tch")
    ap.add_argument("--mixed", default="/data20/chandan.singh/hutter/neif2/ckpt/shipped_qrow.npz")
    ap.add_argument("--cfg", default="/data20/chandan.singh/hutter/neif2/ckpt/arch_cfg.json")
    ap.add_argument("--layers", type=int, nargs="+", default=[7, 12])
    ap.add_argument("--mats", nargs="+", default=["mlp.up", "mlp.down"])
    ap.add_argument("--a", type=int, default=0)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--mod", type=int, default=16)
    ap.add_argument("--ks", type=int, nargs="+", default=[100, 1000, 5000, 20000])
    ap.add_argument("--out", required=True)
    ap.add_argument("--toward-zero", action="store_true")
    ap.add_argument("--save-best", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    raw, cfg = build(a.cfg, "fp32", a.ckpt, a.mixed, device)
    data = tftrun.make_data_loader(1, device, 0, 1)
    n = data.n_articles
    A = [d for d in range(n) if d % a.mod == a.a]
    B = [d for d in range(n) if d % a.mod == a.b]
    mods = dict(raw.named_modules())
    targets = []
    for l in a.layers:
        for m in a.mats:
            name = "blocks.%d.%s" % (l, m)
            lin = mods[name]
            q = lin.quantize_weight
            targets.append((name, lin.weight, q))
    t0 = time.time()
    base_B, nB = eval_docs(raw, data, B, device)
    base_A, nA = eval_docs(raw, data, A, device)
    print("base: A %.6f nats/token (%d), B %.6f (%d), %.0f s" % (base_A, nA, base_B, nB, time.time() - t0), flush=True)

    # gradients on A
    for p in raw.parameters():
        p.requires_grad_(False)
    for _, w, _ in targets:
        w.requires_grad_(True)
    G = [torch.zeros_like(w, dtype=torch.float64) for _, w, _ in targets]
    F = [torch.zeros_like(w, dtype=torch.float64) for _, w, _ in targets]
    groups = list(data._iter_micro_batch_articles(A, drop_last=False))
    raw.eval()
    t0 = time.time()
    for mb in prefetch(data._make_micro_batch(g) for g in groups):
        loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                   cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
        grads = torch.autograd.grad(loss, [w for _, w, _ in targets])
        for i, g in enumerate(grads):
            G[i] += g.double()
            F[i] += g.double() ** 2
    print("gradients on A: %d micro-batches, %.0f s" % (len(groups), time.time() - t0), flush=True)

    # candidate flips
    cands = []   # (dL, target index, flat index, d)
    info = {}
    for i, (name, w, q) in enumerate(targets):
        with torch.no_grad():
            s = q.scale.detach().view(-1).to(torch.bfloat16).double()   # the bf16 scale the strict path uses
            qrow = q.qrow.view(-1).double()
            codes = torch.round(w.detach().double() / s[:, None])
            best = torch.zeros_like(codes)
            bestd = torch.zeros_like(codes)
            for d in (-1.0, 1.0):
                ok = (codes + d).abs() <= qrow[:, None]
                if a.toward_zero:   # only flips that shrink |q| (they never add container bits under a peaked code model)
                    ok &= (codes + d).abs() < codes.abs()
                dw = d * s[:, None]
                dl = G[i] * dw + 0.5 * F[i] * dw * dw
                dl = torch.where(ok, dl, torch.full_like(dl, float("inf")))
                take = dl < best
                best = torch.where(take, dl, best)
                bestd = torch.where(take, torch.full_like(bestd, d), bestd)
            idx = torch.nonzero(best < 0).flatten() if best.dim() == 1 else torch.nonzero((best < 0).flatten()).flatten()
            vals = best.flatten()[idx]
            for v, j in zip(vals.cpu().tolist(), idx.cpu().tolist()):
                cands.append((v, i, j, bestd.flatten()[j].item()))
            info[name] = {"weights": int(codes.numel()), "candidates": int(len(idx)), "codes": codes.cpu().numpy().astype(np.int64)}
    cands.sort()
    print("candidates with predicted gain: %d" % len(cands), flush=True)
    orig = [w.detach().clone() for _, w, _ in targets]
    res = {"ckpt": a.ckpt, "layers": a.layers, "mats": a.mats, "base_A": base_A, "base_B": base_B, "nA": nA, "nB": nB,
           "n_candidates": len(cands), "ks": []}
    best_k, best_dB = None, 0.0
    for K in a.ks:
        K = min(K, len(cands))
        with torch.no_grad():
            for i, (_, w, _) in enumerate(targets):
                w.copy_(orig[i])
            ent_delta = 0.0
            touched = {}
            for v, i, j, d in cands[:K]:
                name, w, q = targets[i]
                r = j // w.shape[1]
                s = q.scale.detach().view(-1)[r].to(torch.bfloat16).float()
                w.view(-1)[j] += d * s
                touched.setdefault(i, set()).add(r)
            for i, rows in touched.items():
                name, w, q = targets[i]
                s = q.scale.detach().view(-1).to(torch.bfloat16).double()
                new = torch.round(w.detach().double() / s[:, None]).cpu().numpy().astype(np.int64)
                old = info[name]["codes"]
                rows = sorted(rows)
                ent_delta += code_entropy(new[rows]) - code_entropy(old[rows])
        pred = sum(c[0] for c in cands[:K]) / nA
        eB, _ = eval_docs(raw, data, B, device)
        eA, _ = eval_docs(raw, data, A, device)
        r = {"K": K, "pred_dA_nats": pred, "dA_nats": eA - base_A, "dB_nats": eB - base_B,
             "dB_bits": (eB - base_B) / math.log(2), "code_entropy_delta_bits": ent_delta}
        res["ks"].append(r)
        print("K %d: predicted dA %.6f, dA %.6f, dB %.6f nats/token (%.6f bits), order-0 code bits %+.0f"
              % (K, pred, r["dA_nats"], r["dB_nats"], r["dB_bits"], ent_delta), flush=True)
        if eB - base_B < best_dB:
            best_k, best_dB = K, eB - base_B
            if a.save_best:
                torch.save(raw.state_dict(), os.path.splitext(a.out)[0] + "_best.tch")
        json.dump(res, open(a.out, "w"), indent=1)
    res["best_K"] = best_k
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "ks"}), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
