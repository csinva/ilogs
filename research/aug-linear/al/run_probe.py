"""Fit a probe on saved embeddings: results/probe/<emb>/<task>__<head>[__tag].json

Embeddings: WORK/emb/<emb>/<task>/<split>.npy (rows aligned with the task parquet).
Usage: python -m al.run_probe --emb luxical-two --task arxiv_subject --head mlp
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from al.probe import run_probe
from al.tasks import SPLITS, WORK, load_split

RESULTS = Path(__file__).resolve().parents[1] / "results" / "probe"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--head", default="mlp", choices=["mlp", "linear"])
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--l2norm", action="store_true", help="L2-normalize embeddings before the probe")
    ap.add_argument("--norm", default="none", choices=["none", "len", "l2"],
                    help="len: divide the n-gram sum by the document's n-gram count (mean; keeps one coefficient per"
                         " n-gram); l2: unit-normalize each document vector")
    ap.add_argument("--std", type=int, default=None, help="standardize features (default: on for linear head and"
                    " for Aug-Linear sums, off for Luxical as in the paper)")
    ap.add_argument("--feat", default="", help="feature suffix for all splits, e.g. _tfidf")
    ap.add_argument("--v2", action="store_true", help="val/test from n-grams seen in train only (cached table)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = RESULTS / a.emb / f"{a.task}__{a.head}{'__' + a.tag if a.tag else ''}.json"
    if out.exists() and not a.force:
        print("exists", out)
        raise SystemExit
    d = WORK / "emb" / a.emb / a.task
    X, y = {}, {}
    for s in SPLITS:
        f = d / f"{s}{a.feat}{'_v2' if a.v2 and s != 'train' else ''}.npy"
        X[s] = np.load(f).astype(np.float32)
        if a.l2norm or a.norm == "l2":
            X[s] /= np.linalg.norm(X[s], axis=1, keepdims=True) + 1e-9
        elif a.norm == "len":
            n = np.load(d / f"{s}{'_v2' if a.v2 and s != 'train' else ''}_len.npy")
            X[s] /= np.maximum(n, 1)[:, None]
        y[s] = load_split(a.task, s)[1]
    t0 = time.time()
    std = bool(a.std) if a.std is not None else (a.head == "linear" or not a.emb.startswith("luxical"))
    r = run_probe(a.task, X, y, head=a.head, lr=a.lr, weight_decay=a.wd, std=std)
    r |= {"emb": a.emb, "task": a.task, "feat": a.feat, "v2": a.v2, "l2norm": a.l2norm, "norm": a.norm, "dim": int(X["train"].shape[1]),
          "probe_sec": time.time() - t0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "runs"}))
