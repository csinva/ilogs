#!/usr/bin/env python3
"""Document subsets of a neif2 training package, for cheap scoring and training (doc indices into the package).

  subsets.py make <pkg dir> <out dir>      writes contig{1,5}.npy (a contiguous run of documents starting at 45 % of
                                           the rows) and rand{1,5}.npy (random documents, seed 0), each holding about
                                           1 % / 5 % of the package's rows, plus subsets.json (sizes)
  subsets.py score-npz <perdoc.npz> <docs.npy> ...   nats/token of a scored checkpoint (score.py's .perdoc.npz) on subsets

Documents are the coder's pieces (pages cut at 2^17 coded positions).  The subsets do not copy data: the trainer and
the scorer read the package files (mmap) and only touch these documents (launch.py NT_SUBSET, score.py --only).
"""
import json
import os
import sys

import numpy as np


def make(pkg, out):
    rows = np.fromfile(os.path.join(pkg, "doc-rows.int64"), dtype=np.int64)
    L = np.diff(rows)
    n, tot = len(L), int(L.sum())
    os.makedirs(out, exist_ok=True)
    info = {"pkg": pkg, "n_docs": n, "rows": tot, "subsets": {}}
    cum = np.cumsum(L)
    for pct in (1, 5):
        want = tot * pct / 100
        a = int(np.searchsorted(cum, 0.45 * tot))
        b = int(np.searchsorted(cum, cum[a] + want)) + 1
        contig = np.arange(a, min(b, n), dtype=np.int64)
        rng = np.random.default_rng(0)
        perm = rng.permutation(n)
        k = int(np.searchsorted(np.cumsum(L[perm]), want)) + 1
        rand = np.sort(perm[:k]).astype(np.int64)
        for name, d in (("contig%d" % pct, contig), ("rand%d" % pct, rand)):
            np.save(os.path.join(out, name + ".npy"), d)
            info["subsets"][name] = {"docs": int(len(d)), "rows": int(L[d].sum()),
                                     "frac_rows": float(L[d].sum() / tot),
                                     "first_doc": int(d[0]), "last_doc": int(d[-1])}
    json.dump(info, open(os.path.join(out, "subsets.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def score_npz(npz, docs):
    z = np.load(npz)
    for p in docs:
        d = np.load(p)
        L, C = z["loss"][d].sum(), z["cnt"][d].sum()
        print("%s: %.6f nats/token over %d scored positions (%d docs)" % (p, L / C, C, len(d)))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        score_npz(sys.argv[2], sys.argv[3:])
