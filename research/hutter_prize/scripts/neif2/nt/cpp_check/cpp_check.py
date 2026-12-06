#!/usr/bin/env python3
"""Compare the GPU scorer (nt/score.py --dump-docs) with neif2's C++ engine (tf1_harness) on the same rows.

    cpp_check.py <dump dir of score.py> <container> <harness binary> <out.json>

Writes the dumped documents in the harness input format, runs the harness (through the noble rootfs loader if the
binary needs it; the harness is static, so it runs directly), and reports per scored row: nats/token of both, the
relative difference of the summed NLL, mean and max |dNLL|, and the max |dp| over all probabilities.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.environ.get("TFT_TREE", "/data20/chandan.singh/hutter/neif2/train_tree"))
from zctx import zpaket  # noqa: E402

V = 208


def main():
    ddir, cont, harness, out = sys.argv[1:5]
    files = sorted(glob.glob(os.path.join(ddir, "doc*.npz")))
    docs = [dict(np.load(f)) for f in files]
    inp = os.path.join(ddir, "harness_in.bin")
    with open(inp, "wb") as fh:
        fh.write(np.int32(len(docs)).tobytes())
        for d in docs:
            t, p, mb, cl = zpaket.unpack(np.asarray(d["eingabe"]), 2)
            rows = np.stack([t, p[0], p[1], mb, cl], 1).astype(np.int32)
            fh.write(np.int32(len(rows)).tobytes())
            fh.write(rows.tobytes())
            fh.write(np.ascontiguousarray(d["priors"].astype(np.float16)).view(np.uint16).tobytes())
    outp = os.path.join(ddir, "harness_out.f32")
    if os.environ.get("REUSE") and os.path.exists(outp):   # harness output of an earlier call on the same dump
        r = subprocess.CompletedProcess([], 0, "", "(reused %s)" % outp)
    else:
        r = subprocess.run([harness, cont, inp, outp], capture_output=True, text=True)
    print(r.stderr.strip())
    assert r.returncode == 0, r.stderr
    cp = np.fromfile(outp, dtype=np.float32)
    off = 0
    tot_g = tot_c = 0.0
    n = 0
    dn = []
    maxdp = 0.0
    per = []
    for d in docs:
        L = len(d["eingabe"])
        pc = cp[off: off + L * V].reshape(L, V)
        off += L * V
        pg = d["probs"]
        m = d["bewerte"].astype(bool)
        tgt = d["ziel_tok"].astype(np.int64)
        nc = -np.log(np.maximum(pc[np.arange(L), tgt], 1e-30))[m]
        ng = d["nll"][m].astype(np.float64)
        tot_g += ng.sum()
        tot_c += nc.sum()
        n += int(m.sum())
        dn.append(nc - ng)
        maxdp = max(maxdp, float(np.abs(pc[m] - pg[m]).max()))
        per.append({"doc": int(d["doc"]), "rows": L, "scored": int(m.sum()), "gpu_nats": float(ng.mean()),
                    "cpp_nats": float(nc.mean())})
    assert off == len(cp)
    dn = np.concatenate(dn)
    res = {"docs": len(docs), "scored": n, "gpu_nats_per_tok": float(tot_g / n), "cpp_nats_per_tok": float(tot_c / n),
           "rel_diff_total": float((tot_c - tot_g) / tot_g), "mean_abs_dnll": float(np.abs(dn).mean()),
           "max_abs_dnll": float(np.abs(dn).max()), "max_abs_dp": maxdp, "harness": r.stderr.strip(), "per_doc": per}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_doc"}, indent=1))


if __name__ == "__main__":
    main()
