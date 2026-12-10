"""A GB archive's H100 zip against the spec, segment by segment: rebuilds the coder as xplat/iv2_make_gb.py does (version coder
options, --model / --int-model / --segment overrides, the same inputs and marker), runs gb_archive.compress_archive with
EngineCoder's engine forward wrapped to keep the int residual of every coded row (per segment, markers included), then
recomputes each segment with the spec (intv3_ref IntV3 on cuda, the same integer program as cpu) and reports the first
segment / position whose residual differs, and the first layer there (the per-layer residual of the spec vs a single-segment
IntV3Fast run is not needed: the engine's rows are compared directly).

    python data/benchmarks/gb_zip_vs_spec.py --version ilogs-gpu-v16.4 --files <at_*.txt> --kb 1000 --marker 151669 --segment 8192
        --model <merged> --int-model <int>/model.safetensors --out <json> [--max-segs N]
Token ids are kept in memory only; no text is printed.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--kb", type=int, default=1000)
    ap.add_argument("--marker", type=int, default=None)
    ap.add_argument("--segment", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--int-model", default=None)
    ap.add_argument("--no-vmask", action="store_true")
    ap.add_argument("--max-segs", type=int, default=0)
    ap.add_argument("--archive", default=None, help="the archive made by iv2_make_gb.py: its sha is compared with this run's")
    ap.add_argument("--segs-out", default=None, help="npz of every segment's coded ids (markers included), arr_<k>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ilogs import versions, gb_archive
    from ilogs.engine_coder import EngineCoder
    from ilogs.finetune import intv3_ref as R3
    V = versions.VERSIONS[a.version]
    kw = dict(V["coder"], **({"int_model": a.int_model} if a.int_model else {}), **({"segment": a.segment} if a.segment else {}))
    c = EngineCoder(a.model or V["model"], **kw)
    raws = [open(f, "rb").read()[:a.kb * 1000] for f in a.files]
    if V.get("minify"):
        from ilogs.minify import minify_exact
        raws = [minify_exact(r)[0] for r in raws]
    x = [r.decode("utf-8", "replace") for r in raws]
    c.decompress_many(c.compress_many(["hello\n" * 50]))  # warm-up as iv2_make_gb.py

    cap = dict(segs=None, calls=None, ci=0, rows={})
    zb = EngineCoder._zip_bounds

    def zip_bounds(self, segs):
        cap["segs"] = [np.asarray(s, dtype=np.int64) for s in segs]
        cap["calls"] = self._zip_calls([len(s) for s in segs], self.slots)
        cap["ci"] = 0
        return zb(self, segs)
    EngineCoder._zip_bounds = zip_bounds
    fwd = c.eng.forward

    def forward(tokens, slots, pos, tiles, qt=8):
        h = fwd(tokens, slots, pos, tiles, qt)
        if cap["calls"] is not None and cap["ci"] < len(cap["calls"]):
            call = cap["calls"][cap["ci"]]; cap["ci"] += 1
            r = 0
            hc = h.to(torch.int32).cpu().numpy()
            for k, s0, t in call:
                buf = cap["rows"].setdefault(k, np.zeros((len(cap["segs"][k]), 1024), np.int32))
                buf[s0:s0 + t] = hc[r:r + t]; r += t
        return h
    c.eng.forward = forward
    t0 = time.time()
    blob = gb_archive.compress_archive(c, x, vmask=not a.no_vmask, marker=a.marker)
    res = dict(version=a.version, model=a.model, int_model=a.int_model, segment=c.segment, slots=c.slots, ring_rows=c.ring_rows,
               windows=c.eng.windows, zip_s=round(time.time() - t0, 1), archive_sha256=hashlib.sha256(blob).hexdigest(), archive_bytes=len(blob),
               segments=len(cap["segs"]), calls=len(cap["calls"]), captured=len(cap["rows"]))
    if a.segs_out:  # the coded segments (token ids with markers, no text) for the Mac divergence dump
        np.savez_compressed(a.segs_out, *cap["segs"])
    if a.archive:
        res["archive_matches_file"] = hashlib.sha256(open(a.archive, "rb").read()).hexdigest() == res["archive_sha256"]
    print(json.dumps(res), flush=True)
    start = c.start
    del c
    torch.cuda.empty_cache()
    m = R3.IntV3(a.int_model, "cuda")
    bad = []
    n = len(cap["segs"]) if not a.max_segs else min(a.max_segs, len(cap["segs"]))
    for k in range(n):
        q = cap["segs"][k]
        if not len(q):
            continue
        ids = torch.from_numpy(np.concatenate([[start], q[:-1]])).to("cuda")
        xr = m.forward(ids[None])[0]
        sat = xr.clamp(-(1 << 31), (1 << 31) - 1).to(torch.int32).cpu().numpy()
        d = np.nonzero((sat != cap["rows"][k]).any(-1))[0]
        if d.size:
            mk = int((q == a.marker).sum()) if a.marker is not None else 0
            bad.append(dict(segment=k, len=int(len(q)), markers=mk, positions_bad=int(d.size), first=int(d[0]), first8=d[:8].tolist(),
                            max_abs=int(np.abs(sat[d[0]].astype(np.int64) - cap["rows"][k][d[0]]).max())))
            print("bad", json.dumps(bad[-1]), flush=True)
            if len(bad) >= 8:
                break
        if k % 50 == 0:
            print("checked", k, "of", n, "bad", len(bad), round(time.time() - t0), "s", flush=True)
    res.update(checked=k + 1, bad_segments=bad)
    json.dump(res, open(a.out, "w"), indent=1)
    print("done", len(bad), "bad segments of", k + 1, flush=True)


if __name__ == "__main__":
    main()
