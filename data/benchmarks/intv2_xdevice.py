"""Cross-device round trip of ilogs-int-v2: zip on the H100 with the CUDA int-v2 engine (IntV2Engine, fused integer CDF) and
the native range coder, unzip on another machine (the MacBook) with the int64 reference forward (ilogs/finetune/intv2_ref.py)
and the same native range coder compiled there; the tokens must come back unchanged.

    zip   (GPU): python intv2_xdevice.py zip --model <int-v2 model.safetensors> --cfg <float model dir> --text <file> --n 256 --out x.json
    unzip (any): python intv2_xdevice.py unzip --ref <dir of intv2_ref.py> --native <dir holding ilogs/_native> --model <model> --inp x.json --out y.json
"""
import argparse, base64, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch


def zip_(a):
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from ilogs import engine_intv2_coder as IC
    from ilogs import _native
    from ilogs.engine_intv2 import tiles_for
    from ilogs.finetune.intv2_ref import IntV2
    tok = AutoTokenizer.from_pretrained(a.cfg)
    text = open(a.text, encoding="utf-8", errors="replace").read()
    ids = [tok.eos_token_id] + tok(text[a.offset:a.offset + 40 * a.n], add_special_tokens=False)["input_ids"][:a.n]
    T = len(ids)
    cfg = json.load(open(Path(a.cfg) / "config.json"))
    e = IC.IntV2Engine(a.model, 2, T + 64, cfg)
    t = torch.tensor(ids, device="cuda")
    rs, rp, tl_ = tiles_for([1], [0], [T - 1], 16)
    lg = e.logits(e.forward(t[:-1], rs, rp, tl_, qt=16))
    lo, hi = IC.bounds_fused(lg, t[1:])
    ref = IntV2(a.model, "cuda")
    x = ref.forward(t[None])
    rl = ref.logits(x.reshape(-1, 1024))[:-1]
    rlo, rhi = ref.bounds(rl, t[1:])
    same = bool(torch.equal(lo, rlo) and torch.equal(hi, rhi))
    enc = _native.encoder_new()
    _native.encode_bounds(enc, np.ascontiguousarray(lo.cpu().numpy()), np.ascontiguousarray(hi.cpu().numpy()))
    data, pad = _native.terminate(enc)
    raw = tok.decode(ids[1:]).encode()
    json.dump(dict(model_sha256=hashlib.sha256(open(a.model, "rb").read()).hexdigest(), tokens=ids, data=base64.b64encode(data).decode(),
                   padding=pad, coded_bytes=len(data), raw_bytes=len(raw), ratio=len(raw) / len(data), engine_equals_reference=same,
                   device=torch.cuda.get_device_name()), open(a.out, "w"))
    print("zip", T, "tokens", len(raw), "bytes ->", len(data), "ratio", round(len(raw) / len(data), 3), "engine == reference:", same)


def unzip(a):
    sys.path.insert(0, a.native); sys.path.insert(0, a.ref)
    from ilogs import _native
    import intv2_ref as R
    X = json.load(open(a.inp))
    assert hashlib.sha256(open(a.model, "rb").read()).hexdigest() == X["model_sha256"], "model differs"
    torch.set_num_threads(a.threads)
    m = R.IntV2(a.model, "cpu")
    dec = _native.decoder_new(base64.b64decode(X["data"]), X["padding"])
    out = [X["tokens"][0]]
    T = len(X["tokens"])
    t0 = time.time()
    for i in range(1, T):
        x = m.forward(torch.tensor([out]))
        lg = m.logits(x.reshape(-1, 1024)[-1:])
        d = (lg.amax(-1, keepdim=True) - lg).clamp(max=m.exp_cdf.shape[0] - 1)
        P = torch.cumsum(m.exp_cdf[d], -1)
        V = P.shape[1]
        C = P[:, -1:]
        k = (R.bitlen(C) - 32).clamp(min=0)
        Cs, Bq = C >> k, R.TOTAL - 2 * V
        j = torch.arange(1, V + 1)
        cdf = torch.cat([torch.zeros(1, dtype=torch.int64), ((P[0] >> k[0]) * Bq) // Cs[0] + 2 * j]).numpy().astype(np.uint32)
        out.append(int(_native.decode(dec, cdf)))
    ok = out == X["tokens"]
    res = dict(tokens=T, roundtrip=ok, first_diff=None if ok else next(i for i, (p, q) in enumerate(zip(out, X["tokens"])) if p != q),
               s=round(time.time() - t0, 1), machine=a.machine, zipped_on=X["device"], ratio=X["ratio"])
    json.dump(res, open(a.out, "w"), indent=1)
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zip"); z.add_argument("--model", required=True); z.add_argument("--cfg", required=True)
    z.add_argument("--text", required=True); z.add_argument("--n", type=int, default=256); z.add_argument("--offset", type=int, default=0)
    z.add_argument("--out", required=True)
    u = sub.add_parser("unzip"); u.add_argument("--ref", required=True); u.add_argument("--native", required=True)
    u.add_argument("--model", required=True); u.add_argument("--inp", required=True); u.add_argument("--out", required=True)
    u.add_argument("--threads", type=int, default=16); u.add_argument("--machine", default="")
    a = ap.parse_args()
    (zip_ if a.cmd == "zip" else unzip)(a)
