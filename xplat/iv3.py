"""ilogs-int-v3 (v14) on any torch device (Mac GPU / CPU, CUDA): the integer program of ilogs/finetune/intv3_ref.py (the
spec; read its docstring points 1-6), as a subclass of xplat/iv2.py's IntV2M (KV cache, rings for windowed layers, exact
chunked fp32 GEMMs, no float64). What int-v3 changes, and why it stays exact here:
  - vocabulary from the file (meta["vocab"]); head.w has vocab_rows (padded to 64) rows, the padding is never used;
  - tied int8 embedding: x0 = requant(head.w[t] * head.m[t], -(16 + E));
  - static int8 sites (per layer x1, x2, a, d): rs = 1, rs0 = 0; norm8s divides (mN << 30) // n exactly (intops.idiv);
  - int8 head: acc = X8 . head.w[t] (int8 x int8 over 1024: < 2^24, exact in fp32), t = acc * m, logit =
    clamp(requant(t * hr, shh - rs0 - hb), +-2^30) in int64 (|t * hr| < 2^45);
  - int8 q per row (meta q = r8): Q8 = clamp(requant(Q15, e), +-127), e = max(0, bitlen(max |Q15|) - 7); scores Q8 . K8
    (127^2 * 128 < 2^24: one fp32 matmul) and the row's shift SH - e (a left shift when negative);
  - RoPE tables of 131,072 rows.

    python xplat/iv3.py --model <int-v3 model.safetensors> --vector <int_v3_test_vector.json> [--device mps] [--step-long]
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O  # noqa: E402
import iv2  # noqa: E402
from iv2 import DM, F32, FF, G, H, HD, HK, I64, QMAX, SAT, Lin, req8, rowscale, sha  # noqa: E402,F401

FORMAT = "ilogs-int-v3"
FRES = 16


class IntV3M(iv2.IntV2M):
    def __init__(self, path, device="cpu", int_mm=None):
        from safetensors import safe_open
        self.dev = dev = torch.device(device)
        if int_mm is None:
            int_mm = dev.type == "cpu" and os.environ.get("IV2_INT_MM", "1") != "0"
        self.int_mm = int_mm
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT, self.meta["format"]
            assert self.meta.get("window_rule", iv2.WINDOW_RULE) == iv2.WINDOW_RULE, self.meta.get("window_rule")
            g = lambda n: f.get_tensor(n)  # noqa: E731
            self.cos, self.sin = g("rope.cos").to(I64).to(dev), g("rope.sin").to(I64).to(dev)
            self.sig, self.exp_cdf = g("tab.sig").to(I64).to(dev), g("tab.exp_cdf").to(I64).to(dev)
            self.V, self.E = int(self.meta["vocab"]), int(self.meta["emb_log2step"])
            self.q8 = self.meta.get("q") == "r8"
            hw, hm = g("head.w"), g("head.m").to(I64)
            self.head_w8 = hw.to(dev)                                       # int8 [rows, 1024]: embedding rows
            self.head_m = hm.to(dev)                                        # [rows]
            self.head_wt = hw[:self.V].to(F32).t().contiguous().to(dev)     # fp32 [1024, V]: the real tokens only
            self.head_mv = hm[:self.V].to(dev)
            self.mh, self.shh = (int(v) for v in g("head.q"))
            self.Gf = g("Gf").to(I64).to(dev)
            self.layers = []
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in g(p + "qk")]
                lin = lambda n: Lin(g(p + n + ".w"), g(p + n + ".m"), g(p + n + ".sh"), dev, int_mm)  # noqa: E731
                self.layers.append(dict(qkv=lin("qkv"), o=lin("o"), gu=lin("gu"), down=lin("down"),
                                        G1=g(p + "G1").to(I64).to(dev), G2=g(p + "G2").to(I64).to(dev),
                                        Gq=g(p + "Gq").to(I64).to(dev), Gk=g(p + "Gk").to(I64).to(dev),
                                        ev=g(p + "ev").to(I64).repeat_interleave(G, 0).reshape(-1).to(dev),
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4],
                                        static=[int(v) for v in g(p + "static")],
                                        n1=[int(v) for v in g(p + "n1")], n2=[int(v) for v in g(p + "n2")],
                                        sa=int(g(p + "sa")[0]), sd=int(g(p + "sd")[0])))
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(len(self.layers))]
        self.L = len(self.layers)

    # ------------------------------------------------------------------ pieces
    def one(self, x):
        return torch.ones_like(x[..., :1]), torch.zeros_like(x[..., :1])

    def norm8s(self, x, Gn, mN, shN):
        """Static norm8 (spec point 3): rs = 1, rs0 = 0."""
        s0 = (O.bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
        xs = x >> s0
        n = O.isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        R = O.idiv(torch.full_like(n, mN << 30), n, qbits=46)
        y = (xs * R + (1 << 15)) >> 16
        return (((y * Gn + (1 << (shN - 1))) >> shN).clamp(-127, 127), *self.one(x))

    def site8(self, u, static, step):
        """int8 GEMM input of site a / d: static step (requant, clamp; rs = 1) or v2's row maximum."""
        if static:
            return (O.requant(u, torch.tensor(step, device=u.device)).clamp(-127, 127), *self.one(u))
        A8, M = req8(u)
        return (A8, *rowscale(M))

    def embed(self, tokens):
        t = tokens.to(self.dev)
        return O.requant(self.head_w8[t].to(I64) * self.head_m[t][..., None], torch.tensor(-(FRES + self.E), device=self.dev))

    def q8_rows(self, Q):
        """Q15 [..., 128] -> (Q8, e [..., 1]) with one power-of-two step per row (spec point 5)."""
        e = (O.bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        return O.requant(Q, e).clamp(-127, 127), e

    def _scores(self, qg, Kt):
        if not self.q8:
            return super()._scores(qg, Kt)
        return torch.matmul(qg.to(F32), Kt).to(I64)

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def forward(self, tokens, cache, pos0=0, per_layer=None):
        B, T = tokens.shape
        x = self.embed(tokens).view(B * T, DM)
        for l, (p, win) in enumerate(zip(self.layers, self.win)):
            s1, s2, sa, sd = p["static"]
            X1 = self.norm8s(x, p["G1"], *p["n1"]) if s1 else self.norm8(x, p["G1"])
            qkv = p["qkv"](*X1).view(B, T, -1)
            q = self.qk(qkv[..., :H * HD].reshape(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX, pos0)
            k = self.qk(qkv[..., H * HD:(H + HK) * HD].reshape(B, T, HK, HD), p["Gk"], p["mk"], p["shk"], 127, pos0)
            v = qkv[..., (H + HK) * HD:].clamp(-127, 127).reshape(B, T, HK, HD)
            SH = p["SH"]
            if self.q8:
                q, e = self.q8_rows(q)
                SH = SH - e                                                  # [B, T, 16, 1]
            sl = cache.slot(l, pos0) if cache.ring[l] else pos0
            cache.Kt[l][..., sl:sl + T] = k.permute(0, 2, 3, 1).to(F32)
            cache.V[l][:, :, sl:sl + T] = v.permute(0, 2, 1, 3).to(F32)
            o = self.attention(q, cache, l, pos0, SH, win).reshape(B * T, H * HD)
            x = (x + p["o"](*self.site8(o << p["ev"], sa, p["sa"]))).clamp(-SAT, SAT)
            X2 = self.norm8s(x, p["G2"], *p["n2"]) if s2 else self.norm8(x, p["G2"])
            gg, u = p["gu"](*X2).chunk(2, -1)
            x = (x + p["down"](*self.site8(self.silu_mul(gg, u), sd, p["sd"]))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x.view(B, T, DM)))
        return x.view(B, T, DM)

    @torch.no_grad()
    def logits(self, x, rows=512):
        """x int64 [R, 1024] -> int64 [R, V] logits in Q.10 (spec point 4), the V real tokens only."""
        X8, rs, rs0 = self.norm8(x, self.Gf)
        hs = rs * self.mh
        hb = (O.bitlen(hs) - 15).clamp(min=0)
        hr, s = hs >> hb, self.shh - rs0 - hb
        out = []
        for i in range(0, X8.shape[0], rows):
            t = torch.matmul(X8[i:i + rows].to(F32), self.head_wt).to(I64) * self.head_mv
            out.append(O.requant(t * hr[i:i + rows], s[i:i + rows]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids, step=False):
    tok = torch.tensor(ids, device=m.dev)
    B, T = tok.shape
    c = m.new_cache(B, T, ring=step)
    per = []
    if step:
        x = torch.cat([m.forward(tok[:, t:t + 1], c, t) for t in range(T)], 1)
    else:
        x = m.forward(tok, c, 0, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    return dict(embedding=sha(m.embed(tok)), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vector", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--step-long", action="store_true", help="also decode the long row token by token through the rings")
    a = ap.parse_args()
    O.kernels(torch.device(a.device))
    V = json.load(open(a.vector))
    t0 = time.time()
    m = IntV3M(a.model, a.device)
    print(f"load {time.time() - t0:.1f} s, device {a.device}, vocab {m.V}, q8 {m.q8}, static "
          f"{sum(sum(p['static']) for p in m.layers)} sites", flush=True)
    ok = True
    for name in ("short", "long"):
        ref = V[name]["cpu"]
        t0 = time.time()
        got = one_vector(m, V[name]["tokens"])
        good = {k: got[k] == ref[k] for k in ("embedding", "residual_after_layers", "logits", "bounds")}
        if not good["residual_after_layers"]:
            bad = [i for i, (x, y) in enumerate(zip(got["residual_after_layers"], ref["residual_after_layers"])) if x != y]
            print(f"  {name}: first layer that differs: {bad[0]}")
        ok &= all(good.values())
        print(f"{name} prefill: {good} ({time.time() - t0:.1f} s)", flush=True)
    if a.step_long:
        t0 = time.time()
        got = one_vector(m, V["long"]["tokens"], step=True)
        g2 = {k: got[k] == V["long"]["cpu"][k] for k in ("logits", "bounds")}
        ok &= all(g2.values())
        print(f"long steps (rings): {g2} ({time.time() - t0:.1f} s)", flush=True)
    print("IV3_VECTOR_OK" if ok else "IV3_VECTOR_FAIL", flush=True)


if __name__ == "__main__":
    main()
