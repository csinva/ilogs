"""ilogs-int-v2 reference: a coder checkpoint as an exact integer program (torch int64), a builder for its integer
tensors, and test vectors for engines (v11 plan, E5-ref). Every value is an integer; floats appear only as an exact
carrier of integers in matmuls (float64, every sum below 2^53) and in the builder. The result does not depend on the
device, the batch, or how a matmul is tiled.

    python -m ilogs.finetune.intv2_ref build  --src <merged QAT checkpoint> --out <dir>      # GPU (calibration)
    python -m ilogs.finetune.intv2_ref vector --model <dir>/model.safetensors --out <json> [--devices cpu cuda]
    python -m ilogs.finetune.intv2_ref eval   --model <dir>/model.safetensors --src <merged> --out <json>   # GPU

The model is a Qwen3-0.6B-Base derivative trained with qwen3.set_qat("k=c8,v=s8,x=int8,w=int8") (16 query / 8 KV heads of
128 dims, width 1024 / 3072; layer-pruned and windowed checkpoints included). Kernel conventions follow ilogs/engine_int.py
(int8 GEMM + requant epilogue) and ilogs/engine_int_attn.py (two-pass integer attention with the cubic P).

Primitives
  bitlen(v)        bits of v >= 0.
  isqrt(n)         floor(sqrt(n)).
  requant(p, s)    ((p + half) >> r) << left, r = max(s, 0), left = max(-s, 0), half = 2^(r-1) (0 when r = 0): engine_int._requant.
  req8(u)          int8 of a row: M = max(1, max |u|), X = sign(u) * ((254 |u| + M) // (2 M)) (round half away), in [-127, 127].
  rowscale(v)      rs0 = max(0, bitlen(v) - 16), rs = v >> rs0 (a 16-bit mantissa and its exponent).
  GEMM             acc = X8 . W8^T (int8 x int8, int32 accumulation: |acc| <= 127^2 * 3072 < 2^26), then
                   y[row, col] = requant(acc * rs[row] * m[col], sh[col] - rs0[row]), m < 2^15 (the product stays below 2^57).

Per layer (x: the residual, int64 holding a saturated int32, Q.16)
  1. norm8(x, G1), the RMSNorm, its gain and the int8 GEMM input in one step:
       s0 = max(0, bitlen(max |x|) - 18), x' = x >> s0, n = isqrt(sum x'^2) + 1, u = x' * G1 (G1 = round(2^14 g / max |g|)),
       (X8, M) = req8(u), (rs, rs0) = rowscale((M << 16) // n).
  2. q, k, v = GEMM(X8, qkv). q and k columns are Q.16 (int32); the v columns come out at each channel's V step and are
     clamped to [-127, 127]: that is V8 (int8, one power-of-two step per KV head and dim, calibrated).
  3. q / k norm, per head of 128: l2n(t, TQ) (below), times a Q1.14 gain with rounding ((X * G + 2^13) >> 14), RoPE with
     Q1.14 tables ((a c - b s + 2^13) >> 14, (b c + a s + 2^13) >> 14 for the pair (d, d + 64); the tables are
     round(2^14 cos / sin) of float64 angles, stored in the file), then one multiplier:
       K8  = clamp(requant(R * mk, shk), -127, 127)        the cached key: K / c on one power-of-two step per layer,
             Gk = round(2^14 g_k / c), c[d] = max(|g_k[d]|, |g_k[d + 64]|) (the RoPE pair shares c, so c commutes with RoPE)
       Q15 = clamp(requant(R * mq, shq), -16383, 16383)    q * c, Gq = round(2^14 g_q c / max |g_q c|); two int8 halves
             QH = Q15 >> 7 (in [-128, 127]), QL = Q15 & 127, as engine_int_attn wants them.
     The q step is not a power of two: it is chosen so that one score unit is 2^-SH / 64 of a factor of two in the softmax,
     i.e. log2(e) / sqrt(128) is folded into mq and SH is a plain shift.
  4. attention, for the query at position p of a row (the row's start token is position 0) over the keys it sees
     (k <= p; in a windowed layer also k >= p - W + 1 or k < sinks):
       s = (QH . K8) * 128 + QL . K8,  m = max s,  dd = (m - s) >> SH = 64 e + f,
       y = 32768 - ((f (C1 - ((f (C2 - ((f C3) >> 6))) >> 6))) >> 6),  P = min(y >> 3, 4095) >> min(e, 31),  C = 22671, 7610, 1327,
       l = sum P,  acc = (sum (P >> 6) V8 * 64 + sum (P & 63) V8) << OSH,  o = sign(acc) * ((|acc| + l // 2) // l)   (int32, OSH = 16).
  5. a8: o is in units of 2^-OSH V steps, which differ per channel by powers of two: u = o << ev[channel] (ev >= 0, stored),
     (A8, M) = req8(u) over the row's 2,048 values, (rs, rs0) = rowscale(M), x = sat(x + GEMM(A8, o_proj)).
  6. MLP: norm8(x, G2); gate, up = GEMM(X8, gate_up) in Q.12; h = silu_mul(gate, up) (Q.12; the sigmoid from a Q0.16 table at
     step 2^-6 with linear interpolation, as ilogs-int-v1); (D8, M) = req8(h), (rs, rs0) = rowscale(M);
     x = sat(x + GEMM(D8, down)).  sat clamps to [-(2^31 - 1), 2^31 - 1].
Head (as ilogs-int-v1, because the tied embedding was not trained on an int8 grid): X = l2n(x, 4079) (int16 values, L2 <= 2^12),
  logits = (X . Wh^T * m + half) >> sh in Q.10 (int32), Wh int16 rows with L2 <= 2^12 (final norm gain folded), |acc| <= 2^24.
  CDF: d = min(max l - l, 17407), c = tab.exp_cdf[d] (floor(2^24 e^(-d / 1024))), prefix sums, total 2^30 with every token
  >= 2 counts (xplat/intcdf.py): bounds(logits, token) = (cdf[token], cdf[token + 1]).
l2n(x, t): s0 = max(0, bitlen(max |x|) - 18), x' = x >> s0, s = isqrt(sum x'^2) + 1, R = (t << 30) // s, X = (x' R + 2^29) >> 30.

Conventions that engine_int.py / engine_int_attn.py did not fix and that this file picks (tell the finetune session to change one):
  - req8 rounds half away from zero and maps the row's largest magnitude to exactly 127; rowscale truncates to 16 bits.
  - The RMSNorm gain is applied before the int8 rounding (as the QAT did: it rounds the norm's output), relative to max |g|.
  - V8 is produced by the qkv epilogue itself (its v columns carry 1 / step); no separate V requant.
  - q is clamped to +-16383 so that QH fits int8 with QL in [0, 127].
  - Shifts of negative numbers are arithmetic (floor), divisions are of non-negative by positive only.
  - The head and the CDF are those of ilogs-int-v1 (12-bit normalized hidden state, int16 head rows, table CDF).
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

I64, F64 = torch.int64, torch.float64
H, HK, HD, DM, FF = 16, 8, 128, 1024, 3072
FRES, FQK, FACT, FLOGIT = 16, 16, 12, 10
TQ, T_HEAD, QMAX, OSH, MAXPOS = (1 << 15) - 64, 4079, 16383, 16, 32768
POLY = (22671, 7610, 1327)
SAT = (1 << 31) - 1
TOTAL = 1 << 30
FORMAT = "ilogs-int-v2"
WINDOW_RULE = "k<=p&(k>=p-W+1|k<sinks)"
_THR = {}


# ------------------------------------------------------------------ primitives
def bitlen(m):
    key = str(m.device)
    if key not in _THR:
        _THR[key] = torch.tensor([1 << k for k in range(63)], dtype=I64, device=m.device)
    return (m.unsqueeze(-1) >= _THR[key]).sum(-1)


def isqrt(n):
    s = torch.sqrt(n.to(F64)).to(I64)
    for _ in range(2):
        s = s - (s * s > n).to(I64)
        s = s + ((s + 1) * (s + 1) <= n).to(I64)
    return s


def requant(p, s):
    r, left = s.clamp(min=0), (-s).clamp(min=0)
    half = (torch.ones_like(r) << r) >> 1
    return ((p + half) >> r) << left


def req8(u):
    M = u.abs().amax(-1, keepdim=True).clamp(min=1)
    return torch.sign(u) * ((u.abs() * 254 + M) // (2 * M)), M


def rowscale(v):
    rs0 = (bitlen(v) - 16).clamp(min=0)
    return v >> rs0, rs0


def l2n(x, t):
    s0 = (bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
    xs = x >> s0
    s = isqrt((xs * xs).sum(-1, keepdim=True)) + 1
    return (xs * ((t << 30) // s) + (1 << 29)) >> 30


def mm(a, b):
    """Exact integer matmul through float64 (callers keep every sum below 2^53)."""
    return torch.matmul(a.to(F64), b.to(F64)).to(I64)


def sha(t, dt="<i8"):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().astype(dt).tobytes()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


# ------------------------------------------------------------------ the reference forward
class Lin:
    def __init__(self, f, name, dev):
        self.w = f.get_tensor(name + ".w").to(dev).to(F64).t().contiguous()  # [in, out], integer-valued
        self.m, self.sh = f.get_tensor(name + ".m").to(dev), f.get_tensor(name + ".sh").to(dev)

    def __call__(self, X8, rs, rs0):
        return requant(torch.matmul(X8.to(F64), self.w).to(I64) * rs * self.m, self.sh - rs0)


class IntV2:
    def __init__(self, path, device="cpu"):
        from safetensors import safe_open
        self.dev = dev = torch.device(device)
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT and self.meta.get("window_rule", WINDOW_RULE) == WINDOW_RULE, self.meta["format"]
            g = lambda n: f.get_tensor(n).to(dev)  # noqa: E731
            self.emb, self.cos, self.sin = g("emb"), g("rope.cos").to(I64), g("rope.sin").to(I64)
            self.sig, self.exp_cdf = g("tab.sig").to(I64), g("tab.exp_cdf").to(I64)
            self.head_w, self.head_m, self.head_sh = g("head.w"), g("head.m"), g("head.sh")
            self.layers = []
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in f.get_tensor(p + "qk")]
                self.layers.append(dict(qkv=Lin(f, p + "qkv", dev), o=Lin(f, p + "o", dev), gu=Lin(f, p + "gu", dev), down=Lin(f, p + "down", dev),
                                        G1=g(p + "G1").to(I64), G2=g(p + "G2").to(I64), Gq=g(p + "Gq").to(I64), Gk=g(p + "Gk").to(I64),
                                        ev=g(p + "ev").to(I64).repeat_interleave(H // HK, 0).reshape(-1),
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4]))
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(self.meta["layers"])]

    @staticmethod
    def norm8(x, G):
        s0 = (bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
        xs = x >> s0
        n = isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        X, M = req8(xs * G)
        return (X, *rowscale((M << 16) // n))

    def qk(self, raw, G, m, sh, lim):
        """raw [B, T, heads, 128] -> the int grid of q (lim 16383) or K (lim 127) at positions 0..T-1."""
        X = (l2n(raw, TQ) * G + (1 << 13)) >> 14
        T = raw.shape[1]
        c, s = self.cos[:T, None, :], self.sin[:T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        return requant(R * m, torch.tensor(sh, device=R.device)).clamp(-lim, lim)

    def attention(self, Q, K, V, SH, win, chunk=256):
        """Q [T, 16, 128] (15-bit), K, V [T, 8, 128] (int8 values) of one row -> o int64 [T, 16 * 128]."""
        T, G = Q.shape[0], H // HK
        Kt, Vt = K.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)   # [8, 128, T], [8, T, 128]
        kk = torch.arange(T, device=Q.device)[None, :]
        out = torch.empty(T, H, HD, dtype=I64, device=Q.device)
        C1, C2, C3 = POLY
        for t0 in range(0, T, chunk):
            q = Q[t0:t0 + chunk]
            Tc = q.shape[0]
            qg = q.view(Tc, HK, G, HD).permute(1, 2, 0, 3).reshape(HK, G * Tc, HD)
            n = t0 + Tc                                                    # keys 0 .. n - 1 can be visible
            s = torch.matmul((qg >> 7).to(F64), Kt[:, :, :n]).to(I64) * 128 + torch.matmul((qg & 127).to(F64), Kt[:, :, :n]).to(I64)
            pp = (t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = kk[:, :n] <= pp
            if win is not None:
                vis = vis & ((kk[:, :n] >= pp - (win[0] - 1)) | (kk[:, :n] < win[1]))
            vis = vis.repeat(G, 1)[None]                                   # rows (g, t) -> g * Tc + t
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = (m - torch.where(vis, s, m)) >> SH
            e, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> e.clamp(max=31)) * vis
            del s, dd, e, f, y
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt[:, :n]).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt[:, :n]).to(I64)) << OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)              # [8, G Tc, 128]
            out[t0:t0 + Tc] = o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H, HD)
        return out.view(T, H * HD)

    def silu_mul(self, g, u):
        a = g.abs()
        idx = (a >> 6).clamp(max=1024)
        fr = torch.where(idx >= 1024, torch.zeros_like(a), a & 63)
        s0 = self.sig[idx]
        sg = s0 + (((self.sig[idx + 1] - s0) * fr + 32) >> 6)
        sg = torch.where(g < 0, 65536 - sg, sg)
        return (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12

    @torch.no_grad()
    def forward(self, tokens, per_layer=None):
        """tokens int64 [B, T], each row a segment from position 0 -> the residual after the last layer, int64 [B, T, 1024].
        per_layer: a list that receives the sha256 of the residual after each layer."""
        B, T = tokens.shape
        x = self.emb[tokens.to(self.dev)].to(I64)
        for p, win in zip(self.layers, self.win):
            qkv = p["qkv"](*self.norm8(x, p["G1"]))
            q = self.qk(qkv[..., :H * HD].view(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX)
            k = self.qk(qkv[..., H * HD:(H + HK) * HD].view(B, T, HK, HD), p["Gk"], p["mk"], p["shk"], 127)
            v = qkv[..., (H + HK) * HD:].clamp(-127, 127).view(B, T, HK, HD)
            o = torch.stack([self.attention(q[b], k[b], v[b], p["SH"], win) for b in range(B)])
            A8, M = req8(o << p["ev"])
            x = (x + p["o"](A8, *rowscale(M))).clamp(-SAT, SAT)
            g, u = p["gu"](*self.norm8(x, p["G2"])).chunk(2, -1)
            D8, M = req8(self.silu_mul(g, u))
            x = (x + p["down"](D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x))
        return x

    @torch.no_grad()
    def logits(self, x, rows=256):
        """x int64 [R, 1024] (forward output rows) -> int64 [R, V] logits in Q.10 (they fit int32)."""
        X = l2n(x, T_HEAD)
        half = (torch.ones_like(self.head_sh) << (self.head_sh - 1))
        return torch.cat([(mm(X[i:i + rows], self.head_w.t()) * self.head_m + half) >> self.head_sh for i in range(0, X.shape[0], rows)])

    def bounds(self, logits, tokens):
        """(lo, hi) int64 [rows] of the token's interval in the row's CDF (total 2^30)."""
        d = (logits.amax(-1, keepdim=True) - logits).clamp(max=self.exp_cdf.shape[0] - 1)
        P = torch.cumsum(self.exp_cdf[d], -1)
        V = P.shape[1]
        C = P[:, -1:]
        k = (bitlen(C) - 32).clamp(min=0)
        Cs, Bq, t = C >> k, TOTAL - 2 * V, tokens.to(I64)[:, None]
        q = lambda Pj, j: torch.where(j <= 0, torch.zeros_like(j), ((Pj >> k) * Bq) // Cs + 2 * j)  # noqa: E731
        return q(P.gather(1, (t - 1).clamp(min=0)), t)[:, 0], q(P.gather(1, t), t + 1)[:, 0]


# ------------------------------------------------------------------ builder
def mult(val, bits=14):
    """val float64 > 0 -> (m, sh) int64 with val ~= m 2^-sh, 2^bits <= m <= 2^(bits + 1)."""
    val = torch.as_tensor(val, dtype=F64)
    sh = bits - torch.floor(torch.log2(val))
    m = torch.round(val * torch.pow(torch.tensor(2.0, dtype=F64), sh))
    assert bool((val > 0).all()) and bool((m <= (1 << (bits + 1))).all()) and bool((sh.abs() < 62).all())
    return m.to(I64), sh.to(I64)


def pow2_exp(mx, n=127):
    """e with 2^e the smallest power-of-two step s such that mx <= n s."""
    return torch.ceil(torch.log2(torch.as_tensor(mx, dtype=F64).clamp(min=1e-20) / n)).to(I64)


def build(a):
    from safetensors.torch import load_file, save_file
    from ilogs.finetune import intfmt, qwen3 as Q
    src = Path(a.src)
    cfg = json.loads((src / "config.json").read_text())
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]) == (DM, H, HK, HD, FF)
    assert not cfg.get("ilogs_kv_heads") and cfg.get("ilogs_qat", {}).get("w") == "int8", "needs a w=int8 QAT checkpoint with 8 KV heads in every layer"
    L, window = cfg["num_hidden_layers"], cfg.get("ilogs_window")
    # static scales: max |k / c|, max |q c| per layer and max |v| per channel on validation text (intfmt.calibrate)
    dev = torch.device("cuda")
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(src, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    intfmt.calibrate(fm, dev, cfg["eos_token_id"])
    stats = [dict(kc=float(s["kc"]), qc=float(s["qc"]), v=s["v"].double().cpu()) for s in intfmt.STATE["stats"]]
    del fm
    sd = {k: v.to(F64) for k, v in load_file(str(src / "model.safetensors")).items()}
    w8 = load_file(str(src / "model_int8.safetensors"))
    out, report = {}, {}

    def lin(name, keys, colscale):
        """int8 rows and scales of the QAT grid (merge_and_save's model_int8); colscale: the real factor of each output besides the row's weight scale."""
        q = torch.cat([w8[k + ".int8"] for k in keys])
        sc = torch.cat([w8[k + ".scale"].double().reshape(-1) for k in keys])
        for k in keys:  # the merged bf16 weights are these integers times their scale
            assert torch.allclose(w8[k + ".int8"].double() * w8[k + ".scale"].double(), sd[k], rtol=1e-2, atol=1e-6), k
        out[name + ".w"] = q
        out[name + ".m"], out[name + ".sh"] = mult(sc * colscale)

    for i in range(L):
        p, o = f"model.layers.{i}.", f"l{i}."
        st = stats[i]
        g1, g2 = sd[p + "input_layernorm.weight"], sd[p + "post_attention_layernorm.weight"]
        gq, gk = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
        c = torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)
        ev = pow2_exp(st["v"])                                   # [8, 128] log2 of each channel's V step
        ek = int(pow2_exp(st["kc"]))                             # log2 of the K / c step
        emin = int(ev.min())
        # one score unit = 2^-SH / 64 of a factor of two: s_q s_k 64 / (ln 2 sqrt(128)) = 2^-SH, with max |q c| / s_q <= QMAX
        SH = max(0, math.floor(math.log2(QMAX * math.log(2) * math.sqrt(HD) / (st["qc"] * 64 * 2.0 ** ek))))
        sq = 2.0 ** -SH * math.log(2) * math.sqrt(HD) / (64 * 2.0 ** ek)
        gqc = gq * c
        out[o + "G1"] = torch.round(g1 / g1.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "G2"] = torch.round(g2 / g2.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "Gq"] = torch.round(gqc / gqc.abs().max() * (1 << 14)).to(torch.int32)
        out[o + "Gk"] = torch.round(gk / c * (1 << 14)).to(torch.int32)
        mq, shq = mult(float(gqc.abs().max()) * math.sqrt(HD) / (TQ * sq))
        mk, shk = mult(math.sqrt(HD) / (TQ * 2.0 ** ek))
        out[o + "qk"] = torch.tensor([int(mq), int(shq), int(mk), int(shk), SH], dtype=I64)
        out[o + "ev"] = (ev - emin).to(torch.int8)
        n1 = float(g1.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)     # real factor of X8 * rs * 2^rs0 after norm8
        n2 = float(g2.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        vcol = torch.pow(torch.tensor(2.0, dtype=F64), -ev.double()).reshape(-1)
        lin(o + "qkv", [p + f"self_attn.{n}_proj.weight" for n in "qkv"],
            n1 * torch.cat([torch.full(((H + HK) * HD,), 2.0 ** FQK, dtype=F64), vcol]))
        lin(o + "o", [p + "self_attn.o_proj.weight"], 2.0 ** (emin - OSH + FRES) / 127)
        lin(o + "gu", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], n2 * 2.0 ** FACT)
        lin(o + "down", [p + "mlp.down_proj.weight"], 2.0 ** (FRES - FACT) / 127)
        report[f"l{i}"] = dict(SH=SH, k_step_log2=ek, v_step_log2=[int(ev.min()), int(ev.max())], max_kc=st["kc"], max_qc=st["qc"], q_step=sq)
    emb = sd["model.embed_tokens.weight"]
    out["emb"] = torch.round(emb * (1 << FRES)).to(torch.int32)
    Wg = emb * sd["model.norm.weight"][None]
    nrm = Wg.norm(dim=1)
    sc = (4096 - 0.5 * math.sqrt(DM)) / nrm.clamp_min(1e-300)
    Wq = torch.round(Wg * sc[:, None])
    assert int((Wq * Wq).sum(1).max()) <= 1 << 24
    out["head.w"] = Wq.to(torch.int16)
    out["head.m"], out["head.sh"] = mult(math.sqrt(DM) / T_HEAD / sc * (1 << FLOGIT), 29)
    inv = 1.0 / (cfg["rope_theta"] ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.arange(MAXPOS, dtype=np.float64)[:, None] * inv[None]
    out["rope.cos"] = torch.from_numpy(np.round(np.cos(ang) * (1 << 14)).astype(np.int16))
    out["rope.sin"] = torch.from_numpy(np.round(np.sin(ang) * (1 << 14)).astype(np.int16))
    sig = np.round(65536.0 / (1.0 + np.exp(-np.arange(1026, dtype=np.float64) / 64.0)))
    sig[1024:] = 65536
    out["tab.sig"] = torch.from_numpy(sig.astype(np.int32))
    out["tab.exp_cdf"] = torch.from_numpy(np.floor(16777216.0 * np.exp(-np.arange(17408, dtype=np.float64) / 1024.0)).astype(np.int32))
    sha_src = (src / "model.safetensors.sha256").read_text().split()[0]
    meta = dict(format=FORMAT, source=str(src), source_sha256=sha_src, layers=L, kept_layers=cfg.get("ilogs_kept_layers"), window=window,
                **(dict(window_rule=WINDOW_RULE) if window else {}), FRES=FRES, FQK=FQK, FACT=FACT, FLOGIT=FLOGIT, TQ=TQ, T_HEAD=T_HEAD,
                QMAX=QMAX, OSH=OSH, POLY=POLY, MAXPOS=MAXPOS, qat=cfg.get("ilogs_qat"), calib="ilogs.finetune.intfmt.calibrate",
                calib_tokens_per_domain=intfmt.CALIB, stats=[dict(kc=s["kc"], qc=s["qc"], v=s["v"].tolist()) for s in stats])
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path, metadata={"ilogs": json.dumps(meta)})
    h = file_sha256(path)
    open(path + ".sha256", "w").write(h + "  model.safetensors\n")
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    for f in os.listdir(a.out):
        os.chmod(os.path.join(a.out, f), 0o644)
    print(json.dumps(dict(out=path, sha256=h, gb=round(os.path.getsize(path) / 1e9, 3), SH=[report[f"l{i}"]["SH"] for i in range(L)])), flush=True)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids):
    tok = torch.tensor(ids, device=m.dev)
    per = []
    x = m.forward(tok, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    return dict(device=str(m.dev), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])),
                logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])])


def vector(a):
    from transformers import AutoTokenizer
    meta = IntV2(a.model, "cpu").meta
    tok = AutoTokenizer.from_pretrained(meta["source"])
    eos = tok.eos_token_id
    text = open(Path(__file__).resolve().parents[2] / "data" / "sample_texts" / "HDFS_2k.log", encoding="utf-8", errors="replace").read()[:60000]
    t = tok(text, add_special_tokens=False)["input_ids"]
    short = [[eos] + t[i * 95:(i + 1) * 95] for i in range(3)]
    n = (meta["window"]["window"] if meta.get("window") else 1024) + 512
    long = [[eos] + t[:n - 1]]
    vec = dict(model=a.model, model_sha256=file_sha256(a.model), format=meta["format"], layers=meta["layers"], kept_layers=meta.get("kept_layers"),
               window=meta.get("window"), window_rule=meta.get("window_rule"), SH=[int(p["SH"]) for p in IntV2(a.model, "cpu").layers], OSH=OSH, POLY=POLY,
               note="rows are segments from position 0 ([EOS] first). residual_after_layers[i] = sha256 of the int64 (little endian) residual "
                    "[rows, T, 1024] after layer i; logits = sha256 of the int32 logits [rows * T, 151936] (Q.10); bounds = sha256 of int64 [2, rows * T] "
                    "(lo, hi) of the next token of the row (the last position wraps to the row's first token). ilogs/finetune/intv2_ref.py",
               short=dict(tokens=short), long=dict(tokens=long, note=f"1 row of {n} tokens: crosses the window"))
    for d in a.devices:
        m = IntV2(a.model, d)
        for name, ids in (("short", short), ("long", long)):
            t0 = time.time()
            vec[name][d] = one_vector(m, ids)
            print(name, d, round(time.time() - t0), "s", vec[name][d]["logits"][:16], flush=True)
        del m
    keys = ("residual_after_layers", "logits", "bounds")
    if len(a.devices) > 1:
        vec["devices_agree"] = all(vec[n][a.devices[0]][k] == vec[n][d][k] for n in ("short", "long") for d in a.devices[1:] for k in keys)
        print("devices agree:", vec["devices_agree"], flush=True)
    json.dump(vec, open(a.out, "w"), indent=1)


# ------------------------------------------------------------------ bits against the float model and intfmt's simulation
def evaluate(a):
    from ilogs.finetune import heldout_eval as HE, intfmt, qwen3 as Q
    from ilogs.finetune import prepare as P
    dev = torch.device("cuda")
    m = IntV2(a.model, dev)
    tok = P.tokenizer(a.src)
    eos = tok.eos_token_id
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(a.src, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    z = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    intfmt.STATE["scales"] = [dict(kc8=intfmt.pow2(z(s["kc"]), 127), qc16=intfmt.pow2(z(s["qc"]), 32767), v8=intfmt.pow2(z(s["v"]).float(), 127))
                              for s in m.meta["stats"]]
    FULL = {"kc8", "qc16", "v8", "ppoly", "x8", "a8", "d8"}
    rm = None
    if a.ref_float:  # another float checkpoint to compare with (e.g. the model the QAT run started from)
        rm = Q.load(a.ref_float, 0, 0, dev, attn="fa4")
        for i, layer in enumerate(rm.layers):
            layer._li = i
    sets = json.loads(HE.SETS.read_text())["sets"]
    res = dict(int_model=a.model, int_sha256=file_sha256(a.model), float_model=a.src, docs_per_set=a.docs, segs_per_doc=a.segs,
               sim="intfmt " + "+".join(sorted(FULL)) + " with the int model's calibration", **(dict(ref_float=a.ref_float) if a.ref_float else {}), sets={})
    with torch.no_grad():
        for name, v in sets.items():
            segs = []
            for _, tx in HE.read_docs(v["docs"][:a.docs]):
                segs += HE.units_of(tok, [tx])[0][:a.segs]
            bi = bf = bs = br = n = 0.0
            t0 = time.time()
            for s in segs:
                s = np.asarray(s, np.int64)
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                T = len(s)
                x = m.forward(ids[None, :T])[0]
                for c in range(0, T, 512):
                    lo, hi = m.bounds(m.logits(x[c:c + 512]), ids[c + 1:c + 513])
                    bi += float(-(torch.log2((hi - lo).double()) - 30).sum())
                pos = torch.arange(T, device=dev)[None]
                mask = fm.make_mask(torch.zeros(1, T, dtype=torch.int32, device=dev), T, pos)
                for mod, fmt in ((fm, set()), (fm, FULL)) + (((rm, set()),) if rm is not None else ()):
                    intfmt.STATE["fmt"] = fmt
                    h = mod.hidden(ids[None, :T], pos, mask)[0]
                    b = 0.0
                    for c in range(0, T, 1024):
                        lp = torch.log_softmax(h[c:c + 1024].float() @ mod.embed.float().T, -1)
                        b += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                    if mod is rm:
                        br += b
                    elif fmt:
                        bs += b
                    else:
                        bf += b
                n += T
            res["sets"][name] = dict(tokens=int(n), segments=len(segs), int_bits_per_token=round(bi / n, 5), sim_bits_per_token=round(bs / n, 5),
                                     float_bits_per_token=round(bf / n, 5), int_vs_sim_pct=round(100 * (bi / bs - 1), 4),
                                     int_vs_float_pct=round(100 * (bi / bf - 1), 4), sim_vs_float_pct=round(100 * (bs / bf - 1), 4),
                                     **(dict(ref_float_bits_per_token=round(br / n, 5), int_vs_ref_float_pct=round(100 * (bi / br - 1), 4)) if rm is not None else {}),
                                     seconds=round(time.time() - t0))
            print(name, res["sets"][name], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--src", required=True); b.add_argument("--out", required=True)
    v = sub.add_parser("vector"); v.add_argument("--model", required=True); v.add_argument("--out", required=True)
    v.add_argument("--devices", nargs="+", default=["cpu"])
    e = sub.add_parser("eval"); e.add_argument("--model", required=True); e.add_argument("--src", required=True); e.add_argument("--out", required=True)
    e.add_argument("--ref-float", default=None, help="a second float checkpoint to compare the integer bits with")
    e.add_argument("--docs", type=int, default=3); e.add_argument("--segs", type=int, default=2)
    a = ap.parse_args()
    dict(build=build, vector=vector, evaluate=evaluate, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
