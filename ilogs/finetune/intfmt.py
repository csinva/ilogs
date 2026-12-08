"""E1 of the v11 plan: what do the integer formats of ilogs-int-v2 cost on a float checkpoint, without training?

Runs heldout_eval (main view) with every layer's attention replaced by a dense fp32 reference in which single pieces are
put on the integer grids the cross-device format would use. Scales are static powers of two, calibrated on VALIDATION
splits (prune_scan.domain_units: code, structured, syslog, multilingual and three agent sources; CALIB tokens each):
  k8 / k16   K (after q/k-norm and RoPE) as int8 / int16, one scale per layer
  v8 / v16   V as int8 / int16, one scale per layer and channel (KV head x dim)
  q8         q (after norm and RoPE) as int8, one scale per layer
  kc8, qc8 / qc16   K / c as int8 and q * c as int8 / int16, one scale per layer each, with c[d] = max(|g_k[d]|, |g_k[d + 64]|)
             the k-norm gain of the RoPE pair (the score q . k is unchanged; c commutes with the rotation; the dims with
             large gains no longer set the grid of all the others)
  qr8        q * c as int8 with one power-of-two step per query row (token x head; q is never cached, so its step only
             shifts that row's scores: SH becomes SH - e_row)
  p12 / p7   attention weights rounded to 12 / 7 bits (P = round(2^b p) / 2^b, not renormalized; 7 bits = one int8 IMMA)
  ppoly      ilogs-main's integer P (engine_int_attn): dd = floor(64 log2(e) (max - score)) = 64 e + f,
             y = 32768 - ((f (22671 - ((f (7610 - ((f 1327) >> 6))) >> 6))) >> 6), P = min(y >> 3, 4095) >> min(e, 31)
             (12 bits, a cubic for 2^(-f/64)); the output is sum(P v) / sum(P)
  x8         the two RMSNorm outputs (inputs of the q/k/v and gate/up GEMMs) as int8, one scale per row (absmax / 127)
  a8, d8     the inputs of the o and down GEMMs (attention output, SiLU(gate) * up) as int8, one scale per row
  ref        the same dense fp32 path with nothing quantized (the reference of every diff)
Variants are '+' lists, e.g. k8+v8+q8+p12. One process scores several: ILOGS_INTFMT is a comma list consumed one per
--models entry, in order. ILOGS_INTFMT_EVERY=5 scores every 5th packed row (the same rows for every variant; bits per
byte are then only comparable between variants of the same run, not with other results).

    ILOGS_INTFMT=ref,k8+v8 python -m ilogs.finetune.intfmt --models v9i_ref=<merged> v9i_k8v8=<merged> --main-only
"""
import math
import os

import numpy as np
import torch

from ilogs.finetune import qwen3 as Q

VARIANTS = [v for v in os.environ.get("ILOGS_INTFMT", "ref").split(",") if v]
EVERY = int(os.environ.get("ILOGS_INTFMT_EVERY", 1))
CALIB = int(os.environ.get("ILOGS_INTFMT_CALIB", 40000))
QCHUNK = 8192
STATE = dict(fmt=set(), calib=False, stats=None, scales=None, n=0)


def pow2(mx, n):
    """Smallest power-of-two step s with mx <= n s (elementwise)."""
    return torch.pow(2.0, torch.ceil(torch.log2(mx.clamp(min=1e-20) / n)))


def grid(x, s, n):
    return torch.round(x / s).clamp(-n, n) * s


def layer_forward(self, x, cos, sin, mask, rope32=None):
    B, T, _ = x.shape
    fmt = STATE["fmt"] if not STATE["calib"] else set()
    r8 = lambda t, tag: Q.quant(t, "int8") if tag in fmt else t  # noqa: E731
    q, k, v = self.qkv(r8(self.input_layernorm(x), "x8")).split([self.nh * self.hd, self.nkv * self.hd, self.nkv * self.hd], -1)
    q = Q.rope(self.q_norm(q.view(B, T, self.nh, self.hd)), cos, sin).float().reshape(B * T, self.nh, self.hd)
    k = Q.rope(self.k_norm(k.view(B, T, self.nkv, self.hd)), cos, sin).float().reshape(B * T, self.nkv, self.hd)
    v = v.float().reshape(B * T, self.nkv, self.hd)
    li = self._li
    if fmt & {"kc8", "qc8", "qc16", "qr8"} or STATE["calib"]:
        gk = self.k_norm.weight.detach().float().abs()
        c = torch.maximum(gk[:self.hd // 2], gk[self.hd // 2:]).clamp(min=1e-6).repeat(2)
    if STATE["calib"]:
        st = STATE["stats"][li]
        st["k"] = torch.maximum(st["k"], k.abs().max()); st["q"] = torch.maximum(st["q"], q.abs().max())
        st["v"] = torch.maximum(st["v"], v.abs().amax(0))
        st["kc"] = torch.maximum(st["kc"], (k / c).abs().max()); st["qc"] = torch.maximum(st["qc"], (q * c).abs().max())
    else:
        sc = STATE["scales"][li]
        for name, n in (("8", 127), ("16", 32767)):
            if "k" + name in fmt:
                k = grid(k, sc["k" + name], n)
            if "v" + name in fmt:
                v = grid(v, sc["v" + name], n)
        if "q8" in fmt:
            q = grid(q, sc["q8"], 127)
        if "kc8" in fmt:
            k = grid(k / c, sc["kc8"], 127) * c
        for tag, n in (("qc8", 127), ("qc16", 32767)):
            if tag in fmt:
                q = grid(q * c, sc[tag], n) / c
        if "qr8" in fmt:
            qc = q * c
            q = grid(qc, pow2(qc.abs().amax(-1, keepdim=True), 127), 127) / c
    cu = mask[0].tolist()
    out = torch.empty(B * T, self.nh, self.hd, dtype=torch.float32, device=x.device)
    g, scale = self.nh // self.nkv, self.hd ** -0.5
    for a, b in zip(cu[:-1], cu[1:]):
        n = b - a
        if n <= 0:
            continue
        pk = torch.arange(n, device=x.device)
        for h0 in range(0, self.nkv, 2):  # 2 KV heads (4 query heads) at a time
            kk = k[a:b, h0:h0 + 2].transpose(0, 1).repeat_interleave(g, 0)  # [2g, n, D]
            vv = v[a:b, h0:h0 + 2].transpose(0, 1).repeat_interleave(g, 0)
            for q0 in range(0, n, QCHUNK):  # query blocks: at most 4 x 8,192 x 32,769 fp32 scores (a 32K row fits one GPU)
                q1 = min(q0 + QCHUNK, n)
                p = pk[q0:q1, None]
                vis = pk[None, :q1] <= p
                if self.window:
                    from ilogs.finetune.kernels import SINKS, WINDOW
                    vis = vis & ((pk[None, :q1] >= p - (WINDOW - 1)) | (pk[None, :q1] < SINKS))
                qq = q[a + q0:a + q1, h0 * g:(h0 + 2) * g].transpose(0, 1)
                sc_ = (qq @ kk[:, :q1].transpose(1, 2) * scale).masked_fill_(~vis, float("-inf"))
                if "ppoly" in fmt:
                    dd = torch.floor((sc_.amax(-1, keepdim=True) - sc_) * (64 / math.log(2))).clamp_(max=64 * 40).to(torch.int32)
                    del sc_
                    f = dd & 63
                    y = 32768 - ((f * (22671 - ((f * (7610 - ((f * 1327) >> 6))) >> 6))) >> 6)
                    Pi = torch.clamp(y >> 3, max=4095) >> torch.clamp(dd >> 6, max=31)
                    del f, y, dd
                    P = Pi.float()
                    del Pi
                    P /= P.sum(-1, keepdim=True)
                else:
                    P = torch.softmax(sc_, -1)
                    del sc_
                for tag, n_ in (("p12", 4096), ("p7", 128)):
                    if tag in fmt:
                        P = torch.round(P * n_) / n_
                out[a + q0:a + q1, h0 * g:(h0 + 2) * g] = (P @ vv[:, :q1]).transpose(0, 1)
                del P, vis
    x = x + self.o(r8(out.to(x.dtype).reshape(B, T, self.nh * self.hd), "a8"))
    gt, u = self.gate_up(r8(self.post_attention_layernorm(x), "x8")).chunk(2, dim=-1)
    return x + self.down(r8(torch.nn.functional.silu(gt) * u, "d8"))


def calibrate(model, dev, eos):
    from ilogs.finetune import prune_scan as PS
    PS.DOMAINS["agent"] = ("qwen3_zip32", ["agentlogs", "agent_waste", "codex_desktop"])
    L = len(model.layers)
    z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
    STATE["stats"] = [dict(k=z(()), q=z(()), kc=z(()), qc=z(()), v=z(model.layers[0].nkv, model.layers[0].hd)) for _ in range(L)]
    STATE["calib"], ntok = True, 0
    with torch.no_grad():
        for name in ("agent", "code", "structured", "syslog", "multilingual"):
            corpus, units = PS.domain_units(name, CALIB, "logu:512:8192")
            if corpus is None:
                continue
            for fid, off, n in units:
                n = int(min(n, 8192))
                ids = torch.from_numpy(np.concatenate([[eos], corpus.tokens(int(fid), int(off), n).astype(np.int64)]))[None].to(dev)
                pos = torch.arange(n + 1, device=dev)[None]
                doc = torch.zeros(1, n + 1, dtype=torch.int32, device=dev)
                model.hidden(ids, pos, model.make_mask(doc, n + 1, pos))
                ntok += n
    STATE["calib"] = False
    STATE["scales"] = [dict(k8=pow2(s["k"], 127), k16=pow2(s["k"], 32767), q8=pow2(s["q"], 127), kc8=pow2(s["kc"], 127), qc8=pow2(s["qc"], 127), qc16=pow2(s["qc"], 32767), v8=pow2(s["v"], 127),
                            v16=pow2(s["v"], 32767)) for s in STATE["stats"]]
    print(f"intfmt: calibrated on {ntok:,} validation tokens; K step per layer (log2):",
          [int(math.log2(float(s["k8"]))) for s in STATE["scales"]], "max |k|:", [round(float(s["k"]), 2) for s in STATE["stats"]],
          "max |q|:", [round(float(s["q"]), 2) for s in STATE["stats"]], "max |k / c|:", [round(float(s["kc"]), 2) for s in STATE["stats"]],
          "max |q c|:", [round(float(s["qc"]), 1) for s in STATE["stats"]], "max |v| (layer max):", [round(float(s["v"].max()), 1) for s in STATE["stats"]], flush=True)


def install():
    Q.Layer.forward = layer_forward
    _load = Q.load

    def load(path, r=64, alpha=64, device="cuda", attn="flex", keep=None):
        m = _load(path, r, alpha, device, attn=attn, keep=keep)
        for i, layer in enumerate(m.layers):
            layer._li = i
        if STATE["scales"] is None:
            STATE["fmt"] = set()
            calibrate(m, device, 151643)
        STATE["fmt"] = set(VARIANTS[STATE["n"] % len(VARIANTS)].split("+")) - {"ref"}
        print(f"intfmt: model {STATE['n']} scored with {sorted(STATE['fmt']) or 'ref'}", flush=True)
        STATE["n"] += 1
        return m

    Q.load = load
    if EVERY > 1:
        from ilogs.finetune import train as TR
        _rows = TR.seg_rows

        def seg_rows(segs, T):
            u, rows = _rows(segs, T)
            return u, rows[::EVERY]

        TR.seg_rows = seg_rows


if __name__ == "__main__":
    install()
    from ilogs.finetune import heldout_eval
    heldout_eval.main()
