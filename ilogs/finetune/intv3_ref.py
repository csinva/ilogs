"""ilogs-int-v3 reference (v14): ilogs-int-v2 (intv2_ref.py, read that docstring first: primitives, layer steps 1-6, the
attention, conventions) with a vocabulary read from the file, an int8 tied embedding / LM head, and static power-of-two
steps for the GEMM inputs. Exact integer program in torch int64; the result does not depend on device, batch or tiling.

    python -m ilogs.finetune.intv3_ref build  --src <merged QAT checkpoint> --out <dir> [--calib-src <dir>] [--static nad] [--tok-prefix p1]
    python -m ilogs.finetune.intv3_ref vector --model <dir>/model.safetensors --out <json> [--devices cpu cuda]
    python -m ilogs.finetune.intv3_ref eval   --model <dir>/model.safetensors --src <merged> --out <json>      # GPU

What changes against ilogs-int-v2 (everything not listed here is unchanged: q / k norm, RoPE, K8 / Q15, the attention
with the cubic 12-bit P, V8, the residual in Q.16 saturated to int32, gate / up in Q.12, the sigmoid table, the exp_cdf table):

1. Vocabulary. meta["vocab"] = V (110,760 for the pruned vocabulary p1) is the number of tokens; head.w has
   meta["vocab_rows"] = V padded to a multiple of 64 rows (110,784); the padding rows are zero with head.m = 1. Token ids
   are those of the tokenizer next to the source checkpoint (meta["source"]; for a pruned vocabulary its keep.npy gives the
   old Qwen3 id of each id). The full Qwen3 vocabulary is build --vocab 151669 (151,680 rows). Padding rows are NOT part of the distribution: the CDF's row max, its sums and its 2-count
   floor run over ids 0 .. V - 1 only (an engine may compute the padding logits, they are 0, but must not use them).
   Input-only rows (build --input-rows, meta["input_rows"], e.g. the splice marker 151669 of a model trained with
   train.py --splice B): rows >= vocab are input-only, never coded. A listed row keeps its int8 embedding (head.w / head.m
   of that row are NOT zero), so its id is a valid input token (x0 as for any id); like the padding it is outside the
   distribution: the head, the CDF and the bounds run over ids 0 .. V - 1 only, and an engine must not assume that the
   logit of a row >= V is 0. meta["vocab"] stays the number of coded ids (151,669), so vocab < vocab_rows whenever
   input_rows is not empty. Without --input-rows the file is byte for byte what the builder wrote before the option.

1b. Token pairs (meta["pairs"] = {base, n, dict_path, dict_sha256, ...}; ilogs/finetune/pairs.py, train.py --pairs): ids
   base .. base + n - 1 (base = 151,936) are packed pairs. Their rows are separate tensors: pair.in.w int8 [n, 1024] / pair.in.m
   int32 [n] (the input row: x0 as below with these) and pair.out.w / pair.out.m (the head row). The coded distribution is
   the V tokens followed by the n pairs: logits [rows, V + n], column V + r = id base + r; the CDF, its row max, sums and
   floor run over these V + n columns (bounds of id base + r = those of column V + r). Without meta["pairs"] nothing changes.
   Rule "c1" (meta["pair_rule"] = {rule "c1", s1, t1, S2, T2}; a compositional model, train.py --pair-compose): no pair.in /
   pair.out tensors; the int file holds pair.c1.F1 / G1 int8 [r, 2 * 1024] and F2 / G2 int8 [1024, r], and the rows of any
   dictionary (meta["pairs"] names one, e.g. an archive's top pairs) are computed at load by ilogs/finetune/pairs.c1_rows from the
   constituents' head rows u = head.w * head.m: input rows x (x0 units, clamped to +-(2^31 - 1) as every engine embedding
   row) and head rows w int8 / m.

2. Tied int8 embedding. head.w int8 [rows, 1024] and head.m int32 [rows] (1 <= m <= 63): the embedding row of token t is
   head.w[t] * head.m[t] * 2^E with E = meta["emb_log2step"]. There is no separate embedding tensor:
       x0[t] = requant(head.w[t] * head.m[t], -(16 + E))      (the residual, Q.16; 16 + E >= 0 in practice: a left shift)

3. Static steps. l{i}.static int8 [4] says for the sites (x1, x2, a, d) of layer i whether the int8 GEMM input uses a
   static step (1) or ilogs-int-v2's rule with the row maximum (0: req8 and rowscale, exactly as v2). For a static site
   the GEMM has rs = 1 and rs0 = 0 for every row (y = requant(acc * m[col], sh[col]); the step is folded into m / sh):
     x1, x2 (norm8, the inputs of qkv and gate / up), l{i}.n1 / l{i}.n2 int64 [2] = (mN, shN), 2^14 <= mN <= 2^15:
         s0 = max(0, bitlen(max |x|) - 18), x' = x >> s0, n = isqrt(sum x'^2) + 1         (as v2)
         R = (mN << 30) // n,  y = (x' * R + 2^15) >> 16                                    (|x' R| <= 2^45, |y| < 2^30)
         X8 = clamp((y * G + 2^(shN - 1)) >> shN, -127, 127)                                (G the Q1.14 gain as v2; shN >= 1)
     a (the input of o), l{i}.sa int64 [1]:  u = o << ev[channel] (as v2), A8 = clamp(requant(u, sa), -127, 127)
     d (the input of down), l{i}.sd int64 [1]:  h = silu_mul(gate, up) (Q.12), D8 = clamp(requant(h, sd), -127, 127)
     d with meta["d_block"] = 128 (QAT d=b128; l{i}.static d = 0, sd = 0): per row and block j of 128 channels of h,
         hh = clamp(h, +-(127 << d_ecap)) (d_ecap = 20), e[row, j] = max(bitlen(max_j |hh|) - 7, 0) <= 20,
         D8 = clamp(requant(hh, e), -127, 127); the down GEMM runs K-blocks of 128: acc_j = D8_j . down.w_j (int32,
         |acc_j| <= 128 * 127^2 < 2^21), acc64 = sum_j acc_j << e[row, j] (< 2^46 for 24 blocks), y = requant(acc64 * m, sh)
         with rs = 1, rs0 = 0 (|acc64 * m| < 2^61). The exponents are not stored; the test vector has a sha of layer 0's (int8 [rows, T, nb]).
   requant(p, s) = ((p + half) >> r) << left as in v2 (round half up, arithmetic shift; s may be negative: a left shift).
   Values beyond +-127 steps are clamped. The steps come from the checkpoint's config "ilogs_static_steps"
   {"x1", "x2", "a", "d": [log2 step per layer]} (qwen3.set_qat n / a / d = s8 trains with them; static_steps.py
   calibrates them); meta["static_log2"] repeats them. Which sites are static: the QAT spec's keys (n -> x1 and x2, a, d),
   or build --static.

4. int8 head. After the last layer:
       (X8, M) = req8(x' * Gf), (rs, rs0) = rowscale((M << 16) // n)       norm8 of v2 with the final norm's Q1.14 gain Gf
       acc = X8 . head.w[t]                                                 int8 x int8, |acc| <= 127^2 * 1024 < 2^24
       t   = acc * head.m[t]                                                |t| < 2^30: int32
       hs = rs * mh, hb = max(0, bitlen(hs) - 15), hr = hs >> hb            one 15-bit multiplier per row (hs < 2^31)
       logit = clamp(requant(t * hr, shh - rs0 - hb), -2^30, 2^30)          Q.10 nats, int32; |t * hr| < 2^45
   head.q int64 [2] = (mh, shh), 2^14 <= mh <= 2^15. The product t * hr needs 64 bits (or a 32 x 32 -> 64 multiply).
   CDF (ilogs-int-v1's, over V tokens): d = min(max_{j < V} logit[j] - logit, 17407), c = tab.exp_cdf[d], P = prefix sums of
   c over ids 0 .. V - 1, C = P[V - 1], k = max(0, bitlen(C) - 32), B = 2^30 - 2 V,
       cdf[j] = ((P[j - 1] >> k) * B) // (C >> k) + 2 j  (cdf[0] = 0, cdf[V] = 2^30);  bounds(token) = (cdf[token], cdf[token + 1]).

5. int8 q (meta["q"] = "r8"; "int16" = v2's Q15 with its QH / QL halves). Q15 of a query row (one token x query head,
   128 values) as in v2, then one power-of-two step per row:
       e = max(0, bitlen(max |Q15|) - 7),  Q8 = clamp(requant(Q15, e), -127, 127)
       s = Q8 . K8  (one int8 dot),  m = max s over the visible keys,
       dd = (m - s) >> (SH - e) when SH >= e, else (m - s) << (e - SH);   the rest (e, f, P, l, acc, o) as v2.
   (0 <= e <= 7; q is never cached, so e only shifts that row's scores.) Trained with qwen3.set_qat q=r8.

6. RoPE tables have MAXPOS = 131,072 rows (v2: 32,768): same values in the first 32,768 rows.

7. K4 keys (v17.5, 2026-12-11; optional): the stored layers k4_layer_list (meta["k4_layers"], or the engine's k4 option) keep
   their keys as K4 of ilogs/finetune/intv4_k4_draft.py items 1-4 (X = clamp(requant(R mk, shk - 8), +-(127 << 8)), m per 32
   channels, E per key; s = (sum_g m_g Q8_g . K4_g) << E, dd = (m - s) >> (SH + 8 - e)), windowed or not: a windowed K4
   layer has the same visibility rule as its K8 form. Every other step is unchanged. Files without "k4_layers" have none.

8. Per-KV-head windows (2026-12-12, il02-kvw; optional): meta["head_windows"] = [[layer, kv_head, window, sinks], ...] (config
   "ilogs_head_windows", qwen3.set_head_windows). KV head h of that windowed layer, and its query heads h * G .. h * G + G - 1,
   see keys k <= p with k >= p - (window - 1) or k < sinks; sinks equal the layer's sinks. Heads not listed keep the layer's
   window. Used only for the long layers' short heads; local windows stay per layer (meta "windows"). Files without
   "head_windows" have none.

v15 DRAFT, not part of ilogs-int-v3 and not implemented below: 7-bit P with a shift per block of keys ("p7b"; simulated
by intfmt.py's p7b tag: on v12 untrained +0.00% at 128K and within 0.1% at 8K / 32K against the 12-bit P). It makes
P . V one int8 dot per block instead of the (P >> 6, P & 63) pair:
   blocks   the keys of the row in blocks of 64 consecutive key positions, block b = positions 64 b .. 64 b + 63 (aligned to
            the row's position 0, so a block is a fixed set of cache slots; a windowed layer's sinks and window use the same
            grid; keys the query does not see have P = 0 and take no part in the block's minimum)
   P        the 12-bit value of v2 for every visible key: dd = (m - s) >> SH = 64 e + f, P = min(y(f) >> 3, 4095) >> min(e, 31)
   shift    per (query row, block): emin = min over the block's visible keys of min(e, 31), sh = max(0, 5 - emin).
            (y >> 3 is in [2048, 4095], so the block's largest P has exactly 12 - emin bits: sh = max(0, bitlen(max P) - 7).)
   P7       = min((P + (2^sh >> 1)) >> sh, 127)     round half up, saturate (only P >= 4064 at sh = 5 saturates)
   sums     l = sum over blocks of (sum P7) << sh;  acc = sum over blocks of (P7 . V8) << sh  (per output dim), then << OSH,
            o = sign(acc) * ((|acc| + l // 2) // l) as v2.
   headroom one block's dot: |P7 . V8| <= 127 * 127 * 64 < 2^20; (sum P7) <= 127 * 64 < 2^13.
            l <= 4064 * 131072 < 2^29 at 128K keys: int32.
            acc <= 4064 * 127 * 131072 = 6.8e10 at 128K (2.1e9 at 4K keys): NOT int32.
            CHOICE: the shifted block dots (each < 2^25 after the shift, int32) are added into an int64 accumulator per
            output dim. Six int32 accumulators, one per sh in 0..5, would hold only up to 133,144 keys
            (127 * 127 * 133144 < 2^31): a 131,072-token segment plus its [EOS] is 131,073 keys, 1.5% under the limit,
            too close for a format constant. v2's (ah, al) pair is bounded by 63 * 127 * keys (1.05e9 at 128K).
   An ordered dither instead of blocks ("p7d": P7 = min((P + t) >> 5, 127), t = (13 key + 7 query) mod 32, one shift for the
   whole row, one int32 accumulator pair as now) costs +0.01 to +0.11% at 8K / 32K and +0.04% at 128K; plain rounding
   relative to the row max ("p7r") +0.1 to +0.4%.

Tensors of an ilogs-int-v3 model.safetensors (metadata key "ilogs": JSON with format, vocab, vocab_rows, emb_log2step,
layers, kept_layers, window, static_log2, constants, calibration statistics):
   head.w int8 [rows, 1024]; head.m int32 [rows]; head.q int64 [2]; Gf int32 [1024]
   rope.cos, rope.sin int16 [131072, 64]; tab.sig int32 [1026]; tab.exp_cdf int32 [17408]
   per layer i, prefix l{i}.:
     qkv.w int8 [4096, 1024], o.w int8 [1024, 2048], gu.w int8 [6144, 1024], down.w int8 [1024, 3072]
     <group>.m int64 [out], <group>.sh int64 [out] for the four groups (m < 2^15)
     G1, G2 int32 [1024]; Gq, Gk int32 [128]; qk int64 [5] = (mq, shq, mk, shk, SH); ev int8 [8, 128]
     static int8 [4]; n1, n2 int64 [2]; sa, sd int64 [1]   (zeros where the site is not static)
The source side, model_int8.safetensors written by qwen3.merge_and_save under a QAT spec with w=int8 (the builder reads it):
   model.layers.{i}.self_attn.{q,k,v,o}_proj.weight.int8 int8 [out, in] and .scale float32 [out, 1]
   model.layers.{i}.mlp.{gate,up,down}_proj.weight.int8 int8 [out, in] and .scale float32 [out, 1]
   with e=m63 also: model.embed_tokens.weight.int8 int8 [rows, 1024], .scale float32 [rows, 1] (= m 2^E), .m int32 [rows, 1],
   .log2step int64 [] (E). Without them the builder rounds the checkpoint's embedding itself (qwen3.embed_rows, "m63")
   and says so in meta["embedding"].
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

from ilogs.finetune.intv2_ref import (DM, F64, FACT, FF, FLOGIT, FQK, FRES, H, HD, HK, I64, OSH, POLY, QMAX, SAT, TOTAL, TQ, WINDOW_RULE,
                                      IntV2, Lin, bitlen, file_sha256, isqrt, l2n, mm, mult, pow2_exp, req8, requant, rowscale, sha)

FORMAT = "ilogs-int-v3"
MAXPOS = 131072  # RoPE table rows (v2: 32,768): segments up to 128K tokens need no format change
SITES = ("x1", "x2", "a", "d")
D_BLOCK, E_CAP = 128, 20  # d=b128 (meta d_block): block of the MLP width per int8 step of D8; h saturated to +-127 << E_CAP first


K4F, K4GROUP = 8, 32  # K4 keys (ilogs/finetune/intv4_k4_draft.py items 1-4): X has F = 8 fraction bits below the K8 step; m per 32 channels


def k4_layer_list(meta, win, k4=None):
    """Stored layers whose keys are K4 (v17.5, 2026-12-11; windowed or not). k4: a list (explicit layers), True (meta's
    "k4_layers", else every unwindowed layer: the v15 draft), None / False (meta's "k4_layers", [] when absent: every file
    without the key keeps K8 keys everywhere). ILOGS_K4_LAYERS="3,10" overrides (probes)."""
    env = os.environ.get("ILOGS_K4_LAYERS")
    if env is not None:
        return sorted(int(i) for i in env.split(",") if i != "")
    if isinstance(k4, (list, tuple)):
        return sorted(int(i) for i in k4)
    ml = meta.get("k4_layers")
    if ml is not None:
        return sorted(int(i) for i in ml)
    return [i for i, w in enumerate(win) if not w] if k4 is True else []


def k4_quant(X):
    """X int64 [..., 128] (|X| <= 127 << K4F) -> (K4 [..., 128] in [-7, 7], m [..., 4] in [1, 255], E [..., 1] in [0, 5]);
    intv4_k4_draft item 2-3: T = max_g A_g, E = bitlen(ceil(T / 1785) - 1), m_g = max(1, ceil(A_g / (7 << E))), round half away."""
    Xg = X.view(*X.shape[:-1], HD // K4GROUP, K4GROUP)
    A = Xg.abs().amax(-1)
    T = A.amax(-1, keepdim=True)
    c = (T + 1784) // 1785
    E = torch.where(T > 0, bitlen((c - 1).clamp(min=0)), torch.zeros_like(T))
    d7 = torch.full_like(A, 7) << E
    m = ((A + d7 - 1) // d7).clamp(min=1)
    S = (m << E)[..., None]
    K4 = (torch.sign(Xg) * ((2 * Xg.abs() + S) // (2 * S))).clamp(-7, 7)
    assert int(m.max()) <= 255 and int(E.max()) <= 5
    return K4.reshape(X.shape), m, E


def win_list():
    """ILOGS_WIN_LIST="256,512,...": an explicit window per layer, 0 = global (speed probes; unhealed bits). Empty: off."""
    import os
    v = os.environ.get("ILOGS_WIN_LIST", "")
    return [int(x) for x in v.split(",")] if v else []


def win_map():
    """ILOGS_WIN_MAP="1024:256,2048:512": replace each layer window W by the mapped one (speed probes; same model weights, so
    the bits are the unhealed model's). Empty: off."""
    import os
    v = os.environ.get("ILOGS_WIN_MAP", "")
    return {int(a): int(b) for a, b in (x.split(":") for x in v.split(",") if x)} if v else {}

class IntV3(IntV2):
    def __init__(self, path, device="cpu", k4=None):
        from safetensors import safe_open
        self.dev = dev = torch.device(device)
        with safe_open(path, "pt") as f:
            self.meta = json.loads(f.metadata()["ilogs"])
            assert self.meta["format"] == FORMAT and self.meta.get("window_rule", WINDOW_RULE) == WINDOW_RULE, self.meta["format"]
            g = lambda n: f.get_tensor(n).to(dev)  # noqa: E731
            self.cos, self.sin = g("rope.cos").to(I64), g("rope.sin").to(I64)
            self.sig, self.exp_cdf = g("tab.sig").to(I64), g("tab.exp_cdf").to(I64)
            self.head_w, self.head_m, self.Gf = g("head.w"), g("head.m").to(I64), g("Gf").to(I64)
            self.mh, self.shh = (int(v) for v in f.get_tensor("head.q"))
            self.V, self.E, self.q8 = int(self.meta["vocab"]), int(self.meta["emb_log2step"]), self.meta.get("q") == "r8"
            self.layers = []
            nkv = self.meta.get("num_key_value_heads")  # a list: per-layer KV heads (v15g4); absent / scalar: HK in every layer
            if isinstance(nkv, list):
                self.hk = [int(v) for v in nkv]  # read by the engine (IntV3Fast)
            hks = [int(v) for v in nkv] if isinstance(nkv, list) else [HK] * self.meta["layers"]
            for i in range(self.meta["layers"]):
                p = f"l{i}."
                qk = [int(v) for v in f.get_tensor(p + "qk")]
                self.layers.append(dict(qkv=Lin(f, p + "qkv", dev), o=Lin(f, p + "o", dev), gu=Lin(f, p + "gu", dev), down=Lin(f, p + "down", dev),
                                        G1=g(p + "G1").to(I64), G2=g(p + "G2").to(I64), Gq=g(p + "Gq").to(I64), Gk=g(p + "Gk").to(I64),
                                        ev=g(p + "ev").to(I64).repeat_interleave(H // hks[i], 0).reshape(-1), hk=hks[i],
                                        mq=qk[0], shq=qk[1], mk=qk[2], shk=qk[3], SH=qk[4],
                                        static=[int(v) for v in f.get_tensor(p + "static")], n1=[int(v) for v in f.get_tensor(p + "n1")],
                                        n2=[int(v) for v in f.get_tensor(p + "n2")], sa=int(f.get_tensor(p + "sa")[0]), sd=int(f.get_tensor(p + "sd")[0])))
        self.pairs = self.meta.get("pairs")  # token pairs (1b): separate input / output rows
        if self.pairs:
            self.pbase, self.NP = int(self.pairs["base"]), int(self.pairs["n"])
            self.pin_x = None
            if (self.meta.get("pair_rule") or {}).get("rule") == "c1":  # 1b rule c1: rows composed from the constituents
                from ilogs.finetune.pairs import c1_rows
                pr = self.meta["pair_rule"]
                with safe_open(path, "pt") as f:
                    cw = {k: f.get_tensor(f"pair.c1.{k}").to(dev).to(I64) for k in ("F1", "F2", "G1", "G2")}
                cw.update(s1=int(pr["s1"]), t1=int(pr["t1"]))
                pp = torch.as_tensor(np.load(Path(self.pairs["dict_path"]) / "pairs.npy").astype(np.int64)[:self.NP], device=dev)
                u = lambda t: self.head_w[t].to(I64) * self.head_m[t][:, None]  # noqa: E731
                x, self.pout_w, self.pout_m = c1_rows(cw, u(pp[:, 0]), u(pp[:, 1]), FRES + self.E)
                self.pin_x_sat = int((x.abs() > 2147483647).sum())
                self.pin_x = x.clamp(-2147483647, 2147483647)
            else:
                with safe_open(path, "pt") as f:
                    self.pin_w, self.pin_m = f.get_tensor("pair.in.w").to(dev), f.get_tensor("pair.in.m").to(dev).to(I64)
                    self.pout_w, self.pout_m = f.get_tensor("pair.out.w").to(dev), f.get_tensor("pair.out.m").to(dev).to(I64)
        self.dblock = int(self.meta.get("d_block") or 0)
        self.dexp_max, self.dexp0, self.dsat, self.dn = 0, None, 0, 0  # d_block: the largest block exponent seen; layer 0's exponents of the last forward; values saturated / seen
        w = self.meta.get("window") or None
        self.win = [(w["window"], w["sinks"]) if w and i in w["windowed_layers"] else None for i in range(self.meta["layers"])]
        ws = self.meta.get("windows")  # per-layer windows (config "ilogs_windows": W per layer, 0 = global; qwen3.set_layer_windows)
        if ws:
            self.win = [(int(x), int(self.meta.get("window_sinks", 4))) if x else None for x in ws]
        wm = win_map()
        if wm:  # speed probes only (ILOGS_WIN_MAP): another window per layer than the model was healed with
            self.win = [(wm.get(w[0], w[0]), w[1]) if w else None for w in self.win]
        wl = win_list()
        if wl:  # speed probes only (ILOGS_WIN_LIST): an explicit window per layer (0 = global)
            assert len(wl) == len(self.win), (wl, self.win)
            ns = next((w[1] for w in self.win if w), 4)
            self.win = [(x, ns) if x else None for x in wl]
        self.k4_layers = k4_layer_list(self.meta, self.win, k4)
        self.head_win = {}  # {layer: {kv_head: (window, sinks)}} (meta "head_windows", item 8)
        for li, h, w, sk in (self.meta.get("head_windows") or []):
            assert self.win[li] is not None and int(sk) == self.win[li][1], (li, h, w, sk, self.win[li])
            self.head_win.setdefault(int(li), {})[int(h)] = (int(w), int(sk))

    def down_block(self, lin, h):
        """d_block path: hh = clamp(h, +-127 << E_CAP), per (row, block j of D_BLOCK channels) e = max(bitlen(block absmax) - 7, 0)
        (<= E_CAP), D8 = clamp(requant(hh, e), -127, 127); acc_j = D8_j . down.w_j (int32), acc64 = sum_j acc_j << e_j
        (|acc64| < 2^21 * 2^20 * 24 < 2^46), y = requant(acc64 * m, sh) (rs = 1, rs0 = 0). Returns (y, e int64 [..., nb])."""
        hh = h.clamp(-(127 << E_CAP), 127 << E_CAP)
        self.dsat += int((hh != h).sum()); self.dn += h.numel()
        hb = hh.unflatten(-1, (-1, D_BLOCK))
        e = (bitlen(hb.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)
        d8 = requant(hb, e).clamp(-127, 127)
        nb = hb.shape[-2]
        wb = lin.w.view(nb, D_BLOCK, -1)
        acc = torch.zeros(*h.shape[:-1], wb.shape[-1], dtype=I64, device=h.device)
        for j in range(nb):
            acc += torch.matmul(d8[..., j, :].to(F64), wb[j]).to(I64) << e[..., j, :]
        e = e[..., 0]
        self.dexp_max = max(self.dexp_max, int(e.max()))
        return requant(acc * lin.m, lin.sh), e

    @staticmethod
    def one(x):
        return torch.ones_like(x[..., :1]), torch.zeros_like(x[..., :1])

    def norm8s(self, x, G, mN, shN):
        s0 = (bitlen(x.abs().amax(-1, keepdim=True)) - 18).clamp(min=0)
        xs = x >> s0
        n = isqrt((xs * xs).sum(-1, keepdim=True)) + 1
        y = (xs * ((mN << 30) // n) + (1 << 15)) >> 16
        return (((y * G + (1 << (shN - 1))) >> shN).clamp(-127, 127), *self.one(x))

    def k4_keys(self, raw, G, mk, shk):
        """K4 keys of a k4 layer: X = clamp(requant(R mk, shk - F), +-(127 << F)) (R as qk: l2n, Gk, RoPE), then k4_quant ->
        (K4 * m per group [B, T, hk, 128] (|.| <= 1785), E [B, T, hk, 1])."""
        X = (l2n(raw, TQ) * G + (1 << 13)) >> 14
        T = raw.shape[1]
        c, s = self.cos[:T, None, :], self.sin[:T, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        X = requant(R * mk, torch.tensor(shk - K4F, device=R.device)).clamp(-(127 << K4F), 127 << K4F)
        K4, m, E = k4_quant(X)
        return K4 * m.repeat_interleave(K4GROUP, -1), E

    def attention(self, Q, K, V, SH, win, chunk=256, hwin=None):
        """Q [T, 16, 128] (15-bit), K, V [T, hk, 128] (int8 values; hk = 8, or the layer's KV heads) of one row -> o int64 [T, 16 * 128].
        K4 layer: K = (K4 * m [T, hk, 128], E [T, hk, 1]) and SH = the layer's SH + F: s = (Q8 . K4 m) << E (int32 exact)."""
        KE = None
        if isinstance(K, tuple):
            K, KE = K
        HK = K.shape[1]
        if not self.q8:
            assert HK == 8 and not hwin, "per-layer KV heads / per-head windows need int8 q"
            return IntV2.attention(self, Q, K, V, SH, win, chunk)
        T, G = Q.shape[0], H // HK
        e = (bitlen(Q.abs().amax(-1, keepdim=True)) - 7).clamp(min=0)          # [T, 16, 1]
        Q = requant(Q, e).clamp(-127, 127)
        sh = SH - e
        Kt, Vt = K.permute(1, 2, 0).to(F64), V.permute(1, 0, 2).to(F64)
        kk = torch.arange(T, device=Q.device)[None, :]
        out = torch.empty(T, H, HD, dtype=I64, device=Q.device)
        C1, C2, C3 = POLY
        for t0 in range(0, T, chunk):
            q = Q[t0:t0 + chunk]
            Tc = q.shape[0]
            grp = lambda t: t.view(Tc, HK, G, -1).permute(1, 2, 0, 3).reshape(HK, G * Tc, -1)  # noqa: E731
            n = t0 + Tc
            s = torch.matmul(grp(q).to(F64), Kt[:, :, :n]).to(I64)
            if KE is not None:
                s = s << KE[:n, :, 0].permute(1, 0)[:, None, :]
                assert int(s.abs().max()) < 1 << 30
            shg = grp(sh[t0:t0 + chunk])
            pp = (t0 + torch.arange(Tc, device=Q.device))[:, None]
            vis = kk[:, :n] <= pp
            if hwin:  # per-KV-head windows (item 8): vis [HK, G * Tc, n], the grp layout (head, g, row)
                wh = torch.tensor([hwin.get(h, win)[0] for h in range(HK)], device=Q.device)[:, None, None]
                vis = (vis[None] & ((kk[None, :, :n] >= pp[None] - (wh - 1)) | (kk[None, :, :n] < win[1]))).repeat(1, G, 1)
            else:
                if win is not None:
                    vis = vis & ((kk[:, :n] >= pp - (win[0] - 1)) | (kk[:, :n] < win[1]))
                vis = vis.repeat(G, 1)[None]
            m = torch.where(vis, s, torch.full_like(s, -(1 << 62))).amax(-1, keepdim=True)
            dd = m - torch.where(vis, s, m)
            dd = torch.where(shg >= 0, dd >> shg.clamp(min=0), dd << (-shg).clamp(min=0))
            ee, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            P = ((y >> 3).clamp(max=4095) >> ee.clamp(max=31)) * vis
            del s, dd, ee, f, y
            l = P.sum(-1, keepdim=True).clamp(min=1)
            acc = (torch.matmul((P >> 6).to(F64), Vt[:, :n]).to(I64) * 64 + torch.matmul((P & 63).to(F64), Vt[:, :n]).to(I64)) << OSH
            o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
            out[t0:t0 + Tc] = o.view(HK, G, Tc, HD).permute(2, 0, 1, 3).reshape(Tc, H, HD)
        return out.view(T, H * HD)

    def embed(self, tokens):
        t = tokens.to(self.dev)
        if getattr(self, "pairs", None):  # 1b: ids >= base take the pair input rows
            isp = t >= self.pbase
            tt, tp = torch.where(isp, 0, t), (t - self.pbase).clamp(min=0)
            if self.pin_x is not None:  # rule c1: input rows already in x0 units
                x = self.head_w[tt].to(I64) * self.head_m[tt][..., None]
                return torch.where(isp[..., None], self.pin_x[tp], requant(x, torch.tensor(-(FRES + self.E), device=self.dev)))
            w = torch.where(isp[..., None], self.pin_w[tp].to(I64), self.head_w[tt].to(I64))
            m = torch.where(isp, self.pin_m[tp], self.head_m[tt])
            return requant(w * m[..., None], torch.tensor(-(FRES + self.E), device=self.dev))
        return requant(self.head_w[t].to(I64) * self.head_m[t][..., None], torch.tensor(-(FRES + self.E), device=self.dev))

    @torch.no_grad()
    def forward(self, tokens, per_layer=None):
        """tokens int64 [B, T], each row a segment from position 0 -> the residual after the last layer, int64 [B, T, 1024]."""
        B, T = tokens.shape
        x = self.embed(tokens)
        dev = self.dev
        for li, (p, win) in enumerate(zip(self.layers, self.win)):
            s1, s2, sa, sd = p["static"]
            qkv = p["qkv"](*(self.norm8s(x, p["G1"], *p["n1"]) if s1 else self.norm8(x, p["G1"])))
            q = self.qk(qkv[..., :H * HD].view(B, T, H, HD), p["Gq"], p["mq"], p["shq"], QMAX)
            hk = p["hk"]
            v = qkv[..., (H + hk) * HD:].clamp(-127, 127).view(B, T, hk, HD)
            if li in self.k4_layers:  # K4 keys (k4_layer_list; windowed or not)
                assert self.q8, "K4 keys need int8 q"
                km, ke = self.k4_keys(qkv[..., H * HD:(H + hk) * HD].view(B, T, hk, HD), p["Gk"], p["mk"], p["shk"])
                u = torch.stack([self.attention(q[b], (km[b], ke[b]), v[b], p["SH"] + K4F, win, hwin=self.head_win.get(li)) for b in range(B)]) << p["ev"]
            else:
                k = self.qk(qkv[..., H * HD:(H + hk) * HD].view(B, T, hk, HD), p["Gk"], p["mk"], p["shk"], 127)
                u = torch.stack([self.attention(q[b], k[b], v[b], p["SH"], win, hwin=self.head_win.get(li)) for b in range(B)]) << p["ev"]
            if sa:
                x = (x + p["o"](requant(u, torch.tensor(p["sa"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                A8, M = req8(u)
                x = (x + p["o"](A8, *rowscale(M))).clamp(-SAT, SAT)
            g, up = p["gu"](*(self.norm8s(x, p["G2"], *p["n2"]) if s2 else self.norm8(x, p["G2"]))).chunk(2, -1)
            h = self.silu_mul(g, up)
            if self.dblock:
                y, e = self.down_block(p["down"], h)
                if p is self.layers[0]:
                    self.dexp0 = e
                x = (x + y).clamp(-SAT, SAT)
            elif sd:
                x = (x + p["down"](requant(h, torch.tensor(p["sd"], device=dev)).clamp(-127, 127), *self.one(x))).clamp(-SAT, SAT)
            else:
                D8, M = req8(h)
                x = (x + p["down"](D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x))
        return x

    @torch.no_grad()
    def logits(self, x, rows=128):
        """x int64 [R, 1024] (forward output rows) -> int64 [R, V] logits in Q.10 (int32 values), the V real tokens only."""
        X8, rs, rs0 = self.norm8(x, self.Gf)
        hs = rs * self.mh
        hb = (bitlen(hs) - 15).clamp(min=0)
        hr, s = hs >> hb, self.shh - rs0 - hb
        W, m = self.head_w[:self.V].to(F64).t().contiguous(), self.head_m[:self.V]
        if getattr(self, "pairs", None):  # 1b: the pair head rows follow the V token rows
            W, m = torch.cat([W, self.pout_w.to(F64).t()], 1).contiguous(), torch.cat([m, self.pout_m])
        out = []
        for i in range(0, X8.shape[0], rows):
            t = torch.matmul(X8[i:i + rows].to(F64), W).to(I64) * m
            assert int(t.abs().max()) < 1 << 30
            out.append(requant(t * hr[i:i + rows], s[i:i + rows]).clamp(-(1 << 30), 1 << 30))
        return torch.cat(out)

    def bounds(self, logits, tokens):
        """(lo, hi) int64 [rows] of the token's interval in the row's CDF (total 2^30); logits [rows, V] (pairs: [rows, V + n])."""
        tok_only = logits.shape[1] == self.V and (tokens.numel() == 0 or int(tokens.max()) < self.V)  # a pair file's V-column head, no pair ids
        if getattr(self, "pairs", None) and not tok_only:
            assert logits.shape[1] == self.V + self.NP
            t = tokens.to(I64)
            return IntV2.bounds(self, logits, torch.where(t >= self.pbase, self.V + t - self.pbase, t))
        assert logits.shape[1] == self.V
        return IntV2.bounds(self, logits, tokens)


# ------------------------------------------------------------------ builder
def qfmt_r8(a, qat):
    return bool(a.q8 or qat.get("q") == "r8")


def build(a):
    from safetensors.torch import load_file, save_file
    from ilogs.finetune import intfmt, qwen3 as Q
    src = Path(a.src)
    cfg = json.loads((src / "config.json").read_text())
    qat = cfg.get("ilogs_qat", {})
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]) == (DM, H, HK, HD, FF)
    assert qat.get("w") == "int8", "needs a w=int8 QAT checkpoint"
    L, window = cfg["num_hidden_layers"], cfg.get("ilogs_window")
    ffs = [int(v) for v in cfg.get("ilogs_intermediate") or [FF] * L]  # per-layer MLP widths (mlp_prune.py: config "ilogs_intermediate")
    assert len(ffs) == L and all(0 < f <= FF and f % 128 == 0 for f in ffs), ffs  # gu.w [2 f, 1024], down.w [1024, f]
    hks = [int(v) for v in cfg.get("ilogs_kv_heads") or [HK] * L]  # per-layer KV heads (kv_merge.py: config "ilogs_kv_heads")
    assert len(hks) == L and all(H % k == 0 for k in hks), hks
    assert hks == [HK] * L or qfmt_r8(a, qat), "per-layer KV heads need int8 q (r8)"
    dblk = qat.get("d") == "b128"  # block-scaled D8 (meta d_block): no static d step, the exponents are computed per row and block
    assert not dblk or all(f % D_BLOCK == 0 for f in ffs), ffs
    keys = a.static if a.static is not None else "".join(k for k in "nad" if k in qat and qat[k] == "s8")
    assert not (dblk and "d" in keys), keys
    static = dict(x1="n" in keys, x2="n" in keys, a="a" in keys, d="d" in keys)
    qfmt = "r8" if (a.q8 or qat.get("q") == "r8") else "int16"
    steps = cfg.get("ilogs_static_steps")
    assert steps or not any(static.values()), "static sites need config ilogs_static_steps (ilogs/finetune/static_steps.py)"
    # K / c, q c and V scales on validation text (intfmt.calibrate), on --calib-src when the source has another vocabulary
    # than the calibration token roots (a checkpoint with the same layer weights and the roots' vocabulary)
    dev = torch.device("cuda")
    csrc = Path(a.calib_src or a.src)
    Q.Layer.forward = intfmt.layer_forward
    fm = Q.load(csrc, 0, 0, dev, attn="fa4")
    for i, layer in enumerate(fm.layers):
        layer._li = i
    intfmt.calibrate(fm, dev, json.loads((csrc / "config.json").read_text())["eos_token_id"], prefix=a.tok_prefix)
    stats = [dict(kc=float(s["kc"]), qc=float(s["qc"]), v=s["v"].double().cpu()) for s in intfmt.STATE["stats"]]
    del fm
    sd = {k: v.to(F64) for k, v in load_file(str(src / "model.safetensors")).items()}
    w8 = load_file(str(src / "model_int8.safetensors"))
    out, report = {}, {}

    def lin(name, keys, colscale):
        q = torch.cat([w8[k + ".int8"] for k in keys])
        sc = torch.cat([w8[k + ".scale"].double().reshape(-1) for k in keys])
        for k in keys:  # the merged bf16 weights are these integers times their scale
            assert torch.allclose(w8[k + ".int8"].double() * w8[k + ".scale"].double(), sd[k], rtol=1e-2, atol=1e-6), k
        out[name + ".w"] = q
        out[name + ".m"], out[name + ".sh"] = mult(sc * colscale)

    def nstat(g, e):
        """(mN, shN) of a static norm8 site with step 2^e: X8 = (x' / n) (G / 2^14) max |g| sqrt(1024) 2^-e."""
        m, s = mult(float(g.abs().max()) * math.sqrt(DM) * 2.0 ** -e)
        assert int(s) + 28 >= 1
        return torch.tensor([int(m), int(s) + 28], dtype=I64)

    for i in range(L):
        p, o = f"model.layers.{i}.", f"l{i}."
        st = stats[i]
        g1, g2 = sd[p + "input_layernorm.weight"], sd[p + "post_attention_layernorm.weight"]
        gq, gk = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
        c = torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)
        ev = pow2_exp(st["v"])
        ek = int(pow2_exp(st["kc"]))
        emin = int(ev.min())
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
        e = {k: int(steps[k][i]) for k in SITES} if steps else {}
        out[o + "static"] = torch.tensor([int(static[k]) for k in SITES], dtype=torch.int8)
        out[o + "n1"] = nstat(g1, e["x1"]) if static["x1"] else torch.zeros(2, dtype=I64)
        out[o + "n2"] = nstat(g2, e["x2"]) if static["x2"] else torch.zeros(2, dtype=I64)
        out[o + "sa"] = torch.tensor([e["a"] - emin + OSH if static["a"] else 0], dtype=I64)   # u = o << ev is in units of 2^(emin - OSH)
        out[o + "sd"] = torch.tensor([e["d"] + FACT if static["d"] else 0], dtype=I64)         # h is Q.12
        # real factor of one unit of each GEMM input (v2's row-max sites: of X8 * rs * 2^rs0)
        n1 = 2.0 ** e["x1"] if static["x1"] else float(g1.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        n2 = 2.0 ** e["x2"] if static["x2"] else float(g2.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30)
        fa = 2.0 ** e["a"] if static["a"] else 2.0 ** (emin - OSH) / 127
        fd = 2.0 ** e["d"] if static["d"] else 2.0 ** -FACT if dblk else 2.0 ** -FACT / 127  # d_block: D8 << e is h in Q.12
        vcol = torch.pow(torch.tensor(2.0, dtype=F64), -ev.double()).reshape(-1)
        assert sd[p + "self_attn.k_proj.weight"].shape[0] == hks[i] * HD and ev.shape == (hks[i], HD), (i, hks[i])
        lin(o + "qkv", [p + f"self_attn.{n}_proj.weight" for n in "qkv"], n1 * torch.cat([torch.full(((H + hks[i]) * HD,), 2.0 ** FQK, dtype=F64), vcol]))  # rows q | k | v: H*HD + 2*hk*HD
        lin(o + "o", [p + "self_attn.o_proj.weight"], fa * 2.0 ** FRES)
        lin(o + "gu", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], n2 * 2.0 ** FACT)
        lin(o + "down", [p + "mlp.down_proj.weight"], fd * 2.0 ** FRES)
        report[f"l{i}"] = dict(SH=SH, k_step_log2=ek, v_step_log2=[int(ev.min()), int(ev.max())], max_kc=st["kc"], max_qc=st["qc"], q_step=sq, static_log2=e)
    k0 = "model.embed_tokens.weight"
    if k0 + ".m" in w8:
        hw, hm, E, how = w8[k0 + ".int8"], w8[k0 + ".m"].reshape(-1), int(w8[k0 + ".log2step"]), "model_int8.safetensors (QAT e=m63)"
    else:
        hw, _, hm, E = Q.embed_rows(sd[k0].float(), "m63")
        hm, how = hm.reshape(-1), "rounded by the builder (qwen3.embed_rows m63): the checkpoint was not trained on this grid"
    assert int(hm.min()) >= 1 and int(hm.max()) <= 63 and FRES + E >= -8
    cc = cfg.get("ilogs_pair_compose")  # 1b rule c1: composer weights + a dictionary (--pair-dict) instead of pair rows
    if cc:
        assert a.pair_dict, "a compositional model needs --pair-dict (the dictionary the int file names)"
        cw = torch.load(src / cc.get("int_weights", "composer_c1.pt"))
        for k in ("F1", "F2", "G1", "G2"):
            assert int(cw[k].abs().max()) <= 127
            out[f"pair.c1.{k}"] = cw[k].to(torch.int8)
        dnp = np.load(Path(a.pair_dict) / "pairs.npy")
        pc_c1 = dict(base=151936, n=int(a.pair_n or len(dnp)), dict_path=str(a.pair_dict),
                     dict_sha256=file_sha256(Path(a.pair_dict) / "pairs.npy"), rule="c1")
        pr_c1 = dict(rule="c1", s1=int(cw["s1"]), t1=int(cw["t1"]), S2=int(cw["S2"]), T2=int(cw["T2"]), r=int(cc["r"]))
    pc = cfg.get("ilogs_pairs")  # token pairs (1b): rows base .. base + n - 1 of the checkpoint's head; input rows in ilogs.pair_in.weight
    if pc:
        pb, pn = int(pc.get("base", 151936)), int(pc["n"])
        assert k0 + ".m" in w8 and hw.shape[0] == pb + pn, "pairs need the QAT e=m63 int8 head with base + n rows"
        out["pair.out.w"], out["pair.out.m"] = hw[pb:].clone().to(torch.int8), hm[pb:].clone().to(torch.int32)
        out["pair.in.w"], out["pair.in.m"] = w8["ilogs.pair_in.weight.int8"].to(torch.int8), w8["ilogs.pair_in.weight.m"].reshape(-1).to(torch.int32)
        hw, hm = hw[:pb], hm[:pb]
        assert int(out["pair.in.m"].min()) >= 1 and int(out["pair.in.m"].max()) <= 63
    V = a.vocab or (len(np.load(src / "keep.npy")) if (src / "keep.npy").exists() else hw.shape[0])
    if a.vocab:  # e.g. 151669 for the full Qwen3 vocabulary: the checkpoint's unused rows beyond it are dropped, the padding zeroed
        rows = (V + 63) // 64 * 64
        hw, hm = hw[:rows].clone(), hm[:rows].clone()
        keep_w, keep_m = hw[a.input_rows].clone(), hm[a.input_rows].clone()
        assert all(V <= r < rows for r in a.input_rows), (a.input_rows, V, rows)
        hw[V:], hm[V:] = 0, 1
        hw[a.input_rows], hm[a.input_rows] = keep_w, keep_m  # input-only rows (--input-rows): their embedding is kept; never coded
    assert not a.input_rows or a.vocab, "--input-rows needs --vocab"
    assert hw.shape[0] % 64 == 0 or V == hw.shape[0], hw.shape
    pad = torch.ones(hw.shape[0], dtype=torch.bool); pad[:V] = False; pad[a.input_rows] = False
    assert not bool(hw[pad].any()), "padding rows must be zero"
    gf = sd["model.norm.weight"]
    out["head.w"], out["head.m"] = hw.to(torch.int8), hm.to(torch.int32)
    out["Gf"] = torch.round(gf / gf.abs().max() * (1 << 14)).to(torch.int32)
    out["head.q"] = torch.stack(mult(2.0 ** E * float(gf.abs().max()) * math.sqrt(DM) / (127 * 2.0 ** 30) * (1 << FLOGIT)))
    inv = 1.0 / (cfg["rope_theta"] ** (np.arange(0, HD, 2, dtype=np.float64) / HD))
    ang = np.arange(MAXPOS, dtype=np.float64)[:, None] * inv[None]
    out["rope.cos"] = torch.from_numpy(np.round(np.cos(ang) * (1 << 14)).astype(np.int16))
    out["rope.sin"] = torch.from_numpy(np.round(np.sin(ang) * (1 << 14)).astype(np.int16))
    sig = np.round(65536.0 / (1.0 + np.exp(-np.arange(1026, dtype=np.float64) / 64.0)))
    sig[1024:] = 65536
    out["tab.sig"] = torch.from_numpy(sig.astype(np.int32))
    out["tab.exp_cdf"] = torch.from_numpy(np.floor(16777216.0 * np.exp(-np.arange(17408, dtype=np.float64) / 1024.0)).astype(np.int32))
    sha_f = src / "model.safetensors.sha256"
    meta = dict(format=FORMAT, source=str(src), source_sha256=sha_f.read_text().split()[0] if sha_f.exists() else file_sha256(src / "model.safetensors"),
                vocab=V, vocab_rows=int(hw.shape[0]), emb_log2step=E, embedding=how, q=qfmt, layers=L, kept_layers=cfg.get("ilogs_kept_layers"), window=window,
                **(dict(window_rule=WINDOW_RULE) if window or cfg.get("ilogs_windows") else {}),
                **(dict(windows=[int(x) for x in cfg["ilogs_windows"]], window_sinks=4) if cfg.get("ilogs_windows") else {}), static=static, static_log2=steps if any(static.values()) else None,
                **(dict(input_rows=sorted(a.input_rows)) if a.input_rows else {}),
                **(dict(pairs=dict(base=pb, n=pn, dict_path=pc.get("path"), dict_sha256=pc.get("sha256"), init=pc.get("init"), tied=pc.get("tied"),
                                   rule=pc.get("rule"))) if pc else {}),
                **(dict(pairs=pc_c1, pair_rule=pr_c1) if cc else {}),
                **(dict(head_windows=[[int(x) for x in e] for e in cfg["ilogs_head_windows"]]) if cfg.get("ilogs_head_windows") else {}),  # per-KV-head windows (item 8)
                **(dict(k4_layers=[int(i) for i in cfg["ilogs_k4_layers"]]) if cfg.get("ilogs_k4_layers") else {}),  # K4 key layers (qwen3.set_k4_layers; k4_layer_list reads it)
                **(dict(num_key_value_heads=hks) if hks != [HK] * L else {}),  # per-layer list only when not uniform (uniform files unchanged: 8 everywhere)
                **(dict(intermediate=ffs) if ffs != [FF] * L else {}),  # per-layer MLP widths only when pruned (the engine reads them from gu.w)
                **(dict(d_block=D_BLOCK, d_ecap=E_CAP) if dblk else {}),  # block-scaled D8 (IntV3.down_block)
                FRES=FRES, FQK=FQK, FACT=FACT, FLOGIT=FLOGIT, TQ=TQ, QMAX=QMAX, OSH=OSH, POLY=POLY, MAXPOS=MAXPOS, qat=qat,
                calib="ilogs.finetune.intfmt.calibrate", calib_src=str(csrc), calib_tok_prefix=a.tok_prefix, calib_tokens_per_domain=intfmt.CALIB,
                stats=[dict(kc=s["kc"], qc=s["qc"], v=s["v"].tolist()) for s in stats], **(dict(note=a.note) if a.note else {}))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "model.safetensors")
    save_file({k: v.contiguous() for k, v in out.items()}, path, metadata={"ilogs": json.dumps(meta)})
    h = file_sha256(path)
    open(path + ".sha256", "w").write(h + "  model.safetensors\n")
    json.dump(report, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    for f in os.listdir(a.out):
        os.chmod(os.path.join(a.out, f), 0o644)
    print(json.dumps(dict(out=path, sha256=h, gb=round(os.path.getsize(path) / 1e9, 3), vocab=V, static=static, embedding=how,
                          tensors={k: [str(v.dtype).replace("torch.", ""), list(v.shape)] for k, v in out.items() if not k.startswith("l") or k.startswith("l0.")})), flush=True)


# ------------------------------------------------------------------ test vector
def one_vector(m, ids):
    tok = torch.tensor(ids, device=m.dev)
    per = []
    x = m.forward(tok, per)
    lg = m.logits(x.reshape(-1, DM))
    lo, hi = m.bounds(lg, torch.roll(tok, -1, 1).reshape(-1))
    out = dict(device=str(m.dev), embedding=sha(m.embed(tok)), residual_after_layers=per, logits=sha(lg, "<i4"), bounds=sha(torch.stack([lo, hi])),
               logits_row0_first8=lg[0, :8].tolist(), bounds_row0=[int(lo[0]), int(hi[0])])
    if m.dblock:  # layer 0's D8 block exponents, int8 [rows, T, nb]
        out["d_exp_l0"] = sha(m.dexp0, "<i1")
        out["d_exp_max"] = m.dexp_max
        if tok.shape[1] <= 128:
            out["d_exp_l0_values"] = m.dexp0.to(torch.int8).tolist()
    return out


def vector(a):
    from transformers import AutoTokenizer
    m0 = IntV3(a.model, "cpu")
    meta = m0.meta
    tok = AutoTokenizer.from_pretrained(meta["source"])
    eos = tok.eos_token_id
    text = open(Path(__file__).resolve().parents[2] / "data" / "sample_texts" / "HDFS_2k.log", encoding="utf-8", errors="replace").read()
    t = tok(text[:60000], add_special_tokens=False)["input_ids"]
    tw = tok(text, add_special_tokens=False)["input_ids"]
    if meta.get("pairs"):  # 1b: every row is packed with the model's dictionary (canonical rule), so the rows carry pair ids
        from ilogs.finetune.pairs import PairDict
        pd = PairDict(meta["pairs"]["dict_path"])
        assert pd.sha256 == meta["pairs"]["dict_sha256"]
        t, tw = pd.pack(t)[0].tolist(), pd.pack(tw)[0].tolist()
    assert len(tw) >= a.wrap_T - 1, (len(tw), a.wrap_T)
    wrap = [[eos] + tw[:a.wrap_T - 1]]  # 2026-12-10: one row of wrap_T (8,192) tokens, many window wraps (ilogs-mac found H100 / Mac
    # archives disagreeing on 1024-window models; the 1,536-token long row wraps a 1024 window only once)
    short = [[eos] + t[i * 95:(i + 1) * 95] for i in range(3)]
    n = (meta["window"]["window"] if meta.get("window") else max(meta.get("windows") or [1024])) + 512
    long = [[eos] + t[:n - 1]]
    vec = dict(model=a.model, model_sha256=file_sha256(a.model), format=meta["format"], source=meta["source"], embedding=meta["embedding"],
               **(dict(model_note=meta["note"]) if meta.get("note") else {}), vocab=meta["vocab"], vocab_rows=meta["vocab_rows"],
               emb_log2step=meta["emb_log2step"], q=meta["q"], layers=meta["layers"], kept_layers=meta.get("kept_layers"), window=meta.get("window"),
               window_rule=meta.get("window_rule"), **(dict(windows=meta["windows"]) if meta.get("windows") else {}),
               **(dict(head_windows=meta["head_windows"]) if meta.get("head_windows") else {}),
               **(dict(d_block=meta["d_block"], d_ecap=meta["d_ecap"], d_exp_note="d_exp_l0 = sha256 of layer 0's D8 block exponents int8 [rows, T, nb] "
                       "(e = max(bitlen(block absmax of clamp(h, +-127 << d_ecap)) - 7, 0)); d_exp_l0_values: the exponents (short rows)") if meta.get("d_block") else {}), static=meta["static"], static_log2=meta["static_log2"],
               **(dict(num_key_value_heads=meta["num_key_value_heads"]) if isinstance(meta.get("num_key_value_heads"), list) else {}), SH=[int(p["SH"]) for p in m0.layers], OSH=OSH, POLY=POLY,
               note="rows are segments from position 0 ([EOS] first; token ids of the tokenizer in source). embedding = sha256 of the int64 (little endian) "
                    "residual [rows, T, 1024] before layer 0; residual_after_layers[i] = the same after layer i; logits = sha256 of the int32 logits "
                    "[rows * T, vocab] (Q.10, the padding rows left out); bounds = sha256 of int64 [2, rows * T] (lo, hi) of the next token of the row "
                    "(the last position wraps to the row's first token). ilogs/finetune/intv3_ref.py",
               **(dict(pairs=meta["pairs"], pair_ids_in_rows=dict(short=sum(x >= meta["pairs"]["base"] for r in short for x in r),
                                                                   long=sum(x >= meta["pairs"]["base"] for x in long[0]),
                                                                   wrap=sum(x >= meta["pairs"]["base"] for x in wrap[0]))) if meta.get("pairs") else {}),
               short=dict(tokens=short), long=dict(tokens=long, note=f"1 row of {n} tokens: crosses the window"),
               wrap=dict(tokens=wrap, note=f"1 row of {a.wrap_T} tokens (HDFS_2k.log): every windowed layer wraps its window many times; "
                         "devices: cuda unless --wrap-cpu (the same integer program as cpu)"))
    del m0
    rows = [("short", short), ("long", long), ("wrap", wrap)]
    if a.sat_npz:  # 2026-12-10: a row whose residual saturates (|x| = 2^31 - 1) at some layer: the H100 engine wrapped the int32 down
        # output there (v18wd8k AgentTrove64 archive, segment 837 position 22) while this spec saturates. Token ids live in a side file
        # (not in the vector: no document tokens in the repo); the vector keeps the file's path, the row's sha and the saturated positions.
        sat, info = sat_row(a, eos)
    if a.sat_npz and sat is not None:
        rows.append(("sat", sat))
        vec["sat"] = dict(tokens_file=a.sat_out, tokens_sha256=hashlib.sha256(np.asarray(sat, "<i8").tobytes()).hexdigest(), **info,
                          note="1 row whose residual reaches +-(2^31 - 1) (SAT): the residual adds x = clamp(x + y, +-SAT) with y = the o / down "
                               "output in int64 (no int32 wrap of y); tokens: int64 npy [1, T] in tokens_file")
    for d in a.devices:
        m = IntV3(a.model, d)
        for name, ids in rows:
            if name == "wrap" and d == "cpu" and not a.wrap_cpu:
                continue
            t0 = time.time()
            vec[name][d] = one_vector(m, ids)
            if name == "sat":
                vec[name]["tokens"] = ids  # in memory for this loop only; dropped before writing
            print(name, d, round(time.time() - t0), "s", vec[name][d]["logits"][:16], flush=True)
        del m
    if len(a.devices) > 1:
        vec["devices_agree"] = all(vec[n][a.devices[0]][k] == vec[n][d][k] for n in ("short", "long") for d in a.devices[1:]
                                   for k in ("embedding", "residual_after_layers", "logits", "bounds"))
        print("devices agree:", vec["devices_agree"], flush=True)
    if "sat" in vec:
        vec["sat"].pop("tokens", None)
    json.dump(vec, open(a.out, "w"), indent=1)


def sat_positions(m, ids):
    """[(layer, position)] where the residual after a layer has an entry at +-SAT (cuda forward, per-layer residuals)."""
    keep, sha0 = [], globals()["sha"]
    globals()["sha"] = lambda t, dt="<i8": t.clone()
    try:
        m.forward(torch.tensor(ids, device=m.dev), keep)
    finally:
        globals()["sha"] = sha0
    out = []
    for i, k in enumerate(keep):
        k = k.reshape(-1, DM)
        out += [(i, int(p)) for p in (k.abs() >= SAT).any(-1).nonzero()[:, 0].tolist()]
    return out


def sat_row(a, eos):
    """The first segment of --sat-npz (arr_<k>, the H100 zip's coded ids; --sat-segs order) whose first --sat-T positions saturate
    the residual under this model; saved as int64 [1, T] to --sat-out. Returns (row, info)."""
    z = np.load(a.sat_npz)
    m = IntV3(a.model, "cuda")
    order = a.sat_segs if a.sat_segs else list(range(len(z.files)))
    for k in order:
        q = z[f"arr_{k}"]
        if len(q) < a.sat_T - 1:
            continue
        ids = [[eos] + q[:a.sat_T - 1].tolist()]
        hit = sat_positions(m, ids)
        if hit:
            np.save(a.sat_out, np.asarray(ids, np.int64))
            del m
            return ids, dict(source_segment=int(k), T=a.sat_T, saturated=[list(h) for h in hit[:32]], saturated_count=len(hit))
    print(f"sat row: no segment of {a.sat_npz} saturates within {a.sat_T} positions; no sat row", flush=True)
    del m
    return None, None


# ------------------------------------------------------------------ bits against the float checkpoint under its QAT spec
def evaluate(a):
    from ilogs.finetune import heldout_eval as HE, qwen3 as Q
    from ilogs.finetune import prepare as P
    dev = torch.device("cuda")
    m = IntV3(a.model, dev)
    tok = P.tokenizer(a.src)
    eos, V = tok.eos_token_id, m.V
    cfg = json.loads((Path(a.src) / "config.json").read_text())
    fm = Q.load(a.src, 0, 0, dev, attn="fa4")
    spec = a.qat if a.qat is not None else ",".join(f"{k}={v}" for k, v in cfg.get("ilogs_qat", {}).items())
    if a.qat is not None and "e=" in spec:  # a checkpoint trained with e=... already stores the rounded embedding
        Q.embed_qat(fm, dict(x.split("=") for x in spec.split(","))["e"])
    sets = json.loads(Path(a.sets).read_text())["sets"]
    res = dict(int_model=a.model, int_sha256=file_sha256(a.model), float_model=a.src, float_qat=spec, docs_per_set=a.docs, segs_per_doc=a.segs,
               note="float = the checkpoint's fa4 forward under set_qat(float_qat) (float softmax in the attention, float CE over the vocab tokens)", sets={})
    with torch.no_grad():
        for name, v in sets.items():
            segs = []
            for _, tx in HE.read_docs(v["docs"][:a.docs]):
                segs += HE.units_of(tok, [tx])[0][:a.segs]
            bi = bf = bq = n = 0.0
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
                for sp in (None, spec):
                    Q.set_qat(sp)
                    h = fm.hidden(ids[None, :T], pos, mask)[0]
                    b = 0.0
                    for c in range(0, T, 1024):
                        lp = torch.log_softmax(h[c:c + 1024].float() @ fm.embed[:V].float().T, -1)
                        b += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                    bq, bf = (bq + b, bf) if sp else (bq, bf + b)
                Q.set_qat(None)
                n += T
            res["sets"][name] = dict(tokens=int(n), segments=len(segs), int_bits_per_token=round(bi / n, 5), qat_bits_per_token=round(bq / n, 5),
                                     float_bits_per_token=round(bf / n, 5), int_vs_qat_pct=round(100 * (bi / bq - 1), 4),
                                     int_vs_float_pct=round(100 * (bi / bf - 1), 4), seconds=round(time.time() - t0),
                                     **(dict(d_exp_max=m.dexp_max, d_saturated=m.dsat, d_values=m.dn) if m.dblock else {}))
            print(name, res["sets"][name], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--src", required=True); b.add_argument("--out", required=True)
    b.add_argument("--calib-src", default=None, help="checkpoint with the same layer weights and the vocabulary of the calibration token roots")
    b.add_argument("--tok-prefix", default="qwen3", help="token roots of the calibration text (p1: the pruned vocabulary's roots)")
    b.add_argument("--static", default=None, help="static sites, letters of n (both norm outputs), a, d; default: the n / a / d keys of the QAT spec")
    b.add_argument("--q8", action="store_true", help="int8 q per query row even if the QAT spec has no q=r8")
    b.add_argument("--vocab", type=int, default=None, help="number of tokens (default: len(keep.npy) of a pruned checkpoint, else every embedding row); "
                   "head rows are cut to this padded to a multiple of 64, the padding rows zeroed")
    b.add_argument("--input-rows", type=int, nargs="*", default=[], help="row ids >= --vocab whose embedding is kept (input-only tokens, e.g. the "
                   "splice marker 151669): usable as input ids, outside the coded distribution like the padding; meta input_rows")
    b.add_argument("--note", default=None)
    b.add_argument("--pair-dict", default=None, help="compositional model (rule c1): dictionary dir (pairs.npy) the int file names")
    b.add_argument("--pair-n", type=int, default=0)
    v = sub.add_parser("vector"); v.add_argument("--model", required=True); v.add_argument("--out", required=True)
    v.add_argument("--devices", nargs="+", default=["cpu"])
    v.add_argument("--wrap-T", type=int, default=8192); v.add_argument("--wrap-cpu", action="store_true")
    v.add_argument("--sat-npz", default=None, help="npz of coded segments (gb_zip_vs_spec.py --segs-out) to draw a saturating row from")
    v.add_argument("--sat-segs", nargs="*", type=int, default=None); v.add_argument("--sat-T", type=int, default=64)
    v.add_argument("--sat-out", default=None, help="where the saturating row's token ids go (int64 npy)")
    e = sub.add_parser("eval"); e.add_argument("--model", required=True); e.add_argument("--src", required=True); e.add_argument("--out", required=True)
    e.add_argument("--qat", default=None, help="QAT spec of the float comparison (default: the checkpoint's ilogs_qat)")
    e.add_argument("--sets", default=str(Path(__file__).resolve().parents[2] / "data" / "agent_logs" / "results" / "heldout_sets.json"))
    e.add_argument("--docs", type=int, default=3); e.add_argument("--segs", type=int, default=2)
    a = ap.parse_args()
    dict(build=build, vector=vector, eval=evaluate)[a.cmd](a)


if __name__ == "__main__":
    main()
