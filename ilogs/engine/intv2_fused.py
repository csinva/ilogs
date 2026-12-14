"""Fused elementwise kernels for ilogs-int-v2 on CUDA (v11, E5): IntV2Fast is IntV2Step with the int64 torch steps between
the GEMMs and attention done by four Triton kernels, one program per row (or per row and head), int64 arithmetic inside:
  _norm8     x = sat(x + y) (the residual add of the previous GEMM), then RMSNorm + gain + int8 row (intv2_ref.norm8)
  _qkrope    q / k L2 norm, Q1.14 gain, Q1.14 RoPE, requant and clamp (intv2_ref.qk); q as QH / QL int8, k and v (clamped
             qkv v columns) written to the slot cache at (slot, position)
  _oreq      o << ev[channel], int8 row and rowscale (step 5)
  _silureq   SiLU (table with linear interpolation) times up, int8 row and rowscale (step 6)
Same integers as intv2_ref (checked by data/benchmarks/intv2_check.py fast). The residual is kept as int32 (it saturates at
+-(2^31 - 1) anyway).
"""
import torch
import triton
import triton.language as tl

from ilogs.engine.int_kernels import igemm, igemm_rq, requant  # noqa: F401
from ilogs.engine.int_attn import iattn, iattn_split
from ilogs.engine.intv2 import IntV2Step
from ilogs.engine.intv2_ref import H, HK, HD, POLY, OSH, TQ, I64

SATV = 2147483647


import os as _os
QKR_WARPS = int(_os.environ.get("ILOGS_QKR_WARPS", "1"))  # _qkrope works on 64-element vectors: 1 warp
RECOMP = int(_os.environ.get("ILOGS_IRECOMP", "1"))
SKIP = int(_os.environ.get("ILOGS_ISKIP", "0"))
SPLIT = int(_os.environ.get("ILOGS_ISPLIT", "1"))  # v13: split-K integer attention for few long tiles
SPLIT_T = int(_os.environ.get("ILOGS_ISPLIT_T", "100000"))  # v17: split-K for long global decode at any tile count (was 48: -4 to -7% unzip at 32K, same integers)

@triton.jit
def _bitlen(v):
    """bits of v >= 0 (int64 scalar)."""
    k = tl.arange(0, 64).to(tl.int64)
    thr = tl.where(k < 63, tl.full([64], 1, tl.int64) << tl.minimum(k, 62), 0)
    return tl.sum(((v >= thr) & (k < 63)).to(tl.int64), 0)


@triton.jit
def _isqrt(n):
    s = tl.sqrt(n.to(tl.float64)).to(tl.int64)
    for _ in tl.static_range(2):
        s = s - (s * s > n).to(tl.int64)
        s = s + ((s + 1) * (s + 1) <= n).to(tl.int64)
    return s


@triton.jit
def _req8_rows(u, X8, RS, RS0, row, cols, mask, NORMN, n, ROWSC: tl.constexpr):
    """int8 of a row u (int64 vector) and its (rs, rs0): rowscale((M << 16) // n) for norm8, rowscale(M) otherwise."""
    M = tl.maximum(tl.max(tl.where(mask, tl.abs(u), 0), 0), 1)
    au = tl.abs(u)
    q = (au * 254 + M) // (2 * M)
    X = tl.where(u < 0, -q, q)
    tl.store(X8 + row * NORMN + cols, X.to(tl.int8), mask=mask)
    if ROWSC:
        v = (M << 16) // n
    else:
        v = M
    rs0 = tl.maximum(_bitlen(v) - 16, 0)
    tl.store(RS + row, (v >> rs0).to(tl.int32))
    tl.store(RS0 + row, rs0.to(tl.int32))


@triton.jit
def _norm8(X, Y, G, X8, RS, RS0, N, HAS_Y: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mk = c < N
    x = tl.load(X + row * N + c, mask=mk, other=0).to(tl.int64)
    if HAS_Y:
        y = tl.load(Y + row * N + c, mask=mk, other=0).to(tl.int64)
        x = tl.minimum(tl.maximum(x + y, -SATV_), SATV_)
        tl.store(X + row * N + c, x.to(tl.int32), mask=mk)
    s0 = tl.maximum(_bitlen(tl.max(tl.abs(x), 0)) - 18, 0)
    xs = x >> s0
    n = _isqrt(tl.sum(xs * xs, 0)) + 1
    g = tl.load(G + c, mask=mk, other=0).to(tl.int64)
    _req8_rows(xs * g, X8, RS, RS0, row, c, mk, N, n, True)


SATV_ = tl.constexpr(SATV)


@triton.jit
def _qkrope(QKV, POS, SLOT, COS, SIN, GQ, GK, QH, QL, KC, VC, sqkv, sc_s, sc_p, sc_h, mq, shq, mk, shk,
            NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, TQ_: tl.constexpr, RING=0):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    j = tl.arange(0, HALF)
    base = QKV + row * sqkv + h * D
    a = tl.load(base + j).to(tl.int64)
    b = tl.load(base + HALF + j).to(tl.int64)
    pos = tl.load(POS + row).to(tl.int64)
    slot = tl.load(SLOT + row).to(tl.int64)
    cp = pos
    if RING > 0:  # ring cache of a windowed layer: block 0 (the sinks) then a ring of RING positions (as engine._qk_rope_cache)
        cp = tl.where(pos < 64, pos, 64 + (pos - 64) % RING)
    if h >= NH + NKV:  # v: clamp the qkv v columns into the cache
        kh = h - NH - NKV
        dst = VC + slot * sc_s + cp * sc_p + kh * sc_h
        tl.store(dst + j, tl.minimum(tl.maximum(a, -127), 127).to(tl.int8))
        tl.store(dst + HALF + j, tl.minimum(tl.maximum(b, -127), 127).to(tl.int8))
    else:
        isq = h < NH
        # l2n(x, TQ)
        mx = tl.maximum(tl.max(tl.abs(a), 0), tl.max(tl.abs(b), 0))
        s0 = tl.maximum(_bitlen(mx) - 18, 0)
        a = a >> s0
        b = b >> s0
        s = _isqrt(tl.sum(a * a, 0) + tl.sum(b * b, 0)) + 1
        R = (TQ_ << 30) // s
        a = (a * R + (1 << 29)) >> 30
        b = (b * R + (1 << 29)) >> 30
        gp = tl.where(isq, GQ, GK)
        ga = tl.load(gp + j).to(tl.int64)
        gb = tl.load(gp + HALF + j).to(tl.int64)
        a = (a * ga + (1 << 13)) >> 14
        b = (b * gb + (1 << 13)) >> 14
        c = tl.load(COS + pos * HALF + j).to(tl.int64)
        sn = tl.load(SIN + pos * HALF + j).to(tl.int64)
        r1 = (a * c - b * sn + (1 << 13)) >> 14
        r2 = (b * c + a * sn + (1 << 13)) >> 14
        m = tl.where(isq, mq, mk).to(tl.int64)
        sh = tl.where(isq, shq, shk).to(tl.int64)
        rr = tl.maximum(sh, 0)
        lf = tl.maximum(-sh, 0)
        half = tl.where(rr > 0, tl.full((), 1, tl.int64) << tl.maximum(rr - 1, 0), 0)
        y1 = ((r1 * m + half) >> rr) << lf
        y2 = ((r2 * m + half) >> rr) << lf
        if isq:
            y1 = tl.minimum(tl.maximum(y1, -16383), 16383)
            y2 = tl.minimum(tl.maximum(y2, -16383), 16383)
            qb = row * NH * D + h * D
            tl.store(QH + qb + j, (y1 >> 7).to(tl.int8))
            tl.store(QH + qb + HALF + j, (y2 >> 7).to(tl.int8))
            tl.store(QL + qb + j, (y1 & 127).to(tl.int8))
            tl.store(QL + qb + HALF + j, (y2 & 127).to(tl.int8))
        else:
            kh = h - NH
            y1 = tl.minimum(tl.maximum(y1, -127), 127)
            y2 = tl.minimum(tl.maximum(y2, -127), 127)
            dst = KC + slot * sc_s + cp * sc_p + kh * sc_h
            tl.store(dst + j, y1.to(tl.int8))
            tl.store(dst + HALF + j, y2.to(tl.int8))


@triton.jit
def _oreq(O, EV, A8, RS, RS0, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, N)
    o = tl.load(O + row * N + c).to(tl.int64)
    ev = tl.load(EV + c).to(tl.int64)
    _req8_rows(o << ev, A8, RS, RS0, row, c, c < N, N, 1, False)


@triton.jit
def _silureq(GU, SIG, D8, RS, RS0, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mk = c < N
    g = tl.load(GU + row * 2 * N + c, mask=mk, other=0).to(tl.int64)
    u = tl.load(GU + row * 2 * N + N + c, mask=mk, other=0).to(tl.int64)
    a = tl.abs(g)
    idx = tl.minimum(a >> 6, 1024)
    fr = tl.where(idx >= 1024, 0, a & 63)
    s0 = tl.load(SIG + idx).to(tl.int64)
    s1 = tl.load(SIG + idx + 1).to(tl.int64)
    sg = s0 + (((s1 - s0) * fr + 32) >> 6)
    sg = tl.where(g < 0, 65536 - sg, sg)
    hh = (((g * sg + (1 << 15)) >> 16) * u + (1 << 11)) >> 12
    _req8_rows(hh, D8, RS, RS0, row, c, mk, N, 1, False)


class IntV2Fast(IntV2Step):
    def __init__(self, path, slots, max_len, qt=16, ring=None):
        nl = len(ring) if ring else None
        self.ring = list(ring) if ring else None
        # windowed layers with a ring keep block 0 plus RING positions; the others max_len
        super().__init__(path, slots, max_len, qt, lens=[64 + r if r else max_len for r in ring] if ring else None)
        self.ring = self.ring or [0] * len(self.layers)
        assert nl is None or nl == len(self.layers)
        self.gcfg = (32, 64, 128)
        self.gcfg_big = (128, 64, 128)
        self.emb32 = self.emb.to(torch.int32).contiguous()
        self.cos32 = self.cos.to(torch.int32).contiguous()
        self.sin32 = self.sin.to(torch.int32).contiguous()
        self.sig32 = self.sig.to(torch.int32).contiguous()
        for p in self.layers:
            for k in ("G1", "G2", "Gq", "Gk", "ev"):
                p[k + "32"] = p[k].to(torch.int32).contiguous()

    def _gemm(self, p, k, X8, rs, rs0, out=None):
        w, m, sh = p[k + "8"]
        # integer sums do not depend on the tiling: small tiles for unzip steps, 128 x 64 x 128 for zip calls (8-10% faster forward)
        cfg = self.gcfg if X8.shape[0] < 512 else self.gcfg_big
        return igemm_rq(X8, w, rs, rs0, m, sh, cfg=cfg, out=out)

    @torch.no_grad()
    def forward_rows(self, tokens, slots, pos, tiles, qt):
        M = tokens.shape[0]
        dev = tokens.device
        x = self.emb32[tokens]  # [M, 1024] int32, updated in place by _norm8
        x8 = torch.empty(M, 1024, dtype=torch.int8, device=dev)
        a8 = torch.empty(M, 2048, dtype=torch.int8, device=dev)
        d8 = torch.empty(M, 3072, dtype=torch.int8, device=dev)
        rs = torch.empty(M, dtype=torch.int32, device=dev)
        rs0 = torch.empty_like(rs)
        qh = torch.empty(M, H, HD, dtype=torch.int8, device=dev)
        ql = torch.empty_like(qh)
        y = None
        pos32, slot32 = pos.to(torch.int32).contiguous(), slots.to(torch.int32).contiguous()
        for i, (p, win) in enumerate(zip(self.layers, self.win)):
            _norm8[(M,)](x, y if y is not None else x, p["G132"], x8, rs, rs0, 1024, HAS_Y=y is not None, BLOCK=1024)
            qkv = self._gemm(p, "qkv", x8, rs, rs0)
            kc, vc = self.kc[i], self.vc[i]
            _qkrope[(M, H + 2 * HK)](qkv, pos32, slot32, self.cos32, self.sin32, p["Gq32"], p["Gk32"], qh, ql, kc, vc,
                                     qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), p["mq"], p["shq"], p["mk"], p["shk"],
                                     NH=H, NKV=HK, D=HD, TQ_=TQ, RING=self.ring[i], num_warps=QKR_WARPS)
            W, ns = (win if win is not None else (0, 4))
            if SPLIT and W == 0 and qt < 16 and tiles.shape[1] <= SPLIT_T and kc.shape[1] >= 8192:
                # few live tiles on a long global layer: key blocks spread over programs (same integers, 1.4-5x faster)
                o = iattn_split(qh, ql, kc, vc, tiles, p["SH"], OSH, H // HK, qt, POLY, W=W, nsink=ns, ring=self.ring[i], CH=32)
            else:
                o = iattn(qh, ql, kc, vc, tiles, self.tab, p["SH"], OSH, H // HK, qt, W=W, nsink=ns, ring=self.ring[i], poly=POLY,
                          recomp=RECOMP and qt >= 16, skip=SKIP)  # zip tiles: recompute scores instead of the scratch (same integers)
            _oreq[(M,)](o, p["ev32"], a8, rs, rs0, N=2048)
            y = self._gemm(p, "o", a8, rs, rs0)
            _norm8[(M,)](x, y, p["G232"], x8, rs, rs0, 1024, HAS_Y=True, BLOCK=1024)
            gu = self._gemm(p, "gu", x8, rs, rs0)
            _silureq[(M,)](gu, self.sig32, d8, rs, rs0, N=3072, BLOCK=4096)
            y = self._gemm(p, "down", d8, rs, rs0)
        return (x.to(I64) + y.to(I64)).clamp(-SATV, SATV)


@triton.jit
def _ihead(XH, XL, WH, WL, MQ, SH, OUT, TMAX, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WMAX: tl.constexpr = 0):
    """logits[M, N] int32 = (X . W^T * m + half) >> sh with X, W int16 values split as v = (v >> 6) * 64 + (v & 63) into int8
    halves: four int8 dots per tile, combined exactly in int32 (|X . W| <= 2^24)."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    hh = tl.zeros([BM, BN], tl.int32)
    hl = tl.zeros([BM, BN], tl.int32)
    ll = tl.zeros([BM, BN], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        am = (rm[:, None] < M) & (kk[None, :] < K)
        wm = (rn[:, None] < N) & (kk[None, :] < K)
        xh = tl.load(XH + rm[:, None] * K + kk[None, :], mask=am, other=0)
        xl = tl.load(XL + rm[:, None] * K + kk[None, :], mask=am, other=0)
        wh = tl.load(WH + rn[:, None] * K + kk[None, :], mask=wm, other=0)
        wl = tl.load(WL + rn[:, None] * K + kk[None, :], mask=wm, other=0)
        hh = tl.dot(xh, tl.trans(wh), hh, out_dtype=tl.int32)
        hl = tl.dot(xh, tl.trans(wl), hl, out_dtype=tl.int32)
        hl = tl.dot(xl, tl.trans(wh), hl, out_dtype=tl.int32)
        ll = tl.dot(xl, tl.trans(wl), ll, out_dtype=tl.int32)
    acc = hh.to(tl.int64) * 4096 + hl.to(tl.int64) * 64 + ll.to(tl.int64)
    mq = tl.load(MQ + rn, mask=rn < N, other=0)
    sh = tl.load(SH + rn, mask=rn < N, other=1)
    half = tl.full(sh.shape, 1, tl.int64) << (sh - 1)
    y = (acc * mq[None, :] + half[None, :]) >> sh[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], y.to(tl.int32), mask=(rm[:, None] < M) & (rn[None, :] < N))
    if WMAX == 1:  # v13: the row max of this column tile, so the CDF needs no separate pass over the logits for the row max
        ym = tl.max(tl.where(rn[None, :] < N, y, -2147483647), 1)
        tl.store(TMAX + rm * tl.num_programs(1) + pn, ym.to(tl.int32), mask=rm < M)


def _split8(v):
    return (v >> 6).to(torch.int8).contiguous(), (v & 63).to(torch.int8).contiguous()


def head_init(m):
    """Adds the split head weights to an IntV2 model on CUDA."""
    w = m.head_w.to(torch.int64)
    m.head_wh, m.head_wl = _split8(w)
    m.head_m64, m.head_sh64 = m.head_m.to(torch.int64).contiguous(), m.head_sh.to(torch.int64).contiguous()


HEAD_CFG_SMALL = (64, 64, 128, 4, 3)  # v13: 4-12% faster than (32, 128, 64) at 130-520 rows (unzip, spec)
HEAD_CFG_BIG = (32, 128, 64, 4, 3)


def head_logits(m, x, out=None, cfg=None, tmax=False):
    """x int64 [R, 1024] (forward output rows) -> int32 [R, V] logits, equal to IntV2.logits. tmax: also return the row max
    per column tile (int32 [R, cdiv(V, BN)]), from the GEMM epilogue."""
    from ilogs.engine.intv2_ref import l2n, T_HEAD
    X = l2n(x, T_HEAD)
    xh, xl = _split8(X)
    R, V = X.shape[0], m.head_wh.shape[0]
    y = torch.empty(R, V, dtype=torch.int32, device=x.device) if out is None else out
    if cfg is None:
        cfg = HEAD_CFG_BIG if R >= 1024 else HEAD_CFG_SMALL
    BM, BN, BK = cfg[:3]
    nw, ns = (cfg[3], cfg[4]) if len(cfg) > 3 else (4, 3)
    nt = triton.cdiv(V, BN)
    tm = torch.empty(R, nt, dtype=torch.int32, device=x.device) if tmax else y
    _ihead[(triton.cdiv(R, BM), nt)](xh, xl, m.head_wh, m.head_wl, m.head_m64, m.head_sh64, y, tm, R, V, 1024,
                                     BM=BM, BN=BN, BK=BK, WMAX=int(tmax), num_warps=nw, num_stages=ns)
    return (y, tm) if tmax else y
