"""Exact n-gram draft mixture in the integer coding CDF (ngram-mix, report 01b; offline probe commit 35ec6e0).

Each segment keeps a deterministic draft table over its own coded events (the residual tokens of the segment in coding order,
splice markers excluded), updated only with committed events, so zip (all events known) and unzip (speculative steps) compute
the same draft for every position:
  G rule   orders 32, 16, 8, 4, 2, 1 (longest first); a direct-mapped table per order (2^TB cells of int16 = q + 1) maps the
           hash of the window y[q - m, q) to q, the newest position whose context it is; position i looks up its window
           y[i - m, i) and takes the first order whose cell holds a q with the same window hash (64-bit polynomial hash, checked
           against the segment's own prefix hashes: a colliding cell is a miss for that order, never a wrong decode).
           The draft is y[q]; its bucket is (order, distance class of i - q).
  insert   after event i is committed: every order m <= i writes q = i into the cell of y[i - m, i) (a newer write wins).
Mixture (all integers, total 2^30 = intv2_ref.TOTAL): the int-v2 CDF is Q(j) = A(j) + 2 j with A(j) = ((P_<j >> k) Bq) // Cs
(A(P) = Bq = TOTAL - 2 P, P = present columns). With weight L / 2^16 (L = LAM16[bucket], 0 <= L < 2^16) and draft column d:
  Q'(j) = A(j) - ((A(j) L) >> 16) + 2 j + [j > d] R,   R = (Bq L) >> 16,   Q'(0) = 0
A - ((A L) >> 16) is non-decreasing in A, so every column keeps at least 2, the draft column gains R and Q'(P) = TOTAL. L = 0
(no draft, a draft outside the archive's packed vocabulary) is the plain CDF, bit for bit. Only the quantization changes: the
block prefix sums, k and Cs are the plain CDF's, so the fused bounds / search kernels take two more per-row values (d, L).
Speculative unzip: row j of a slot predicts position i = nb + t (nb committed, t speculated tokens before it); its lookup uses
the table (inserts < nb) plus the pending inserts nb .. i - 1 replayed per order from the row's own speculated tokens, which is
the sequential table state after inserting every position < i, so the row's draft equals zip's whenever the row is used.

Format: gb_archive wraps an archive zipped with the mixture as version byte NMIX_VERSION + varint table id + the archive from its
version byte on; table ids index TABLES (L per bucket, fit on training / held-out text only, data/benchmarks/ngram_mix_fit.py).

Mac / CPU decoders need: the same drafts (draft_np below, per segment, sequential), the same buckets and LAM16 table, and the
mixed quantization _qm in their CDF search (a per-row d and L, the same int64 ops); nothing else changes.
"""
import numpy as np

try:
    import numba as nb
except ImportError:  # pragma: no cover
    nb = None

ORDERS = (32, 16, 8, 4, 2, 1)
NO = len(ORDERS)
HB = 1000003  # prefix hash base: H[i + 1] = H[i] * HB + y[i] + 1 (int64, wrapping)
DCUT = (256, 2048)  # distance classes: i - q <= 256 (inside the local windows), <= 2048, beyond
NDC = len(DCUT) + 1
NB = NO * NDC  # buckets: order index * NDC + distance class
NMIX_VERSION = 7  # gb_archive version byte: varint table id, then the archive from its own version byte
TOTAL = 1 << 30
LAZY = __import__("os").environ.get("ILOGS_NMIX_LAZY", "1") == "1"  # zip drafts per segment batch in a worker, overlapped with the GPU (same values)
FAST_ZIP = __import__("os").environ.get("ILOGS_NMIX_FASTZIP", "1") == "1"  # zip_rows in one numba pass (0: the reference path; same values)

# L (weight x 2^16) per bucket, fit on training / held-out text only (data/benchmarks/ngram_mix_fit.py): id -> (tb rule, L[NB])
TABLES = {
    # 1 (2026-12-12): heldout_agent + heldout_syslog + train_fineweb_edu, 16 MB each, v19.9's GB zip at 8K and 4K pooled
    # (data/benchmarks/results/ngram_mix/table_P1.json); buckets (32, 16, 8, 4, 2, 1) x (<= 256, <= 2048, > 2048)
    1: [5333, 19843, 18517, 18517, 24418, 32199, 4334, 24418, 34505, 157, 12228, 24418, 1337, 6124, 12228, 292, 883, 3286],
}


def table(tid):
    """L16 [NB] of table id tid; id 0 is a development table read from $ILOGS_NMIX_TABLE (a ngram_mix_fit.py table JSON),
    never used by a version"""
    tid = int(tid)
    if tid == 0:
        import json, os
        return np.array(json.load(open(os.environ["ILOGS_NMIX_TABLE"]))["lam16"], np.int64)
    return np.array(TABLES[tid], np.int64)


def tbits(segment):
    """table bits per order: the segment length rounded up to a power of two (8K: 13, 4K: 12)"""
    return max(8, int(segment - 1).bit_length())


def pw_table():
    out = []
    for m in ORDERS:
        v = pow(HB, m, 1 << 64)  # HB^m wrapped to int64
        out.append(v - (1 << 64) if v >= 1 << 63 else v)
    return np.array(out, np.int64)


def bucket_np(oi, dist):
    """bucket of drafts with order index oi and distance dist (numpy arrays)"""
    return oi.astype(np.int64) * NDC + np.searchsorted(np.array(DCUT), dist, side="left")


if nb is not None:
    @nb.njit(cache=True, inline="always")
    def _slot(key, mask):
        x = key ^ ((key >> np.int64(33)) & np.int64(2147483647))
        x = x * np.int64(-49064778989728563)
        x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
        return x & mask

    @nb.njit(cache=True, inline="always")
    def _keyof(w, m):
        return w * np.int64(31) + np.int64(m)

    @nb.njit(cache=True)
    def _seg_drafts(y, a, b, tb, PW, ORD, dr, oi, dist, tab, H):
        """drafts of positions a .. b - 1 (one segment) into dr / oi / dist (-1: none); tab [NO, 2^tb] int16, H [b - a + 1]"""
        mask = np.int64((1 << tb) - 1)
        tab[:] = 0
        n = b - a
        H[0] = 0
        for i in range(n):
            Hi = H[i]
            # lookup (table holds inserts of positions < i)
            for o in range(NO):
                m = ORD[o]
                if m > i:
                    continue
                w = Hi - H[i - m] * PW[o]
                s = _slot(_keyof(w, m), mask)
                v = np.int64(tab[o, s]) - 1
                if v >= 0 and v >= m:
                    if H[v] - H[v - m] * PW[o] == w:
                        dr[a + i] = y[a + v]; oi[a + i] = o; dist[a + i] = i - v
                        break
            # insert position i
            for o in range(NO):
                m = ORD[o]
                if m > i:
                    continue
                w = Hi - H[i - m] * PW[o]
                s = _slot(_keyof(w, m), mask)
                tab[o, s] = np.int16(i + 1)
            H[i + 1] = Hi * np.int64(HB) + np.int64(y[a + i]) + np.int64(1)

    @nb.njit(cache=True, parallel=True)
    def _drafts(y, starts, tb, PW, ORD, maxlen):
        n = len(y)
        dr = np.full(n, -1, np.int64); oi = np.full(n, -1, np.int8); dist = np.zeros(n, np.int32)
        ns = len(starts) - 1
        for k in nb.prange(ns):
            tab = np.zeros((NO, 1 << tb), np.int16)
            H = np.zeros(maxlen + 1, np.int64)
            _seg_drafts(y, starts[k], starts[k + 1], tb, PW, ORD, dr, oi, dist, tab, H)
        return dr, oi, dist


if nb is not None:
    @nb.njit(cache=True, parallel=True, nogil=True)
    def _zip_rows(y, starts, marker, tb, PW, ORD, lam, maxlen):
        """zip_rows in one pass: per segment (rows starts[k] .. starts[k + 1], markers skipped) the drafts of its coded events,
        bucketed and weighted; marker rows and rows without a draft get (-1, 0)"""
        n = len(y)
        DR = np.full(n, -1, np.int64); LL = np.zeros(n, np.int64)
        mask = np.int64((1 << tb) - 1)
        for k in nb.prange(len(starts) - 1):
            a, b = starts[k], starts[k + 1]
            tab = np.zeros((NO, 1 << tb), np.int16)
            H = np.zeros(maxlen + 1, np.int64)
            yc = np.zeros(maxlen, np.int64)
            i = 0
            for r in range(a, b):
                if y[r] == marker:
                    continue
                Hi = H[i]
                for o in range(NO):
                    m = ORD[o]
                    if m > i:
                        continue
                    w = Hi - H[i - m] * PW[o]
                    sl = _slot(_keyof(w, m), mask)
                    v = np.int64(tab[o, sl]) - 1
                    if v >= 0 and v >= m:
                        if H[v] - H[v - m] * PW[o] == w:
                            dist = i - v
                            bk = o * NDC + (1 if dist > DCUT[0] else 0) + (1 if dist > DCUT[1] else 0)
                            DR[r] = yc[v]; LL[r] = lam[bk]
                            break
                for o in range(NO):
                    m = ORD[o]
                    if m > i:
                        continue
                    w = Hi - H[i - m] * PW[o]
                    tab[o, _slot(_keyof(w, m), mask)] = np.int16(i + 1)
                yc[i] = y[r]
                H[i + 1] = Hi * np.int64(HB) + y[r] + np.int64(1)
                i += 1
        return DR, LL


def drafts_np(segs, segment):
    """segs: list of int arrays (coded events per segment, markers excluded) -> (draft id int64 [-1 none], order index int8,
    distance int32), flat over the segments in order"""
    ln = np.array([len(s) for s in segs], np.int64)
    starts = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
    y = np.concatenate([np.asarray(s, np.int64) for s in segs]) if len(segs) else np.zeros(0, np.int64)
    if len(y) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int8), np.zeros(0, np.int32)
    return _drafts(y, starts, tbits(segment), pw_table(), np.array(ORDERS, np.int64), int(ln.max()))


def lam_rows(oi, dist, lam16):
    """L per position (0 where there is no draft)"""
    L = np.zeros(len(oi), np.int64)
    h = oi >= 0
    L[h] = np.asarray(lam16, np.int64)[bucket_np(oi[h], dist[h])]
    return L


def qm_np(A, j, d, L, Bq):
    """mixed quantized CDF value from A = ((P >> k) Bq) // Cs (int64 arrays; j <= 0 gives 0)"""
    A, j, d, L = (np.asarray(v, np.int64) for v in (A, j, d, L))
    L = np.where(d >= 0, L, 0)
    v = A - ((A * L) >> 16) + 2 * j + np.where(j > d, (np.int64(Bq) * L) >> 16, 0)
    return np.where(j <= 0, 0, v)


def mixed_bounds_np(lo, hi, x, d, L, Bq):
    """(lo', hi') of the coded column x from its plain (lo, hi) (int-v2 CDF): A(x) = lo - 2 x, A(x + 1) = hi - 2 (x + 1);
    x, d packed indices (d < 0: no draft)"""
    lo, hi, x = (np.asarray(v, np.int64) for v in (lo, hi, x))
    Alo = np.where(x <= 0, 0, lo - 2 * x)
    Ahi = hi - 2 * (x + 1)
    return qm_np(Alo, x, d, L, Bq), qm_np(Ahi, x + 1, d, L, Bq)


def zip_rows(segs, marker, segment, lam16):
    """zip side: per coded row of _zip_bounds' segments (markers included, marker rows get no draft) -> (draft id int64 [-1],
    L int64), flat in segment order"""
    ln = np.array([len(s) for s in segs], np.int64)
    if ln.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    y = np.concatenate([np.asarray(s, np.int64) for s in segs])
    if FAST_ZIP:
        st = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
        return _zip_rows(y, st, np.int64(-1 if marker is None else marker), tbits(segment), pw_table(), np.array(ORDERS, np.int64),
                         np.asarray(lam16, np.int64), int(ln.max()))
    sid = np.repeat(np.arange(len(segs)), ln)
    coded = y != marker if marker is not None else np.ones(len(y), bool)
    yc, sc = y[coded], sid[coded]
    cl = np.bincount(sc, minlength=len(segs))
    starts = np.concatenate([[0], np.cumsum(cl)]).astype(np.int64)
    dr, oi, dist = _drafts(yc, starts, tbits(segment), pw_table(), np.array(ORDERS, np.int64), int(max(cl.max(), 1)))
    L = lam_rows(oi, dist, lam16)
    DR = np.full(len(y), -1, np.int64); LL = np.zeros(len(y), np.int64)
    DR[coded] = dr; LL[coded] = L
    return DR, LL


# ------------------------------------------------------------ GPU kernels
try:
    import torch
    import triton
    import triton.language as tl
    HAVE_GPU = True
except ImportError:  # pragma: no cover
    HAVE_GPU = False

if HAVE_GPU:
    from ilogs.engine.intv2_coder import _counts

    @triton.jit
    def _qm(P, j, k, Cs, Bq, d, L):
        """the mixed quantized CDF value of the first j columns (draft column d, weight L / 2^16; L = 0: engine_intv2_coder._q)"""
        a = ((P >> k) * Bq) // Cs
        v = a - ((a * L) >> 16) + 2 * j + tl.where(j > d, (Bq * L) >> 16, 0)
        return tl.where(j <= 0, 0, v)

    @triton.jit
    def _bndm(LG, MX, TAB, PB, T, INV, OKT, PC, KQ, CS, LO, HI, DR, LM, V, NT, sl, nb, ninv, nokt, Bq,
              PACK: tl.constexpr, BLK: tl.constexpr, NBP: tl.constexpr, FMT: tl.constexpr = 0):
        """gate_fused._bnd with the mixture: per row r, draft column DR[r] (packed, -1 none) and weight LM[r]"""
        r = tl.program_id(0).to(tl.int64)
        b = tl.arange(0, NBP)
        pb = tl.load(PB + r * nb + b, mask=b < nb, other=0)
        inc = tl.cumsum(pb, 0)
        tl.store(PC + r * (nb + 1), tl.zeros((), tl.int64))
        tl.store(PC + r * (nb + 1) + 1 + b, inc, mask=b < nb)
        C = tl.sum(pb, 0)
        bl = tl.zeros((), tl.int64)
        for q in tl.static_range(63):
            bl += (C >= (1 << q)).to(tl.int64)
        k = tl.maximum(bl - 32, 0)
        Cs = C >> k
        tl.store(KQ + r, k)
        tl.store(CS + r, Cs)
        t0 = tl.load(T + r)
        if PACK:
            t = tl.load(INV + tl.minimum(tl.maximum(t0, 0), ninv - 1))
        else:
            t = t0
        j = (t // BLK) * BLK + tl.arange(0, BLK)
        mx = tl.load(MX + r)
        l = tl.load(LG + r * sl + j, mask=j < V, other=0)
        c = _counts(l, mx, j < V, TAB, NT, FMT, BLK)
        below = tl.sum(tl.where(j < t, c, 0), 0)
        at = tl.sum(tl.where(j == t, c, 0), 0)
        blk = t // BLK
        pm1 = tl.sum(tl.where(b == blk - 1, inc, 0), 0) + below
        d = tl.load(DR + r)
        L = tl.where(d >= 0, tl.load(LM + r), 0)
        lo = _qm(pm1, t, k, Cs, Bq, d, L)
        hi = _qm(pm1 + at, t + 1, k, Cs, Bq, d, L)
        if PACK:
            hi = tl.where(tl.load(OKT + tl.minimum(tl.maximum(t0, 0), nokt - 1)) != 0, hi, lo)
        tl.store(LO + r, lo)
        tl.store(HI + r, hi)

    @triton.jit
    def _decm(LG, ROWS, MX, TAB, PC, KQ, CS, W, P, COLS, TOK, LO, HI, DR, LM, V, NT, sl, nb, Bq,
              PACK: tl.constexpr, BLK: tl.constexpr, NBP: tl.constexpr, FMT: tl.constexpr = 0):
        """gate_fused._dec with the mixture (the logits row's DR / LM)"""
        i = tl.program_id(0).to(tl.int64)
        r = tl.load(ROWS + i).to(tl.int64)
        k = tl.load(KQ + r)
        Cs = tl.load(CS + r)
        d = tl.load(DR + r)
        L = tl.where(d >= 0, tl.load(LM + r), 0)
        w = tl.load(W + i).to(tl.float64)
        p = tl.load(P + i).to(tl.float64)
        b = tl.arange(0, NBP)
        pc = tl.load(PC + r * (nb + 1) + b, mask=b < nb, other=0)
        qb = _qm(pc, b.to(tl.int64) * BLK, k, Cs, Bq, d, L)
        kb = tl.sum(((tl.floor(qb.to(tl.float64) / 1073741824.0 * w) <= p) & (b < nb)).to(tl.int64), 0) - 1
        base = tl.load(PC + r * (nb + 1) + kb)
        a = tl.arange(0, BLK)
        jf = kb * BLK + a
        mx = tl.load(MX + r)
        l = tl.load(LG + r * sl + jf, mask=jf < V, other=0)
        c = _counts(l, mx, jf < V, TAB, NT, FMT, BLK)
        inner = tl.cumsum(c, 0)
        pf = base + inner - c
        ok = (jf < V) & (tl.floor(_qm(pf, tl.minimum(jf, V), k, Cs, Bq, d, L).to(tl.float64) / 1073741824.0 * w) <= p)
        off = tl.sum(ok.to(tl.int64), 0) - 1
        tok = kb * BLK + off
        pfo = tl.sum(tl.where(a == off, pf, 0), 0)
        ino = tl.sum(tl.where(a == off, inner, 0), 0)
        tl.store(LO + i, _qm(pfo, tok, k, Cs, Bq, d, L))
        tl.store(HI + i, _qm(base + ino, tok + 1, k, Cs, Bq, d, L))
        if PACK:
            tok = tl.load(COLS + tok)
        tl.store(TOK + i, tok)

    @triton.jit
    def _hslot(w, m, MASK):
        key = w * 31 + m
        x = key ^ ((key >> 33) & 2147483647)
        x = x * -49064778989728563
        x = x ^ ((x >> 33) & 2147483647)
        return x & MASK

    @triton.jit
    def _geth(HB_, idx, nbv, hv, u8):
        """prefix hash H[idx] per order lane: committed (idx <= nbv... < nbv from memory) or speculated (hv[idx - nbv])"""
        sp = idx >= nbv
        mem = tl.load(HB_ + tl.maximum(idx, 0), mask=~sp, other=0)
        spv = tl.sum(tl.where((u8[None, :] == (idx - nbv)[:, None]), hv[None, :], 0), 1)
        return tl.where(sp, spv, mem)

    @triton.jit
    def _ngrows(S, OK, NB, ST0, MKL, D, RSL, X, GOFF, GTOK, TABT, HS, IP, SS, PW, ORDV, LAMT, INV, OKT, ninv, DRO, LMO,
                TBS, HL, PACK: tl.constexpr, DM: tl.constexpr, NOP: tl.constexpr, NOR: tl.constexpr, NDCC: tl.constexpr):
        """unzip, one program per slot row: (1) a new stream in the slot clears its table; (2) inserts the events committed
        since the last step (prefix hashes HS, tables TABT); (3) per logits row of the slot, the draft of the position it
        predicts from the table plus the pending inserts of the speculated tokens before it (rows without one: DR -1, L 0)."""
        r = tl.program_id(0)
        s = tl.load(S + r)
        ok = tl.load(OK + r) != 0
        rs = tl.load(RSL + r).to(tl.int64)
        dd = tl.load(D + r).to(tl.int64)
        mkl = tl.load(MKL + r)
        off = tl.load(ST0 + r) - mkl
        n = dd + 1
        o = tl.arange(0, NOP)
        m = tl.load(ORDV + o).to(tl.int64)  # lanes past the orders hold 1 << 40 (never <= a position)
        pw = tl.load(PW + o)
        MASK = TBS - 1
        tb = TABT + rs * NOR * TBS
        hb = HS + rs * HL
        u8 = tl.arange(0, DM + 1)
        for j in tl.static_range(DM + 1):  # defaults
            if j < n:
                tl.store(DRO + off + j, -1)
                tl.store(LMO + off + j, 0)
        if s >= 0:
            if tl.load(SS + rs) != s:  # a new segment in this slot
                for a in range(0, NOR * TBS, 1024):
                    z = a + tl.arange(0, 1024)
                    tl.store(tb + z, tl.zeros([1024], tl.int16), mask=z < NOR * TBS)
                tl.store(hb, 0)
                tl.store(IP + rs, 0)
                tl.store(SS + rs, s)
                tl.debug_barrier()
            goff = tl.load(GOFF + s)
            nbv = tl.load(NB + r)
            ip = tl.load(IP + rs)
            Hi = tl.load(hb + ip)
            for i in range(ip, nbv):
                val = m <= i
                Hm = tl.load(hb + tl.maximum(i - m, 0), mask=val, other=0)
                cell = _hslot(Hi - Hm * pw, m, MASK)
                tl.store(tb + o * TBS + cell, (tl.zeros([NOP], tl.int64) + i + 1).to(tl.int16), mask=val)
                Hi = Hi * 1000003 + tl.load(GTOK + goff + i).to(tl.int64) + 1
                tl.store(hb + i + 1, Hi)
                tl.debug_barrier()
            tl.store(IP + rs, nbv)
            tl.debug_barrier()
            if ok:
                hv = tl.zeros([DM + 1], tl.int64) + tl.where(u8 == 0, Hi, 0)  # H[nbv + u]
                xv = tl.zeros([DM + 1], tl.int64)  # speculated token at nbv + u
                for j in tl.static_range(DM + 1):
                    t = j - mkl
                    if (j < n) & (t >= 0):
                        i = nbv + t
                        val = m <= i
                        Hc = tl.sum(tl.where(u8 == t, hv, 0), 0)
                        w = Hc - _geth(hb, i - m, nbv, hv, u8) * pw
                        cell = _hslot(w, m, MASK)
                        q = tl.load(tb + o * TBS + cell, mask=val, other=0).to(tl.int64) - 1
                        for u in tl.static_range(DM):
                            qq = nbv + u
                            vq = val & (u < t) & (m <= qq)
                            hq = tl.sum(tl.where(u8 == u, hv, 0), 0)
                            wq = hq - _geth(hb, qq - m, nbv, hv, u8) * pw
                            q = tl.where(vq & (_hslot(wq, m, MASK) == cell), qq, q)
                        vv = val & (q >= m)
                        qc = tl.where(vv, q, m)
                        wc = _geth(hb, qc, nbv, hv, u8) - _geth(hb, qc - m, nbv, hv, u8) * pw
                        hit = vv & (wc == w)
                        os_ = tl.min(tl.where(hit, o, NOP), 0)
                        if os_ < NOR:
                            qs = tl.sum(tl.where(o == os_, q, 0), 0)
                            if qs < nbv:
                                tk = tl.load(GTOK + goff + qs).to(tl.int64)
                            else:
                                tk = tl.sum(tl.where(u8 == qs - nbv, xv, 0), 0)
                            dist = i - qs
                            bk = os_ * NDCC + (dist > 256).to(tl.int32) + (dist > 2048).to(tl.int32)
                            L = tl.load(LAMT + bk)
                            if PACK:
                                okk = tl.load(OKT + tl.minimum(tl.maximum(tk, 0), ninv - 1)) != 0
                                dp = tl.load(INV + tl.minimum(tl.maximum(tk, 0), ninv - 1))
                            else:
                                okk = (tk >= 0) & (tk < ninv)
                                dp = tk
                            if okk & (L > 0):
                                tl.store(DRO + off + j, dp)
                                tl.store(LMO + off + j, L)
                        if j + 1 < n:  # this row's successor feeds the speculated token at nbv + t
                            xn = tl.load(X + off + j + 1)
                            hv = tl.where(u8 == t + 1, Hc * 1000003 + xn + 1, hv)
                            xv = tl.where(u8 == t, xn, xv)


    def zip_bounds(z, h, t, dr, lm):
        """zip_cdf.ZipCDF.bounds with the mixture: dr (packed draft per row, -1 none), lm (L per row)"""
        C2, e, R = z.C2, z.e, h.shape[0]
        lg, tm = e.head_logits(h, out=z.lg[:R], tmax=True)
        mx = tm.amax(-1).contiguous()
        C2._iblk[(R, z.nb)](lg, mx, e.exp_cdf32, z.pb, z.P, z.NT, lg.stride(0), z.nb, BLK=C2.BLOCK, FMT=0)
        pk = z.pk
        t = t.contiguous()
        _bndm[(R,)](lg, mx, e.exp_cdf32, z.pb, t, pk["inv"] if pk else t, z.okt if pk else t, z.pc, z.kq, z.cs, z.lo, z.hi,
                    dr.contiguous(), lm.contiguous(), z.P, z.NT, lg.stride(0), z.nb, pk["inv"].numel() if pk else 1,
                    pk["ok"].numel() if pk else 1, z.Bq, PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(z.nb), FMT=0)
        return z.lo[:R], z.hi[:R]

    def packed(e, ids, L):
        """token ids -> (packed column or -1, L with 0 where the id is outside the archive's vocabulary) on the GPU"""
        pk = getattr(e, "pk", None)
        has = ids >= 0
        if pk is None:
            okk = has & (ids < e.V)
            dp = ids
        else:
            ic = ids.clamp(0, pk["inv"].numel() - 1)
            okk = has & pk["ok"][ic]
            dp = pk["inv"][ic]
        okk = okk & (L > 0)
        return torch.where(okk, dp, torch.full_like(dp, -1)), torch.where(okk, L, torch.zeros_like(L))

    class Unzip:
        """per decode call: the slot tables, prefix hashes and the weight table; rows(...) fills per logits row DR / LM"""

        def __init__(self, c, lam16, Rmax):
            dev = "cuda"
            S1 = c.slots + 1
            self.tb = tbits(c.segment)
            self.TBS = 1 << self.tb
            self.HL = c.max_len + 2
            self.tab = torch.zeros(S1 * NO * self.TBS, dtype=torch.int16, device=dev)
            self.hs = torch.zeros(S1 * self.HL, dtype=torch.int64, device=dev)
            self.ip = torch.zeros(S1, dtype=torch.int64, device=dev)
            self.ss = torch.full((S1,), -1, dtype=torch.int64, device=dev)
            NOP = 8
            self.NOP = NOP
            self.pw = torch.zeros(NOP, dtype=torch.int64, device=dev); self.pw[:NO] = torch.from_numpy(pw_table()).to(dev)
            self.ordv = torch.full((NOP,), 1 << 40, dtype=torch.int64, device=dev); self.ordv[:NO] = torch.tensor(ORDERS, device=dev)
            self.lamt = torch.tensor(np.asarray(lam16, np.int64), device=dev)
            self.e = c.eng
            self.bufs = {}

        def buf(self, Rt):
            if Rt not in self.bufs:
                self.bufs[Rt] = (torch.full((Rt,), -1, dtype=torch.int64, device="cuda"), torch.zeros(Rt, dtype=torch.int64, device="cuda"))
            return self.bufs[Rt]

        def rows(self, R, Rt, s, ok, nb, st0, mkl, d, rsl, x, g, DM):
            dr, lm = self.buf(Rt)
            pk = getattr(self.e, "pk", None)
            inv = pk["inv"] if pk is not None else self.ip
            okt = pk["ok"].to(torch.int8) if pk is not None else self.ip
            if pk is not None:
                if getattr(self, "_okt_src", None) is not pk["ok"]:
                    self._okt_src, self._okt = pk["ok"], pk["ok"].to(torch.int8)
                okt = self._okt
            _ngrows[(R,)](s, ok, nb, st0, mkl, d, rsl, x, g.off, g.tok, self.tab, self.hs, self.ip, self.ss, self.pw, self.ordv,
                          self.lamt, inv, okt, inv.numel() if pk is not None else int(self.e.V), dr, lm, self.TBS, self.HL,
                          PACK=pk is not None, DM=DM, NOP=self.NOP, NOR=NO, NDCC=NDC, num_warps=1)
            return dr, lm

    def cdf_bounds(cdf, lg, t, dr, lm):
        """gate_fused.FusedCDF.bounds (no LG16) with the mixture"""
        C2, e = cdf.C2, cdf.e
        Rt, V = lg.shape
        tm = e.last_tmax if lg is e.last else None
        mx = (lg.amax(-1) if tm is None else tm.amax(-1)).contiguous()
        nb_ = -(-V // C2.BLOCK)
        pb = torch.empty(Rt, nb_, dtype=torch.int64, device=lg.device)
        C2._iblk[(Rt, nb_)](lg, mx, e.exp_cdf32, pb, V, e.exp_cdf32.numel(), lg.stride(0), nb_, BLK=C2.BLOCK, FMT=C2.CDF_FMT[0])
        if cdf.pc is None or cdf.pc.shape[1] != nb_ + 1:
            cdf.pc = torch.zeros(Rt, nb_ + 1, dtype=torch.int64, device=lg.device)
        pk = getattr(e, "pk", None)
        Bq = C2.TOTAL - 2 * getattr(e, "VL", e.V)
        _bndm[(Rt,)](lg, mx, e.exp_cdf32, pb, t, pk["inv"] if pk else t, cdf.okt if pk else t, cdf.pc, cdf.kq, cdf.cs, cdf.lo, cdf.hi,
                     dr, lm, V, e.exp_cdf32.numel(), lg.stride(0), nb_, pk["inv"].numel() if pk else 1, pk["ok"].numel() if pk else 1,
                     Bq, PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(nb_), FMT=C2.CDF_FMT[0])
        cdf.mx, cdf.nb, cdf.Bq, cdf.u16 = mx, nb_, Bq, {}
        return cdf.lo, cdf.hi

    def cdf_decode(cdf, lg, rows, w, p, dr, lm):
        C2, e = cdf.C2, cdf.e
        pk = getattr(e, "pk", None)
        _decm[(rows.shape[0],)](lg, rows, cdf.mx, e.exp_cdf32, cdf.pc, cdf.kq, cdf.cs, w, p, pk["cols"] if pk else rows, cdf.tok,
                                cdf.dlo, cdf.dhi, dr, lm, lg.shape[1], e.exp_cdf32.numel(), lg.stride(0), cdf.nb, cdf.Bq,
                                PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(cdf.nb + 1), FMT=C2.CDF_FMT[0])
        return cdf.tok, cdf.dlo, cdf.dhi


    def zip_prepare(c, segs, fz, zip_graph, dev):
        """engine_coder._zip_bounds: the rows' (packed draft, L) on the GPU, flat in the segments' row order"""
        import time as _t
        assert fz is not None and not getattr(c, "cdf_tile", False), "ngram-mix zips with the fused zip CDF (ILOGS_ZIP_FCDF=1)"
        t0 = _t.time()
        DR, LL = zip_rows(segs, c.marker, c.segment, c._nmix)
        out = packed(c.eng, torch.from_numpy(DR).to(dev), torch.from_numpy(LL).to(dev))
        st = c.stats.setdefault("nmix", dict(zip_draft_s=0.0, rows=0, drafts=0))
        st["zip_draft_s"] = round(st["zip_draft_s"] + _t.time() - t0, 3); st["rows"] += len(DR); st["drafts"] += int((LL > 0).sum())
        return out


    class ZipLazy:
        """zip_prepare overlapped with the GPU (ILOGS_NMIX_LAZY, same values): the segments in the order the zip calls first
        touch them, in batches of B, drafted by a worker thread (numba, GIL released) into pinned memory; ready(ci) waits for
        the batches call ci needs and scatters them into the flat GPU arrays (dr ids, L) before the call's bounds."""

        def __init__(self, c, segs, calls, dev, B=64):
            from concurrent.futures import ThreadPoolExecutor
            import time as _t
            self.c, self.dev, self.t0 = c, dev, _t.time()
            ln = np.array([len(x) for x in segs], np.int64)
            self.offs = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64)
            N = int(self.offs[-1])
            self.dr = torch.full((N,), -1, dtype=torch.int64, device=dev)
            self.ll = torch.zeros(N, dtype=torch.int64, device=dev)
            first = {}
            for ci, call in enumerate(calls):
                for k, _a, _t2 in call:
                    first.setdefault(k, ci)
            order = sorted((k for k in range(len(segs)) if ln[k]), key=lambda k: first.get(k, 1 << 60))
            self.batches = [order[i:i + B] for i in range(0, len(order), B)]
            self.need = {}  # call -> batches first needed there
            for b, ks in enumerate(self.batches):
                self.need.setdefault(min(first.get(k, 0) for k in ks), []).append(b)
            self.done = set()
            lam = np.asarray(c._nmix, np.int64)
            seg_len, marker = c.segment, c.marker
            self.ex = ThreadPoolExecutor(1)

            def run(ks):
                DR, LL = zip_rows([segs[k] for k in ks], marker, seg_len, lam)
                ix = np.concatenate([np.arange(self.offs[k], self.offs[k + 1]) for k in ks])
                return (torch.from_numpy(np.stack([ix, DR, LL])).pin_memory(),)
            self.fut = [self.ex.submit(run, ks) for ks in self.batches]
            self.wait_s, self.keep = 0.0, []

        def ready(self, ci):
            import time as _t
            for b in self.need.get(ci, ()):
                t = _t.time()
                (h,) = self.fut[b].result()
                self.wait_s += _t.time() - t
                g = h.to(self.dev, non_blocking=True)
                self.keep.append(h)
                dp, L = packed(self.c.eng, g[1], g[2])
                self.dr.index_copy_(0, g[0], dp); self.ll.index_copy_(0, g[0], L)
                self.fut[b] = None

        def rows(self, ix):
            return self.dr[ix], self.ll[ix]

        def close(self):
            import time as _t
            self.ex.shutdown(wait=True)
            self.keep = []
            st = self.c.stats.setdefault("nmix", dict(zip_draft_s=0.0, rows=0, drafts=0))
            st["zip_wait_s"] = round(st.get("zip_wait_s", 0.0) + self.wait_s, 3)
            st["rows"] += int(self.offs[-1])
