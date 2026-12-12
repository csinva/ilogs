"""Integer attention for ilogs-int-v2 (v11, E5; report 01b Sec. 10.2): the same integers on any tiling and any device.

P by polynomial (poly=(C1, C2, C3), proposed for int-v2): with dd = (m - s) >> SH = 64 e + f, P = min(y >> 3, 4095) >> e,
y = 32768 - f (C1 - f (C2 - f C3 / 64) / 64) / 64 (integer shifts), a cubic for 2^15 * 2^(-f / 64): integer multiplies and shifts
only, so the same on every device, and twice as fast as the table gather on the H100 (results/v11_int).

Formats (parameters until the int-v2 spec is frozen by the finetune session's E1 probes):
  q    int16 per query head, passed as two int8 halves q = QH * 128 + QL (QL in [0, 127], QH in [-128, 127]);
  K, V int8 [slots, L, KV heads, 128] (K stored divided by a per-dim power of two folded into q; not this kernel's concern);
  P    an exp table TAB (int32, values < 2^12) indexed by min((m - s) >> SH, NT - 1), m the row's largest visible score;
  out  round-half-away((PH.V * 64 + PL.V) * 2^OSH / l), l = sum of P, P = PH * 64 + PL (PH, PL in [0, 63]).
Every product runs on int8 tensor cores with int32 accumulation (exact while |sum| < 2^31: |QH.K| * 128 <= 127 * 128 * 128 *
128 < 2^31 per key; PH.V summed over 32k keys <= 63 * 127 * 32768 < 2^31), every other step is integer, so no order matters.
Two passes per (tile, KV head): pass 1 reads K, writes the int32 scores to a scratch buffer and keeps the row max; pass 2 reads
the scores and V. Visibility as _attn2 (window W plus NSINK sinks, or all keys when W = 0; ring caches via RING).
"""
import os
import torch
import triton
import triton.language as tl

# K4 score kernel (same integers): 0 = _k4_scores (v17), 1 = _k4_scores2 (K4 m as two int8 halves, two 128-channel dots),
# 2 = _k4_scores3 (four 32-channel dots, q groups loaded once). ILOGS_K4V="unzip,zip" (zip: RECOMP tiles; _isk_a: 0 or 1).
# Unzip tiles also tried: keys as the left MMA operand (s^T = K4 . q^T): 6.7 ms vs 5.5 (2); recomputed scores: 8.1 ms (k4_attn_bench.py)
# ILOGS_IATT_TMASK=1: _iattn loads only keys visible to some row of the tile (same integers; speed probe, off by default)
TMASK = int(os.environ.get("ILOGS_IATT_TMASK", "0"))
# 3 (default since 2026-12-11, v18.2): _iattn rounds o = acc / l with a float64 reciprocal per row + correction (same integers);
# exact while num < 2^52: p < 2^13 per key, l < N 2^13, num <= l 127 2^OSH (OSH 16) < 2^51 for N <= 32,768 keys. 0: int64 division
DIVM = int(os.environ.get("ILOGS_IATT_DIV", "3"))
K4V_DEC, K4V_ZIP = (int(v) for v in os.environ.get("ILOGS_K4V", "2,1").split(","))  # fastest per tile kind (k4_attn_bench.py)
# ILOGS_IATT_VKEY=1 (probe, off): _iattn pass 2 loads V only for keys whose P is nonzero for some row of the tile; a key with
# P = 0 on every row adds exactly 0 to PH.V and PL.V whatever its V, so the integers are unchanged. ILOGS_IATT_LOC_VKEY: _iattn_loc
VKEY = int(os.environ.get("ILOGS_IATT_VKEY", "0"))
# ILOGS_IATT_OREQ=1 (off; used by engine_intv3 at static a sites): _iattn / _iattn_loc write A8 = clamp(requant(o << ev, sa))
# int8 themselves (engine_intv3._oreq3's STATIC body on the same int32 o), so no int32 o buffer, no zero fill, no _oreq3 launch
OREQ = int(os.environ.get("ILOGS_IATT_OREQ", "1"))  # default on since 2026-12-11 (v18.7; A/B 2676820 zip GPU -2 to -2.7%, same bytes)


@triton.jit
def _oreq_store(o, A8, EV, SA, base, hq, d, valid, D: tl.constexpr):
    """o int64 [R, D] (the rounded quotient) -> the int32 store cast of the unfused path, << ev[channel], requant by SA, clamp, int8."""
    ev = tl.load(EV + hq[:, None] * D + d[None, :]).to(tl.int64)
    u = o.to(tl.int32).to(tl.int64) << ev
    sa = SA.to(tl.int64)
    r = tl.maximum(sa, 0)
    lf = tl.maximum(-sa, 0)
    half = tl.where(r > 0, tl.full((), 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    a8 = tl.minimum(tl.maximum(((u + half) >> r) << lf, -127), 127)
    tl.store(A8 + base, a8.to(tl.int8), mask=valid[:, None])
LOC_VKEY = int(os.environ.get("ILOGS_IATT_LOC_VKEY", "0"))
# ILOGS_IATT_LOC_AUX=1 (default on since 2026-12-11): _iattn_loc with a window tile of exactly W keys [start, start + W) and the 32-key side tile
# holding the QT - 1 overflow window keys start + W + i as well as the sinks (instead of next_power_of_2(W + QT - 1) = 2 W window
# keys): the same visible keys in another partition, so the same integer max and sums. data/benchmarks/fk_loc_bench.py
LOC_AUX = int(os.environ.get("ILOGS_IATT_LOC_AUX", "1"))  # default on since 2026-12-11 (v18.4; A/B 2676234 +7.5% steady, same bytes)


@triton.jit
def _k4_scores(QH, qbase, kb, ci, kmask, KMB, KEB, sc_p, BN: tl.constexpr, R: tl.constexpr):
    """ilogs-int-v4 K4 keys: s = (sum over 4 groups of 32 channels of m_g * (Q8_g . K4_g)) << E, per key (int32 exact).
    Packed cache (v17): byte j holds channel j (low nibble) and channel 64 + j (high), so bytes 0-31 give groups 0 and 2 and
    bytes 32-63 groups 1 and 3; the four m_g are the bytes of one int32 word per key, E one int8."""
    dg = tl.arange(0, 32)
    s = tl.zeros([R, BN], tl.int32)
    w = tl.load(KMB + ci * 8, mask=kmask, other=0)
    for blk in tl.static_range(2):
        b = tl.load(kb + ci[:, None] * sc_p + blk * 32 + dg[None, :], mask=kmask[:, None], other=0).to(tl.int32)
        lo = (((b & 15) ^ 8) - 8).to(tl.int8)
        hi = ((((b >> 4) & 15) ^ 8) - 8).to(tl.int8)
        qa = tl.load(QH + qbase[:, None] + blk * 32 + dg[None, :])
        qb = tl.load(QH + qbase[:, None] + (blk + 2) * 32 + dg[None, :])
        ma = (w >> (8 * blk)) & 255
        mb = (w >> (8 * (blk + 2))) & 255
        s += tl.dot(qa, tl.trans(lo), out_dtype=tl.int32) * ma[None, :]
        s += tl.dot(qb, tl.trans(hi), out_dtype=tl.int32) * mb[None, :]
    E = tl.load(KEB + ci * 8, mask=kmask, other=0).to(tl.int32)
    return s << E[None, :]


@triton.jit
def _k4_scores2(qh, kb, ci, kmask, KMB, KEB, sc_p, BN: tl.constexpr):
    """K4V = 1 (v17.5): the same scores as _k4_scores from the q tile already in registers: one 64-byte load per key,
    K4 * m_g per channel (|.| <= 1785) split as 64 A + B (A = floor(. / 64) in [-28, 27], B in [0, 63], both int8), then two
    int8 dots of 128 channels: s = ((Q8 . A) * 64 + Q8 . B) << E, the same integers (|Q8 . A| * 64 < 2^25)."""
    c = tl.arange(0, 64)
    b = tl.load(kb + ci[:, None] * sc_p + c[None, :], mask=kmask[:, None], other=0).to(tl.int8, bitcast=True)
    lo = (b << 4) >> 4  # int8 arithmetic shifts: the sign-extended nibbles
    hi = b >> 4
    k = tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (BN, 128))  # stored channels 0..63 (low), 64..127 (high)
    w = tl.load(KMB + ci * 8, mask=kmask, other=0)
    g = tl.arange(0, 128) // 32
    km = k.to(tl.int32) * ((w[:, None] >> (8 * g[None, :])) & 255)
    s = tl.dot(qh, tl.trans((km >> 6).to(tl.int8)), out_dtype=tl.int32) * 64 + tl.dot(qh, tl.trans((km & 63).to(tl.int8)), out_dtype=tl.int32)
    E = tl.load(KEB + ci * 8, mask=kmask, other=0).to(tl.int32)
    return s << E[None, :]


@triton.jit
def _k4_scores3(q0, q1, q2, q3, kb, ci, kmask, KMB, KEB, sc_p, BN: tl.constexpr):
    """K4V = 2 (v17.5): _k4_scores with the four 32-channel q groups loaded once per program (q0..q3 = channels 0-31, 32-63,
    64-95, 96-127) and the nibbles unpacked in int8 (no int32 round trip); the same integers."""
    dg = tl.arange(0, 32)
    w = tl.load(KMB + ci * 8, mask=kmask, other=0)
    b0 = tl.load(kb + ci[:, None] * sc_p + dg[None, :], mask=kmask[:, None], other=0).to(tl.int8, bitcast=True)
    b1 = tl.load(kb + ci[:, None] * sc_p + 32 + dg[None, :], mask=kmask[:, None], other=0).to(tl.int8, bitcast=True)
    s = tl.dot(q0, tl.trans((b0 << 4) >> 4), out_dtype=tl.int32) * (w & 255)[None, :]
    s += tl.dot(q1, tl.trans((b1 << 4) >> 4), out_dtype=tl.int32) * ((w >> 8) & 255)[None, :]
    s += tl.dot(q2, tl.trans(b0 >> 4), out_dtype=tl.int32) * ((w >> 16) & 255)[None, :]
    s += tl.dot(q3, tl.trans(b1 >> 4), out_dtype=tl.int32) * ((w >> 24) & 255)[None, :]
    E = tl.load(KEB + ci * 8, mask=kmask, other=0).to(tl.int32)
    return s << E[None, :]


@triton.jit
def _iattn(QH, QL, KC, VC, SC, TAB, O, T_SLOT, T_ROW, T_N, T_POS, W, SH, NT, OSH, sq_m, sq_h, sc_s, sc_p, sc_h, sk_s, sk_p, sk_h, so_m, so_h,
           LMAX, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, NSINK: tl.constexpr, RING=0,
           PROBE: tl.constexpr = 0, EXPM: tl.constexpr = 0, C1=0, C2=0, C3=0, RECOMP: tl.constexpr = 0, SKIP: tl.constexpr = 0, Q8: tl.constexpr = 0, QE=0, NHQ: tl.constexpr = 16, K4: tl.constexpr = 0, KM=0, KE=0, km_s=0, ke_s=0, BSKIP: tl.constexpr = 0, BMX=0, NBM=0, K4V: tl.constexpr = 0, TMASK: tl.constexpr = 0, DIVM: tl.constexpr = 0, VKEY: tl.constexpr = 0, OREQ: tl.constexpr = 0, EV=0, SA=0, HS: tl.constexpr = 0, HSEL=0, HWIN: tl.constexpr = 0, HW=0, V4: tl.constexpr = 0):
    # V4 = 1: timing mock-up only (data/benchmarks/v4_attn_mock.py; wrong integers): V packed two 4-bit values per byte, unpacked in pass 2
    # DIVM = 3 (ILOGS_IATT_DIV, default 3 since 2026-12-11): the rounding division by l as one float64 reciprocal per row and an integer
    # correction instead of an int64 division per element; the same integers while the numerator < 2^52 (decode: < 2^48)
    # TMASK = 1 (ILOGS_IATT_TMASK, off by default): loads (K, V, score scratch) only of keys some row of the tile can see (the
    # window [p0 - W + 1, end) and the NSINK sinks), not whole 64-key blocks; masked keys are hidden for every row, so p = 0 and
    # the integers are unchanged
    # BSKIP = 1 (zip, RECOMP): pass 1 keeps each row's largest visible score per key block in BMX; pass 2 skips the block (no K,
    # no dot, no exp, no V) when p of that score is 0 for every row: p never grows as the score falls, so all its p are 0 and the
    # integers are unchanged.
    # SKIP = 1 (v13): pass 2 skips the V load and both P.V dots of a key block whose P is 0 for every row (e >= 12 everywhere):
    # they would add exactly 0, so the integers are unchanged. RECOMP = 1: no score scratch, pass 2 recomputes the scores from K (same integers; for zip tiles, where the scratch of
    # R rows x keys outweighs a second read of K). PROBE (timing only, wrong results): 1 = no table gather, 2 = one dot in pass 1, 3 = no score scratch (pass 2 uses 0)
    t = tl.program_id(0)
    kh = tl.program_id(1)
    pgi = kh  # the program's index (scratch rows)
    if HS:  # head_windows: this launch covers the KV heads HSEL[...]
        kh = tl.load(HSEL + kh)
    if HWIN:  # head_windows: one launch, each KV head's own window HW[kh] (<= the layer's W: same ring, same blocks)
        W = tl.load(HW + kh)
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    qoff = (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :]
    qh = tl.load(QH + qoff, mask=valid[:, None], other=0)
    if Q8:  # ilogs-int-v3 int8 q: one dot, the row's scores shifted by SH - e (e its power-of-two step)
        ql = qh
        esh = SH + 8 * K4 - tl.load(QE + (row0 + qi) * NHQ + hq, mask=valid, other=0)
        qbase = tl.where(valid, (row0 + qi) * sq_m + hq * sq_h, 0)
        kmb = KM + slot * km_s + kh
        keb = KE + slot * ke_s + kh
        if K4V == 2:
            dg = tl.arange(0, 32)
            q0 = tl.load(QH + qbase[:, None] + dg[None, :])
            q1 = tl.load(QH + qbase[:, None] + 32 + dg[None, :])
            q2 = tl.load(QH + qbase[:, None] + 64 + dg[None, :])
            q3 = tl.load(QH + qbase[:, None] + 96 + dg[None, :])
    else:
        ql = tl.load(QL + qoff, mask=valid[:, None], other=0)
        esh = tl.zeros([R], tl.int32) + SH
    end = p0 + n
    first = 1
    if W > 0:
        first = tl.maximum((p0 - W + 1) // BN, 1)
    kb = KC + slot * sk_s + kh * sk_h  # K strides (packed K4 differs from V)
    vb = VC + slot * sc_s + kh * sc_h
    nblk = tl.cdiv(end, BN)
    sbase = SC + ((t * tl.num_programs(1) + pgi) * R + r)[:, None] * LMAX  # scratch scores [R, LMAX] of this program
    m = tl.full([R], -2147483647, tl.int32)
    for j in range(0, nblk - first + 1):  # pass 1: scores and row max
        blk = tl.where(j == 0, 0, first + j - 1)
        kp = blk * BN + tl.arange(0, BN)
        kin = kp < end
        if TMASK:
            kin = kin & ((W == 0) | (kp >= p0 - W + 1) | (kp < NSINK))
        ci = kp
        if RING > 0:
            ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
        k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=(kin & (K4 == 0))[:, None], other=0)
        if K4:
            if K4V == 1:
                s = _k4_scores2(qh, kb, ci, kin, kmb, keb, sk_p, BN)
            elif K4V == 2:
                s = _k4_scores3(q0, q1, q2, q3, kb, ci, kin, kmb, keb, sk_p, BN)
            else:
                s = _k4_scores(QH, qbase, kb, ci, kin, kmb, keb, sk_p, BN, R)
        elif Q8:
            s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
        elif PROBE == 2:
            s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32) * 128
        else:
            s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32) * 128 + tl.dot(ql, tl.trans(k), out_dtype=tl.int32)
        vis = kp[None, :] <= qpos[:, None]
        if W > 0:
            vis = vis & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK))
        s = tl.where(vis, s, -2147483647)
        m = tl.maximum(m, tl.max(s, 1))
        if BSKIP:
            tl.store(BMX + ((t * tl.num_programs(1) + pgi) * R + r) * NBM + j, tl.where(valid, tl.max(s, 1), -2147483647))
        if PROBE != 3 and RECOMP == 0:
            if TMASK:
                tl.store(sbase + (j * BN + tl.arange(0, BN))[None, :], s, mask=valid[:, None] & kin[None, :])
            else:
                tl.store(sbase + (j * BN + tl.arange(0, BN))[None, :], s, mask=valid[:, None])  # only rows with a query
    l = tl.zeros([R], tl.int32)
    ah = tl.zeros([R, D], tl.int32)
    al = tl.zeros([R, D], tl.int32)
    for j in range(0, nblk - first + 1):  # pass 2: table exp, P.V
        blk = tl.where(j == 0, 0, first + j - 1)
        keep = 1
        if BSKIP:
            bx = tl.load(BMX + ((t * tl.num_programs(1) + pgi) * R + r) * NBM + j)
            bh = bx == -2147483647
            bxd = m - tl.where(bh, m, bx)
            if Q8:
                bdd = tl.where(esh >= 0, bxd >> tl.maximum(esh, 0), bxd << tl.maximum(-esh, 0))
            else:
                bdd = bxd >> SH
            if EXPM == 1:
                be = bdd >> 6
                bf = bdd & 63
                by = 32768 - ((bf * (C1 - ((bf * (C2 - ((bf * C3) >> 6))) >> 6))) >> 6)
                bp = tl.minimum(by >> 3, 4095) >> tl.minimum(be, 31)
            else:
                bp = tl.load(TAB + tl.minimum(bdd, NT - 1))
            bp = tl.where(bh, 0, bp)
            keep = tl.max(bp, 0) > 0
        if keep:
            kp = blk * BN + tl.arange(0, BN)
            kin = kp < end
            if TMASK:
                kin = kin & ((W == 0) | (kp >= p0 - W + 1) | (kp < NSINK))
            ci = kp
            if RING > 0:
                ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
            if PROBE == 3:
                s = tl.zeros([R, BN], tl.int32) + m[:, None]
            elif RECOMP == 1:
                k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=(kin & (K4 == 0))[:, None], other=0)
                if K4:
                    if K4V == 1:
                        s = _k4_scores2(qh, kb, ci, kin, kmb, keb, sk_p, BN)
                    elif K4V == 2:
                        s = _k4_scores3(q0, q1, q2, q3, kb, ci, kin, kmb, keb, sk_p, BN)
                    else:
                        s = _k4_scores(QH, qbase, kb, ci, kin, kmb, keb, sk_p, BN, R)
                elif Q8:
                    s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
                else:
                    s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32) * 128 + tl.dot(ql, tl.trans(k), out_dtype=tl.int32)
                vis = kp[None, :] <= qpos[:, None]
                if W > 0:
                    vis = vis & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK))
                s = tl.where(vis & valid[:, None], s, -2147483647)
            else:
                if TMASK:
                    s = tl.load(sbase + (j * BN + tl.arange(0, BN))[None, :], mask=valid[:, None] & kin[None, :], other=-2147483647)
                else:
                    s = tl.load(sbase + (j * BN + tl.arange(0, BN))[None, :], mask=valid[:, None], other=-2147483647)
            hid = s == -2147483647
            xd = m[:, None] - tl.where(hid, m[:, None], s)  # masked keys: no overflow, index 0, p forced to 0 below
            if Q8:
                dd = tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])
            else:
                dd = xd >> SH
            if PROBE == 1:
                p = 4095 - tl.minimum(dd, 4095)
            elif EXPM == 1:  # base 2: dd = 64 e + f; p = floor(2^15 * 2^(-f/64)) >> (e + 3), cubic in integer arithmetic
                e = dd >> 6
                f = dd & 63
                y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
                p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
            else:
                p = tl.load(TAB + tl.minimum(dd, NT - 1))
            p = tl.where(hid, 0, p)
            l += tl.sum(p, 1)
            if SKIP == 1:
                if tl.max(tl.max(p, 1), 0) > 0:
                    v = tl.load(vb + ci[:, None] * sc_p + d[None, :], mask=kin[:, None], other=0)
                    ah = tl.dot((p >> 6).to(tl.int8), v, ah, out_dtype=tl.int32)
                    al = tl.dot((p & 63).to(tl.int8), v, al, out_dtype=tl.int32)
            else:
                vin = kin
                if VKEY:
                    vin = kin & (tl.max(p, 0) > 0)
                if V4:  # mock-up: byte d // 2 holds channels d and d + 1 (low, high nibble), sign-extended
                    vpk = tl.load(vb + ci[:, None] * sc_p + (d // 2)[None, :], mask=vin[:, None], other=0)
                    v = tl.where((d % 2 == 0)[None, :], (vpk << 4) >> 4, vpk >> 4).to(tl.int8)
                else:
                    v = tl.load(vb + ci[:, None] * sc_p + d[None, :], mask=vin[:, None], other=0)
                ph = (p >> 6).to(tl.int8)
                pl = (p & 63).to(tl.int8)
                ah = tl.dot(ph, v, ah, out_dtype=tl.int32)
                al = tl.dot(pl, v, al, out_dtype=tl.int32)
    acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
    l64 = tl.maximum(l, 1).to(tl.int64)[:, None]
    mag = tl.where(acc < 0, -acc, acc)
    if DIVM == 3:
        num = mag + l64 // 2
        lf = tl.maximum(l, 1).to(tl.float64)
        q = tl.floor(num.to(tl.float64) * (1.0 / lf)[:, None]).to(tl.int64)
        rr = num - q * l64
        q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
    else:
        q = (mag + l64 // 2) // l64
    o = tl.where(acc < 0, -q, q)
    if OREQ:
        _oreq_store(o, O, EV, SA, (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], hq, d, valid, D)
    else:
        tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.int32), mask=valid[:, None])


def iattn(qh, ql, kc, vc, tiles, tab, sh, osh, G, qt, W=0, nsink=4, ring=0, BN=64, scratch=None, warps=4, stages=3, probe=0, poly=None, recomp=0, skip=0, qe=None, km=None, ke=None, bskip=0, oreq=None, heads=None, hw=None, out=None, v4=0):
    """qe int32 [M, NH] (ilogs-int-v3 int8 q): qh is the int8 q, ql unused, scores shifted by sh - qe per row."""
    """qh, ql int8 [M, NH, D]; kc, vc int8 [slots, L, NKV, D]; tab int32 [NT]; -> int32 [M, NH * D]."""
    if LOC and W > 0 and W + (LOC_ZIP_QS if recomp and LOC_ZIP_QS else qt) - 1 <= 256 and qe is not None and km is None and poly is not None and (not recomp or LOC_ZIP) and probe == 0 and BN == 64 and hw is None:
        return iattn_loc(qh, kc, vc, tiles, sh, osh, G, qt, W, nsink, ring, poly, qe, BN=BN, oreq=oreq, warps=LOC_ZIP_WARPS if recomp else None,
                         qs=LOC_ZIP_QS if recomp else None,
                         heads=heads, out=out)
    T, NKV, D = tiles.shape[1], vc.shape[2], vc.shape[3]  # K4 packs K to D / 2 bytes
    L = kc.shape[1]
    LMAX = triton.cdiv(L, BN) * BN
    R = qt * G
    sc = (torch.empty(T * NKV * R * LMAX if not recomp else 1, dtype=torch.int32, device=qh.device)) if scratch is None else scratch
    bmx = torch.empty(T * NKV * R * (LMAX // BN) if bskip else 1, dtype=torch.int32, device=qh.device)
    # oreq = (a8 int8 [M, NH * D], ev int32 [NH * D], sa): the kernel writes a8 for every row of the tiles (they must cover all rows)
    # head_windows: heads (int32 tensor) = the KV heads of this launch, o shared (out); hw (int32 [NKV]) = a window per KV head
    o = out if out is not None else torch.zeros(qh.shape[0], qh.shape[1] * D, dtype=torch.int32, device=qh.device) if oreq is None else oreq[0]
    assert km is None or (heads is None and hw is None)
    _iattn[(T, NKV if heads is None else heads.numel())](qh, ql, kc, vc, sc, tab, o, tiles[0], tiles[1], tiles[2], tiles[3], W, sh, tab.numel(), osh,
                     qh.stride(0), qh.stride(1), vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), o.stride(0), D, LMAX,
                     G=G, QT=qt, D=D, BN=BN, NSINK=nsink, RING=ring, num_warps=warps, num_stages=stages, PROBE=probe,
                     EXPM=0 if poly is None else 1, C1=0 if poly is None else poly[0], C2=0 if poly is None else poly[1], C3=0 if poly is None else poly[2], RECOMP=int(recomp), SKIP=int(skip), Q8=int(qe is not None), QE=qe if qe is not None else qh, NHQ=qh.shape[1],
                     K4=int(km is not None), KM=km if km is not None else qh, KE=ke if ke is not None else qh,
                     km_s=km.stride(0) if km is not None else 0, ke_s=ke.stride(0) if ke is not None else 0,
                     BSKIP=int(bool(bskip)), BMX=bmx, NBM=LMAX // BN, K4V=K4V_ZIP if recomp else K4V_DEC, TMASK=TMASK, DIVM=DIVM, VKEY=VKEY,
                     OREQ=int(oreq is not None), EV=oreq[1] if oreq is not None else qh, SA=oreq[2] if oreq is not None else 0,
                     HS=int(heads is not None), HSEL=heads if heads is not None else qh, HWIN=int(hw is not None), HW=hw if hw is not None else qh, V4=int(v4))
    return o



# ------------------------------------------------------------ one-pass local layers (ILOGS_IATT_LOC, default on since 2026-12-11)
# A decode tile of a windowed layer sees at most W + QT - 1 window keys plus NSINK sinks, so the whole visible set fits one
# register tile: _iattn_loc loads the window keys [max(p0 - W + 1, 0), end) as one tile of KB keys and the sinks below it as
# a 32-key tile, keeps the int32 scores in registers (no scratch, no second pass over blocks) and forms the same integer P,
# l, PH.V and PL.V as _iattn (Q8 int-v3 q, polynomial P, int8 K and V, ring caches): integer sums do not depend on order.
LOC = int(os.environ.get("ILOGS_IATT_LOC", "1"))  # default on since 2026-12-11 (v18.2): one-pass kernel for windows with W + 7 <= 256 (same integers); 0: _iattn
# ILOGS_IATT_LOC_ZIP=1 (off): zip tiles (recomp, 64 queries) of windows with W + 63 <= 256 also run _iattn_loc (one pass over
# next_power_of_2(W + 63) keys + the sink tile) instead of the two-pass _iattn; ILOGS_IATT_LOC_ZIP_WARPS its warps
LOC_ZIP = int(os.environ.get("ILOGS_IATT_LOC_ZIP", "1"))
LOC_ZIP_WARPS = int(os.environ.get("ILOGS_IATT_LOC_ZIP_WARPS", "4"))
LOC_ZIP_QS = int(os.environ.get("ILOGS_IATT_LOC_ZIP_QS", "8"))  # with LOC_ZIP: queries per program within a zip tile (0 = the tile's qt; same integers)
LOC_MERGE = int(os.environ.get("ILOGS_IATT_LOC_MERGE", "1"))  # _iattn_loc: one tile when W + QT - 1 + NSINK fits it (no current power-of-two window does)
LOC_WARPS = int(os.environ.get("ILOGS_IATT_LOC_WARPS", "4"))
LOC_HPP = int(os.environ.get("ILOGS_IATT_LOC_HPP", "1"))  # _iattn_loc KV heads per program
LOC_DIV = int(os.environ.get("ILOGS_IATT_LOC_DIV", "3"))  # _iattn_loc rounding division: 0 int64, 1 float64 quotient, 3 float64 reciprocal (all the same integers)
# ILOGS_IATT_LOC_PVF16=1 (off): _iattn_loc (MERGE) / _iattn_loc_t form PH.V and PL.V with fp16 MMAs (fp32 accumulate) in place of
# int8 ones, so V is loaded in its natural [keys, D] layout (fp16 operands transpose through ldmatrix; int8 ones need K-major V).
# Exact: v in [-128, 127], p >> 6 and p & 63 in [0, 63] are exact fp16 values, every product and partial sum is an integer of
# magnitude <= 256 keys x 63 x 128 < 2^21, below fp32's 2^24, so the fp32 result is the int32 one (checked in loc_pv_bench.py).
LOC_PVF = int(os.environ.get("ILOGS_IATT_LOC_PVF16", "0"))
LOC_NOV = int(os.environ.get("ILOGS_IATT_LOC_NOV", "0"))  # timing probe (data/benchmarks/fable_probes.py): 1 = no V loads in _iattn_loc / _iattn_loc_t (WRONG integers)


@triton.jit
def _iattn_loc(QH, KC, VC, O, QE, T_SLOT, T_ROW, T_N, T_POS, W, SH, OSH, C1, C2, C3, sq_m, sq_h, sv_s, sv_p, sv_h, sk_s, sk_p, sk_h,
               so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, KB: tl.constexpr, NSINK: tl.constexpr, NHQ: tl.constexpr,
               BN: tl.constexpr, RING=0, DIVM: tl.constexpr = 1, HPP: tl.constexpr = 1, VKEY: tl.constexpr = 0, AUX: tl.constexpr = 0, OREQ: tl.constexpr = 0, EV=0, SA=0,
               HS: tl.constexpr = 0, HSEL=0, MERGE: tl.constexpr = 0, NMIN: tl.constexpr = 0, NSUB: tl.constexpr = 1, NOV: tl.constexpr = 0, PVF: tl.constexpr = 0):
    # HPP: KV heads per program (a static loop over them); NMIN > 0: tiles of fewer rows are left to _iattn_loc_t (ILOGS_IATT_LOC_T8)
    # DIVM 0: int64 division; 1: float64 quotient with one integer correction (exact: |numerator| < 2^53 here); 2: no division (timing probe, wrong);
    # 3: float64 reciprocal per row + correction (exact)
    # NSUB > 1 (zip, ILOGS_IATT_LOC_ZIP_QS): program (t NSUB + j) takes queries j QT .. j QT + QT - 1 of tile t (tiles of NSUB QT
    # queries): a row's visible keys and integers do not depend on the tile it sits in
    t = tl.program_id(0) // NSUB
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    if NSUB > 1:
        j_ = tl.program_id(0) % NSUB
        n = tl.minimum(n - j_ * QT, QT)
        if n <= 0:
            return
        row0 += j_ * QT
        p0 += j_ * QT
    if NMIN > 0:
        if n < NMIN:
            return
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    for hh in tl.static_range(HPP):
        kh = tl.program_id(1) * HPP + hh
        if HS:  # head_windows: this launch covers the KV heads HSEL[...] (one window per launch)
            kh = tl.load(HSEL + kh)
        hq = kh * G + r % G
        valid = qi < n
        qpos = p0 + qi
        d = tl.arange(0, D)
        qh = tl.load(QH + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0)
        esh = SH - tl.load(QE + (row0 + qi) * NHQ + hq, mask=valid, other=0)
        end = p0 + n
        start = tl.maximum(p0 - W + 1, 0)
        kb = KC + slot * sk_s + kh * sk_h
        vb = VC + slot * sv_s + kh * sv_h
        # window tile: keys start .. start + KB - 1 (those < end loaded)
        kp = start + tl.arange(0, KB)
        kin = kp < end
        ci = kp
        if RING > 0:
            ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
        if MERGE == 0:
            k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)
        if MERGE:  # the sinks ride in the last NSINK columns of the window tile (W + QT - 1 + NSINK <= KB): no sink tile
            iss = tl.arange(0, KB) >= KB - NSINK
            ks_ = tl.arange(0, KB) - (KB - NSINK)
            kp = tl.where(iss, ks_, start + tl.arange(0, KB))
            kin = tl.where(iss, ks_ < start, kp < end)
            ci = kp
            if RING > 0:
                ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
            k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)
            v = tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None] & (NOV == 0), other=0)
            s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
            vis = kin[None, :] & (kp[None, :] <= qpos[:, None]) & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK)) & valid[:, None]
            s = tl.where(vis, s, -2147483647)
            m = tl.max(s, 1)
            hid = s == -2147483647
            xd = m[:, None] - tl.where(hid, m[:, None], s)
            dd = tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])
            e = dd >> 6
            f = dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
            p = tl.where(hid, 0, p)
            l = tl.sum(p, 1)
            if PVF:
                vf = v.to(tl.float16)
                ah = tl.dot((p >> 6).to(tl.float16), vf, out_dtype=tl.float32).to(tl.int32)
                al = tl.dot((p & 63).to(tl.float16), vf, out_dtype=tl.float32).to(tl.int32)
            else:
                ah = tl.dot((p >> 6).to(tl.int8), v, out_dtype=tl.int32)
                al = tl.dot((p & 63).to(tl.int8), v, out_dtype=tl.int32)
        else:
            # sink tile: sink keys below the window tile
            ks = tl.arange(0, 32)  # int8 dots need K >= 32
            sin = (ks < NSINK) & (ks < start)
            cs = ks
            if AUX:  # side tile: columns 0 .. QT - 2 the window keys start + KB + i (KB = W), then the sinks below the window
                sk = ks - (QT - 1)
                ks = tl.where(sk < 0, start + KB + ks, sk)
                sin = tl.where(sk < 0, ks < end, (sk < NSINK) & (sk < start))
                cs = ks
                if RING > 0:
                    cs = tl.where(ks < BN, ks, BN + (tl.maximum(ks - BN, 0) % RING))
            k0 = tl.load(kb + cs[:, None] * sk_p + d[None, :], mask=sin[:, None], other=0)
            if VKEY == 0:
                v = tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None], other=0)
                v0 = tl.load(vb + cs[:, None] * sv_p + d[None, :], mask=sin[:, None], other=0)
            s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
            vis = (kp[None, :] <= qpos[:, None]) & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK)) & valid[:, None]
            s = tl.where(vis, s, -2147483647)
            s0 = tl.dot(qh, tl.trans(k0), out_dtype=tl.int32)
            vis0 = sin[None, :] & (ks[None, :] <= qpos[:, None]) & valid[:, None]
            if AUX:  # the overflow keys obey the window rule (the sinks pass it by ks < NSINK)
                vis0 = vis0 & ((ks[None, :] >= qpos[:, None] - W + 1) | (ks[None, :] < NSINK))
            s0 = tl.where(vis0, s0, -2147483647)
            m = tl.maximum(tl.max(s, 1), tl.max(s0, 1))
            # window P
            hid = s == -2147483647
            xd = m[:, None] - tl.where(hid, m[:, None], s)
            dd = tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])
            e = dd >> 6
            f = dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
            p = tl.where(hid, 0, p)
            # sink P
            hid0 = s0 == -2147483647
            xd0 = m[:, None] - tl.where(hid0, m[:, None], s0)
            dd0 = tl.where(esh[:, None] >= 0, xd0 >> tl.maximum(esh, 0)[:, None], xd0 << tl.maximum(-esh, 0)[:, None])
            e0 = dd0 >> 6
            f0 = dd0 & 63
            y0 = 32768 - ((f0 * (C1 - ((f0 * (C2 - ((f0 * C3) >> 6))) >> 6))) >> 6)
            ps = tl.minimum(y0 >> 3, 4095) >> tl.minimum(e0, 31)
            ps = tl.where(hid0, 0, ps)
            l = tl.sum(p, 1) + tl.sum(ps, 1)
            if VKEY:  # V only for keys with a nonzero P on some row (the others add exactly 0)
                v = tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=(kin & (tl.max(p, 0) > 0))[:, None], other=0)
                v0 = tl.load(vb + cs[:, None] * sv_p + d[None, :], mask=(sin & (tl.max(ps, 0) > 0))[:, None], other=0)
            ah = tl.dot((p >> 6).to(tl.int8), v, out_dtype=tl.int32)
            ah = tl.dot((ps >> 6).to(tl.int8), v0, ah, out_dtype=tl.int32)
            al = tl.dot((p & 63).to(tl.int8), v, out_dtype=tl.int32)
            al = tl.dot((ps & 63).to(tl.int8), v0, al, out_dtype=tl.int32)
        acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
        l64 = tl.maximum(l, 1).to(tl.int64)[:, None]
        mag = tl.where(acc < 0, -acc, acc)
        num = mag + l64 // 2
        if DIVM == 0:
            q = num // l64
        elif DIVM == 1:
            q = tl.floor(num.to(tl.float64) / l64.to(tl.float64)).to(tl.int64)
            q = tl.where(q * l64 > num, q - 1, q)
        elif DIVM == 3:  # one float64 reciprocal per row, then an integer correction: exact while num < 2^52 (decode: < 2^48)
            lf = tl.maximum(l, 1).to(tl.float64)
            q = tl.floor(num.to(tl.float64) * (1.0 / lf)[:, None]).to(tl.int64)
            rr = num - q * l64
            q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
        else:
            q = num >> 8
        o = tl.where(acc < 0, -q, q)
        if OREQ:
            _oreq_store(o, O, EV, SA, (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], hq, d, valid, D)
        else:
            tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.int32), mask=valid[:, None])


# ILOGS_IATT_LOC_T8=1 (off): decode tiles of at most LOC_TN rows (the gate gives most slots one row a step) run _iattn_loc_t, the merged
# window tile with the keys as the left MMA operand and RT = next_power_of_2(LOC_TN G) >= 8 query-head columns (16 in _iattn_loc), so
# half the score / P / rounding work and registers; _iattn_loc (NMIN) takes the larger tiles. Same visible keys, same integers.
LOC_T8 = int(os.environ.get("ILOGS_IATT_LOC_T8", "1"))
LOC_TN = int(os.environ.get("ILOGS_IATT_LOC_TN", "4"))
LOC_TW = int(os.environ.get("ILOGS_IATT_LOC_TW", "2"))
LOC_TVT = int(os.environ.get("ILOGS_IATT_LOC_TVT", "0"))  # _iattn_loc_t loads V as [KB, D] and transposes it (probe)
LOC_TKB = int(os.environ.get("ILOGS_IATT_LOC_TKB", "128"))  # only window tiles of at most this many keys (KB 256 runs slower; loc_t8_bench.py)


@triton.jit
def _iattn_loc_t(QH, KC, VC, O, QE, T_SLOT, T_ROW, T_N, T_POS, W, SH, OSH, C1, C2, C3, sq_m, sq_h, sv_s, sv_p, sv_h, sk_s, sk_p, sk_h,
                 so_m, so_h, G: tl.constexpr, NMAX: tl.constexpr, RT: tl.constexpr, D: tl.constexpr, KB: tl.constexpr, NSINK: tl.constexpr,
                 NHQ: tl.constexpr, BN: tl.constexpr, RING=0, OREQ: tl.constexpr = 0, EV=0, SA=0, HS: tl.constexpr = 0, HSEL=0, VT: tl.constexpr = 0,
                 NOV: tl.constexpr = 0, PVF: tl.constexpr = 0):
    """_iattn_loc's MERGE path (W + QT - 1 + NSINK <= KB) for tiles of n <= NMAX rows, transposed: s^T = K . q^T [KB, RT],
    PH.V^T = V^T . P^T [D, RT]. Column c is query row c // G, query head kh G + c % G (columns past n G are masked)."""
    t = tl.program_id(0)
    n = tl.load(T_N + t)
    if n > NMAX:
        return
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    p0 = tl.load(T_POS + t)
    c = tl.arange(0, RT)
    qi = c // G
    kh = tl.program_id(1)
    if HS:
        kh = tl.load(HSEL + kh)
    hq = kh * G + c % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    qt_ = tl.load(QH + (row0 + qi)[None, :] * sq_m + hq[None, :] * sq_h + d[:, None], mask=valid[None, :], other=0)  # [D, RT]
    esh = SH - tl.load(QE + (row0 + qi) * NHQ + hq, mask=valid, other=0)
    end = p0 + n
    start = tl.maximum(p0 - W + 1, 0)
    kb = KC + slot * sk_s + kh * sk_h
    vb = VC + slot * sv_s + kh * sv_h
    j = tl.arange(0, KB)
    iss = j >= KB - NSINK
    ks_ = j - (KB - NSINK)
    kp = tl.where(iss, ks_, start + j)
    kin = tl.where(iss, ks_ < start, kp < end)
    ci = kp
    if RING > 0:
        ci = tl.where(kp < BN, kp, BN + (tl.maximum(kp - BN, 0) % RING))
    k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=kin[:, None], other=0)  # [KB, D]
    if PVF:  # ILOGS_IATT_LOC_PVF16: V in its natural [KB, D] layout, fp16
        vt = tl.trans(tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None] & (NOV == 0), other=0).to(tl.float16))
    elif VT:  # V as loaded [KB, D], transposed for the MMA
        vt = tl.trans(tl.load(vb + ci[:, None] * sv_p + d[None, :], mask=kin[:, None], other=0))
    else:
        vt = tl.load(vb + ci[None, :] * sv_p + d[:, None], mask=kin[None, :] & (NOV == 0), other=0)  # [D, KB]
    s = tl.dot(k, qt_, out_dtype=tl.int32)  # [KB, RT]
    vis = kin[:, None] & (kp[:, None] <= qpos[None, :]) & ((kp[:, None] >= qpos[None, :] - W + 1) | (kp[:, None] < NSINK)) & valid[None, :]
    s = tl.where(vis, s, -2147483647)
    m = tl.max(s, 0)
    hid = s == -2147483647
    xd = m[None, :] - tl.where(hid, m[None, :], s)
    dd = tl.where(esh[None, :] >= 0, xd >> tl.maximum(esh, 0)[None, :], xd << tl.maximum(-esh, 0)[None, :])
    e = dd >> 6
    f = dd & 63
    y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
    p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
    p = tl.where(hid, 0, p)
    l = tl.sum(p, 0)
    if PVF:
        ah = tl.dot(vt, (p >> 6).to(tl.float16), out_dtype=tl.float32).to(tl.int32)  # [D, RT]
        al = tl.dot(vt, (p & 63).to(tl.float16), out_dtype=tl.float32).to(tl.int32)
    else:
        ah = tl.dot(vt, (p >> 6).to(tl.int8), out_dtype=tl.int32)  # [D, RT]
        al = tl.dot(vt, (p & 63).to(tl.int8), out_dtype=tl.int32)
    acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
    l64 = tl.maximum(l, 1).to(tl.int64)[None, :]
    mag = tl.where(acc < 0, -acc, acc)
    num = mag + l64 // 2
    lf = tl.maximum(l, 1).to(tl.float64)
    q = tl.floor(num.to(tl.float64) * (1.0 / lf)[None, :]).to(tl.int64)
    rr = num - q * l64
    q = tl.where(rr >= l64, q + 1, tl.where(rr < 0, q - 1, q))
    o = tl.where(acc < 0, -q, q)
    base = (row0 + qi)[None, :] * so_m + hq[None, :] * so_h + d[:, None]
    if OREQ:  # _oreq_store, transposed
        ev = tl.load(EV + hq[None, :] * D + d[:, None]).to(tl.int64)
        u = o.to(tl.int32).to(tl.int64) << ev
        sa = SA.to(tl.int64)
        r_ = tl.maximum(sa, 0)
        lf_ = tl.maximum(-sa, 0)
        half = tl.where(r_ > 0, tl.full((), 1, tl.int64) << tl.maximum(r_ - 1, 0), 0)
        a8 = tl.minimum(tl.maximum(((u + half) >> r_) << lf_, -127), 127)
        tl.store(O + base, a8.to(tl.int8), mask=valid[None, :])
    else:
        tl.store(O + base, o.to(tl.int32), mask=valid[None, :])


def iattn_loc(qh, kc, vc, tiles, sh, osh, G, qt, W, nsink, ring, poly, qe, BN=64, warps=None, divm=None, hpp=None, oreq=None, heads=None, out=None, qs=None):
    """One-pass local attention, the same integers as iattn with qe and poly on int8 K (no K4), for W + qt - 1 <= 256.
    qs (zip): programs of qs queries over tiles of qt queries (qt a multiple of qs); the window tile is sized by qs."""
    T, NKV, D = tiles.shape[1], vc.shape[2], vc.shape[3]
    nsub = 1
    if qs and qs < qt:
        assert qt % qs == 0
        nsub, qt = qt // qs, qs
    KB = max(16, triton.next_power_of_2(W + qt - 1))
    aux = int(bool(LOC_AUX) and W >= 32 and W == triton.next_power_of_2(W) and qt - 1 + nsink <= 32)
    if aux:
        KB = W
    # sinks in the spare columns of the window tile when they fit (windows fitted to a tile: 53, 117, 181 at 8 queries)
    merge = int(bool(LOC_MERGE) and not aux and W + qt - 1 + nsink <= KB)
    o = out if out is not None else torch.zeros(qh.shape[0], qh.shape[1] * D, dtype=torch.int32, device=qh.device) if oreq is None else oreq[0]
    hpp = hpp or LOC_HPP
    if heads is not None:  # head_windows: only the KV heads heads (int32 tensor); o is shared with the other launches
        hpp, NKV = 1, heads.numel()
    nmin = 0
    if LOC_T8 and nsub == 1 and merge and KB <= LOC_TKB and LOC_TN < qt and divm is None and (divm or LOC_DIV) == 3 and warps is None:  # ILOGS_IATT_LOC_T8: small tiles first
        RT = max(8, triton.next_power_of_2(LOC_TN * G))
        _iattn_loc_t[(T, NKV)](qh, kc, vc, o, qe, tiles[0], tiles[1], tiles[2], tiles[3], W, sh, osh, poly[0], poly[1], poly[2],
                               qh.stride(0), qh.stride(1), vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2),
                               o.stride(0), D, G=G, NMAX=LOC_TN, RT=RT, D=D, KB=KB, NSINK=nsink, NHQ=qh.shape[1], BN=BN, RING=ring,
                               OREQ=int(oreq is not None), EV=oreq[1] if oreq is not None else qh, SA=oreq[2] if oreq is not None else 0,
                               HS=int(heads is not None), HSEL=heads if heads is not None else qh, VT=LOC_TVT, num_warps=LOC_TW, num_stages=1, NOV=LOC_NOV, PVF=LOC_PVF)
        nmin = LOC_TN + 1
    _iattn_loc[(T * nsub, NKV // hpp)](qh, kc, vc, o, qe, tiles[0], tiles[1], tiles[2], tiles[3], W, sh, osh, poly[0], poly[1], poly[2],
                         qh.stride(0), qh.stride(1), vc.stride(0), vc.stride(1), vc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2),
                         o.stride(0), D, G=G, QT=qt, D=D, KB=KB, NSINK=nsink, NHQ=qh.shape[1], BN=BN, RING=ring,
                         num_warps=warps or LOC_WARPS, num_stages=1, DIVM=LOC_DIV if divm is None else divm, HPP=hpp, VKEY=LOC_VKEY, AUX=aux,
                         OREQ=int(oreq is not None), EV=oreq[1] if oreq is not None else qh, SA=oreq[2] if oreq is not None else 0,
                         HS=int(heads is not None), HSEL=heads if heads is not None else qh, MERGE=merge, NMIN=nmin, NSUB=nsub, NOV=LOC_NOV, PVF=LOC_PVF)
    return o

def iattn_ref(qh, ql, kc, vc, slot, pos, tab, sh, osh, G, W=0, nsink=4, poly=None):
    """int64 torch reference (matmuls in float64, exact here) for rows at positions pos of one slot (no ring): -> int64 [n, NH, D]."""
    out = []
    q = qh.long() * 128 + ql.long()  # [n, NH, D]
    for r_, p in enumerate(pos):
        k = torch.arange(p + 1, device=qh.device)
        vis = torch.ones_like(k, dtype=torch.bool) if W == 0 else (k >= p - W + 1) | (k < nsink)
        kk = kc[slot, k[vis]].long(); vv = vc[slot, k[vis]].long()  # [nk, NKV, D]
        qq = q[r_].view(-1, G, q.shape[-1])  # [NKV, G, D]
        s = torch.einsum("hgd,khd->hgk", qq.double(), kk.double()).long()  # float64: exact below 2^53
        m = s.amax(-1, keepdim=True)
        dd = (m - s) >> sh
        if poly is None:
            p_ = tab.long()[dd.clamp(max=tab.numel() - 1)]
        else:
            C1, C2, C3 = poly
            e, f = dd >> 6, dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            p_ = (y >> 3).clamp(max=4095) >> e.clamp(max=31)
        l = p_.sum(-1, keepdim=True).clamp(min=1)
        acc = torch.einsum("hgk,khd->hgd", p_.double(), vv.double()).long() << osh
        o = torch.sign(acc) * ((acc.abs() + l // 2) // l)
        out.append(o.reshape(-1, q.shape[-1]))
    return torch.stack(out)


# ------------------------------------------------------------ split-K (v13+): one tile's key blocks spread over S programs
# Integer max and integer sums do not depend on order, so atomics give the same integers as _iattn: pass A writes the
# scores to the scratch and atomic-maxes each row's max; pass B reads them back, forms P with the global max and
# atomic-adds l, PH.V and PL.V; a last kernel divides. Used for long global layers when few tiles are live.
@triton.jit
def _isk_blocks(t, kh, c, T_N, T_POS, W, BN: tl.constexpr, CH: tl.constexpr):
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    end = p0 + n
    first = 1
    if W > 0:
        first = tl.maximum((p0 - W + 1) // BN, 1)
    nj = tl.cdiv(end, BN) - first + 1
    return n, p0, end, first, c * CH, tl.minimum(c * CH + CH, nj)


VSKIP = int(__import__("os").environ.get("ILOGS_VSKIP", "0"))  # v17b A/B: masked V load for all-zero P blocks in split-K pass b


@triton.jit
def _isk_a(QH, QL, KC, SC, MB, T_SLOT, T_ROW, T_N, T_POS, W, sq_m, sq_h, sk_s, sk_p, sk_h, LMAX,
           G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, NSINK: tl.constexpr, CH: tl.constexpr, RING=0, Q8: tl.constexpr = 0,
           K4: tl.constexpr = 0, KM=0, KE=0, km_s=0, ke_s=0, K4V: tl.constexpr = 0):
    t = tl.program_id(0); kh = tl.program_id(1); c = tl.program_id(2)
    n, p0, end, first, j0, j1 = _isk_blocks(t, kh, c, T_N, T_POS, W, BN, CH)
    if j0 < j1:
        slot = tl.load(T_SLOT + t).to(tl.int64)
        row0 = tl.load(T_ROW + t)
        R: tl.constexpr = QT * G
        r = tl.arange(0, R)
        qi = r // G
        hq = kh * G + r % G
        valid = qi < n
        qpos = p0 + qi
        d = tl.arange(0, D)
        qoff = (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :]
        qh = tl.load(QH + qoff, mask=valid[:, None], other=0)
        ql = qh
        if Q8 == 0:
            ql = tl.load(QL + qoff, mask=valid[:, None], other=0)
        kb = KC + slot * sk_s + kh * sk_h
        qbase = tl.where(valid, (row0 + qi) * sq_m + hq * sq_h, 0)
        kmb = KM + slot * km_s + kh
        keb = KE + slot * ke_s + kh
        sbase = SC + ((t * tl.num_programs(1) + kh) * R + r)[:, None] * LMAX
        m = tl.full([R], -2147483647, tl.int32)
        for j in range(j0, j1):
            blk = tl.where(j == 0, 0, first + j - 1)
            kp = blk * BN + tl.arange(0, BN)
            ci = kp
            if RING > 0:
                ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
            k = tl.load(kb + ci[:, None] * sk_p + d[None, :], mask=((kp < end) & (K4 == 0))[:, None], other=0)
            if K4:
                if K4V == 1:
                    s = _k4_scores2(qh, kb, ci, kp < end, kmb, keb, sk_p, BN)
                else:
                    s = _k4_scores(QH, qbase, kb, ci, kp < end, kmb, keb, sk_p, BN, R)
            elif Q8:
                s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32)
            else:
                s = tl.dot(qh, tl.trans(k), out_dtype=tl.int32) * 128 + tl.dot(ql, tl.trans(k), out_dtype=tl.int32)
            vis = kp[None, :] <= qpos[:, None]
            if W > 0:
                vis = vis & ((kp[None, :] >= qpos[:, None] - W + 1) | (kp[None, :] < NSINK))
            s = tl.where(vis, s, -2147483647)
            m = tl.maximum(m, tl.max(s, 1))
            tl.store(sbase + (j * BN + tl.arange(0, BN))[None, :], s, mask=valid[:, None])
        tl.atomic_max(MB + (t * tl.num_programs(1) + kh) * R + r, m, mask=valid)


@triton.jit
def _isk_b(VC, SC, MB, LB, AH, AL, T_SLOT, T_N, T_POS, W, SH, sc_s, sc_p, sc_h, LMAX, C1, C2, C3,
           G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, CH: tl.constexpr, RING=0,
           Q8: tl.constexpr = 0, QE=0, T_ROW=0, NHQ: tl.constexpr = 16, K4: tl.constexpr = 0, VSKIP: tl.constexpr = 0):
    t = tl.program_id(0); kh = tl.program_id(1); c = tl.program_id(2)
    n, p0, end, first, j0, j1 = _isk_blocks(t, kh, c, T_N, T_POS, W, BN, CH)
    if j0 < j1:
        slot = tl.load(T_SLOT + t).to(tl.int64)
        R: tl.constexpr = QT * G
        r = tl.arange(0, R)
        valid = (r // G) < n
        d = tl.arange(0, D)
        rid = (t * tl.num_programs(1) + kh) * R + r
        m = tl.load(MB + rid, mask=valid, other=0)
        if Q8:
            row0 = tl.load(T_ROW + t)
            esh = SH + 8 * K4 - tl.load(QE + (row0 + r // G) * NHQ + kh * G + r % G, mask=valid, other=0)
        else:
            esh = tl.zeros([R], tl.int32) + SH
        vb = VC + slot * sc_s + kh * sc_h
        sbase = SC + rid[:, None] * LMAX
        l = tl.zeros([R], tl.int32)
        ah = tl.zeros([R, D], tl.int32)
        al = tl.zeros([R, D], tl.int32)
        for j in range(j0, j1):
            blk = tl.where(j == 0, 0, first + j - 1)
            kp = blk * BN + tl.arange(0, BN)
            ci = kp
            if RING > 0:
                ci = tl.where(blk == 0, 0, BN + ((blk - 1) * BN) % RING) + tl.arange(0, BN)
            s = tl.load(sbase + (j * BN + tl.arange(0, BN))[None, :], mask=valid[:, None], other=-2147483647)
            hid = s == -2147483647
            xd = m[:, None] - tl.where(hid, m[:, None], s)
            dd = tl.where(esh[:, None] >= 0, xd >> tl.maximum(esh, 0)[:, None], xd << tl.maximum(-esh, 0)[:, None])
            e = dd >> 6
            f = dd & 63
            y = 32768 - ((f * (C1 - ((f * (C2 - ((f * C3) >> 6))) >> 6))) >> 6)
            p = tl.minimum(y >> 3, 4095) >> tl.minimum(e, 31)
            p = tl.where(hid, 0, p)
            l += tl.sum(p, 1)
            vm = kp < end
            if VSKIP:  # v17b: no V bytes for a block whose P is 0 for every row (the dots then add exactly 0)
                vm = vm & (tl.max(tl.max(p, 1), 0) > 0)
            v = tl.load(vb + ci[:, None] * sc_p + d[None, :], mask=vm[:, None], other=0)
            ah = tl.dot((p >> 6).to(tl.int8), v, ah, out_dtype=tl.int32)
            al = tl.dot((p & 63).to(tl.int8), v, al, out_dtype=tl.int32)
        tl.atomic_add(LB + rid, l, mask=valid)
        tl.atomic_add(AH + rid[:, None] * D + d[None, :], ah, mask=valid[:, None])
        tl.atomic_add(AL + rid[:, None] * D + d[None, :], al, mask=valid[:, None])


@triton.jit
def _isk_c(LB, AH, AL, O, T_ROW, T_N, OSH, so_m, so_h, G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr):
    t = tl.program_id(0); kh = tl.program_id(1)
    n = tl.load(T_N + t)
    row0 = tl.load(T_ROW + t)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    d = tl.arange(0, D)
    rid = (t * tl.num_programs(1) + kh) * R + r
    ah = tl.load(AH + rid[:, None] * D + d[None, :], mask=valid[:, None], other=0)
    al = tl.load(AL + rid[:, None] * D + d[None, :], mask=valid[:, None], other=0)
    l = tl.load(LB + rid, mask=valid, other=1)
    acc = (ah.to(tl.int64) * 64 + al.to(tl.int64)) << OSH
    l64 = tl.maximum(l, 1).to(tl.int64)[:, None]
    mag = tl.where(acc < 0, -acc, acc)
    q = (mag + l64 // 2) // l64
    o = tl.where(acc < 0, -q, q)
    tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.int32), mask=valid[:, None])


def iattn_split(qh, ql, kc, vc, tiles, sh, osh, G, qt, poly, W=0, nsink=4, ring=0, BN=64, CH=32, scratch=None, warps=4, stages=3, qe=None, km=None, ke=None):
    """Same integers as iattn(..., poly=poly) for any CH (key blocks per program); grid (tiles, KV heads, chunks)."""
    T, NKV, D = tiles.shape[1], vc.shape[2], vc.shape[3]  # K4 packs K to D / 2 bytes
    L = kc.shape[1]
    LMAX = triton.cdiv(L, BN) * BN
    S = triton.cdiv(LMAX // BN, CH)
    R = qt * G
    dev = qh.device
    sc = torch.empty(T * NKV * R * LMAX, dtype=torch.int32, device=dev) if scratch is None else scratch
    mb = torch.full((T * NKV * R,), -2147483647, dtype=torch.int32, device=dev)
    lb = torch.zeros(T * NKV * R, dtype=torch.int32, device=dev)
    ahb = torch.zeros(T * NKV * R, D, dtype=torch.int32, device=dev); alb = torch.zeros_like(ahb)
    o = torch.zeros(qh.shape[0], qh.shape[1] * D, dtype=torch.int32, device=dev)
    _isk_a[(T, NKV, S)](qh, ql, kc, sc, mb, tiles[0], tiles[1], tiles[2], tiles[3], W, qh.stride(0), qh.stride(1),
                        kc.stride(0), kc.stride(1), kc.stride(2), LMAX, G=G, QT=qt, D=D, BN=BN, NSINK=nsink, CH=CH, RING=ring,
                        Q8=int(qe is not None), K4=int(km is not None), KM=km if km is not None else mb, KE=ke if ke is not None else mb,
                        km_s=km.stride(0) if km is not None else 0, ke_s=ke.stride(0) if ke is not None else 0, num_warps=warps, num_stages=stages, K4V=min(K4V_DEC, 1))
    _isk_b[(T, NKV, S)](vc, sc, mb, lb, ahb, alb, tiles[0], tiles[2], tiles[3], W, sh, vc.stride(0), vc.stride(1), vc.stride(2),
                        LMAX, poly[0], poly[1], poly[2], G=G, QT=qt, D=D, BN=BN, CH=CH, RING=ring, Q8=int(qe is not None),
                        QE=qe if qe is not None else mb, T_ROW=tiles[1], NHQ=qh.shape[1], K4=int(km is not None), VSKIP=VSKIP,
                        num_warps=warps, num_stages=stages)
    _isk_c[(T, NKV)](lb, ahb, alb, o, tiles[1], tiles[2], osh, o.stride(0), D, G=G, QT=qt, D=D)
    return o
