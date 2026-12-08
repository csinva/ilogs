"""Strided global attention for v11 (a candidate model change, report 01b Sec. 10.2): a global layer where a query at
position p sees key k <= p only if k < NSINK (sinks), k % S == 0 (every S-th key), or k >= p - S + 1 (the last S keys).

Which keys exist depends on positions only, so zip and unzip see the same keys; the kernel reads only those keys, about
p / S + 2 * BN per row instead of p, so a global layer's KV reads fall about S-fold at long contexts.

Exact in any tiling, as _attn2: the keys are visited in three passes in a fixed order with absolute block boundaries,
  1. key block 0 (keys 0 .. BN-1, contiguous) with all three rules;
  2. strided blocks: keys BN + (b * BN + i) * S, i < BN, that lie before the row's last S keys;
  3. contiguous blocks from BN on, keys among the row's last S;
the passes are disjoint, and a block that is fully masked for a row leaves its state exactly unchanged (alpha = 1, p = 0),
so a row's result does not depend on the other rows of its tile. Block 0 holds key 0, visible to every row, so the
running max is finite after pass 1. The cache is the engine's full cache (not compacted); only the reads change.
"""
import triton
import triton.language as tl


@triton.jit
def _attn_st(Q, KC, VC, O, T_SLOT, T_ROW, T_N, T_POS, scale, S, sq_m, sq_h, sc_s, sc_p, sc_h, sv_s, sv_p, sv_h, so_m, so_h,
             G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, NSINK: tl.constexpr):
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t).to(tl.int64)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    HALF: tl.constexpr = D // 2
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    near = qpos - S + 1  # first key of the row's last S
    d = tl.arange(0, D)
    dh = tl.arange(0, HALF)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc1 = tl.zeros([R, HALF], tl.float32)
    acc2 = tl.zeros([R, HALF], tl.float32)
    end = p0 + n
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sv_s + kh * sv_h
    i = tl.arange(0, BN)
    # passes: 0 = block 0; 1 .. NS = strided blocks; then contiguous near blocks from FIRST
    far_end = tl.maximum(end - S, BN)            # strided keys needed are < end - S + 1 <= this bound + 1
    NS = tl.cdiv(tl.cdiv(far_end - BN, S), BN)   # strided blocks
    first = tl.maximum((p0 - S + 1) // BN, 1)
    nblk = tl.cdiv(end, BN)
    NNEAR = tl.maximum(nblk - first, 0)
    for j in range(0, 1 + NS + NNEAR):
        if j == 0:
            kp = i
            vis = (kp[None, :] <= qpos[:, None]) & ((kp[None, :] < NSINK) | (kp[None, :] % S == 0) | (kp[None, :] >= near[:, None]))
        elif j <= NS:
            kp = BN + ((j - 1) * BN + i) * S
            vis = (kp[None, :] < near[:, None]) & (kp[None, :] <= qpos[:, None])
        else:
            kp = (first + j - 1 - NS) * BN + i
            vis = (kp[None, :] >= near[:, None]) & (kp[None, :] <= qpos[:, None])
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        pb = p.to(tl.bfloat16)
        v1 = tl.load(vb + kp[:, None] * sv_p + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        v2 = tl.load(vb + kp[:, None] * sv_p + HALF + dh[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        acc1 = acc1 * alpha[:, None] + tl.dot(pb, v1)
        acc2 = acc2 * alpha[:, None] + tl.dot(pb, v2)
        m_i = m_new
    o1 = acc1 / l_i[:, None]
    o2 = acc2 / l_i[:, None]
    ob = O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h
    tl.store(ob + dh[None, :], o1.to(tl.bfloat16), mask=valid[:, None])
    tl.store(ob + HALF + dh[None, :], o2.to(tl.bfloat16), mask=valid[:, None])


def attn_strided(q, kc, vc, ao, tiles, scale, S, G, qt, D=128, BN=64, nsink=4):
    """Rows of q [M, NH, D] (tiles int32 [4, T] as engine.tiles_for) against the cache kc/vc [slots, L, NKV, D] -> ao."""
    T, NKV = tiles.shape[1], kc.shape[2]
    _attn_st[(T, NKV)](q, kc, vc, ao, tiles[0], tiles[1], tiles[2], tiles[3], scale, S, q.stride(0), q.stride(1),
                       kc.stride(0), kc.stride(1), kc.stride(2), vc.stride(0), vc.stride(1), vc.stride(2), ao.stride(0), D,
                       G=G, QT=qt, D=D, BN=BN, NSINK=nsink, num_warps=4 if qt <= 16 else 8)
    return ao
