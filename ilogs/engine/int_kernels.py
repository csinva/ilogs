"""Integer kernels for ilogs-int-v2 (v11 work, E5 of the co-design plan; report 01b Sec. 10.2).

int-v2 (the plan agreed with the finetune session and ilogs-mac, 2026-12-08) runs the model as an integer program so
that every device computes the same bytes. Its linear layers multiply int8 activations by int8 weight rows; this file
holds that GEMM for CUDA (Triton), with xplat's requantization epilogue.

Exact in any order: the operands are int8 (|x|, |w| <= 127) and the tensor cores multiply them natively with int32
accumulation (tl.dot int8 x int8 -> int32; IMMA on sm_80+), and 127^2 * K < 2^31 for K < 133,000, so every partial sum is
an exact integer. Hence any tile shape, any split-K (int32 atomics commute) and any device give the same integers, which
removes the engine's fixed-tile and at-most-32-row rules for these GEMMs. (A first version carried the int8 values in
bf16 with fp32 chunks of 1,024 products, also exact, at about half the speed; results/v11_int.)

Epilogue (xplat/intops.requant, half-up): y = (acc * rs[row] * m[col] + half) >> (sh[col] - rs0[row]), a left shift
when the shift is negative; int64 math, int32 out.
"""
import torch
import triton
import triton.language as tl

KC = 1024  # products per exact fp32 chunk


@triton.jit
def _igemm(A, W, ACC, M, N, K, sa_m, sw_n, sc_m, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KCH: tl.constexpr,
           SPLIT: tl.constexpr):
    """ACC[M, N] (int32, zeroed when SPLIT > 1) += A[M, K] @ W[N, K]^T over this program's K range; A, W int8."""
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    kper = tl.cdiv(tl.cdiv(K, KCH), SPLIT) * KCH
    k0 = ps * kper
    k1 = tl.minimum(k0 + kper, K)
    acc = tl.zeros([BM, BN], tl.int32)
    for k in range(k0, k1, BK):
        kk = k + rk
        a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < k1), other=0)
        w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < k1), other=0)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    ptr = ACC + rm[:, None] * sc_m + rn[None, :]
    if SPLIT == 1:
        tl.store(ptr, acc, mask=msk)
    else:
        tl.atomic_add(ptr, acc, mask=msk)


@triton.jit
def _requant(ACC, RS, RS0, MQ, SH, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    acc = tl.load(ACC + rm[:, None] * N + rn[None, :], mask=msk, other=0).to(tl.int64)
    rs = tl.load(RS + rm, mask=rm < M, other=0).to(tl.int64)
    rs0 = tl.load(RS0 + rm, mask=rm < M, other=0).to(tl.int64)
    mq = tl.load(MQ + rn, mask=rn < N, other=0).to(tl.int64)
    sh = tl.load(SH + rn, mask=rn < N, other=0).to(tl.int64)
    p = acc * rs[:, None] * mq[None, :]
    s = sh[None, :] - rs0[:, None]
    r = tl.maximum(s, 0)
    lft = tl.maximum(-s, 0)
    half = tl.where(r > 0, tl.full(r.shape, 1, tl.int64) << (r - 1), 0)
    y = ((p + half) >> r) << lft
    tl.store(Y + rm[:, None] * N + rn[None, :], y.to(tl.int32), mask=msk)


def igemm(a, w, cfg=(64, 64, 128, 1), acc=None):
    """int32 [M, N] = a int8 [M, K] @ w int8 [N, K]^T, exact; cfg = (BM, BN, BK, SPLIT)."""
    M, K = a.shape
    N = w.shape[0]
    BM, BN, BK, SPLIT = cfg
    acc = torch.zeros(M, N, dtype=torch.int32, device=a.device) if acc is None else acc.zero_()
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), SPLIT)
    _igemm[grid](a, w, acc, M, N, K, a.stride(0), w.stride(0), acc.stride(0), BM=BM, BN=BN, BK=BK, KCH=KC, SPLIT=SPLIT,
                 num_warps=4 if BM * BN <= 64 * 128 else 8, num_stages=4)
    return acc


def requant(acc, rs, rs0, mq, sh, out=None):
    M, N = acc.shape
    y = torch.empty(M, N, dtype=torch.int32, device=acc.device) if out is None else out
    _requant[(triton.cdiv(M, 32), triton.cdiv(N, 128))](acc, rs, rs0, mq, sh, y, M, N, BM=32, BN=128, num_warps=4)
    return y


@triton.jit
def _rq_c(acc, mq, sh):
    """The requant epilogue at rowscale 1 / 0 (static sites): (acc m + half) >> sh, or << -sh; m, sh [1, BN] (column) vectors,
    so the shift and the rounding half are per column, not per element. int64 (acc * m < 2^56 for int32 acc, 24-bit m)."""
    r = tl.maximum(sh, 0)
    lft = tl.maximum(-sh, 0)
    half = tl.where(r > 0, tl.full(r.shape, 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    return ((acc.to(tl.int64) * mq + half) >> r) << lft


@triton.jit
def _igemm_rq(A, W, RS, RS0, MQ, SH, Y, M, N, K, sa_m, sw_n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              RS1: tl.constexpr = 0):
    """Y[M, N] int32 = requant(A[M, K] @ W[N, K]^T): the int8 GEMM with the (rs, m, sh) epilogue of _requant fused (no int32
    accumulator in memory). Same integers as igemm + requant (exact int32 accumulation in any order).
    RS1 (ILOGS_GEMM_EPI, report 01b Table 0b row 12): the rows' (rs, rs0) are all (1, 0) (static sites), so the epilogue
    reads no row scales and its shift is per column (_rq_c): the same integers, about a third of the int64 work."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], tl.int32)
    for k in range(0, K, BK):
        kk = k + rk
        a = tl.load(A + rm[:, None] * sa_m + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0)
        w = tl.load(W + rn[:, None] * sw_n + kk[None, :], mask=(rn[:, None] < N) & (kk[None, :] < K), other=0)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    mq = tl.load(MQ + rn, mask=rn < N, other=0).to(tl.int64)
    sh = tl.load(SH + rn, mask=rn < N, other=0).to(tl.int64)
    if RS1:
        tl.store(Y + rm[:, None] * N + rn[None, :], _rq_c(acc, mq[None, :], sh[None, :]).to(Y.dtype.element_ty),
                 mask=(rm[:, None] < M) & (rn[None, :] < N))
        return
    rs = tl.load(RS + rm, mask=rm < M, other=0).to(tl.int64)
    rs0 = tl.load(RS0 + rm, mask=rm < M, other=0).to(tl.int64)
    p = acc.to(tl.int64) * rs[:, None] * mq[None, :]
    s = sh[None, :] - rs0[:, None]
    r = tl.maximum(s, 0)
    lft = tl.maximum(-s, 0)
    half = tl.where(r > 0, tl.full(r.shape, 1, tl.int64) << tl.maximum(r - 1, 0), 0)
    y = ((p + half) >> r) << lft
    # stored in Y's dtype: int32 (wraps past 2^31, as the int-v2 engines always did) or int64 (the int-v3 residual sites o and
    # down: the reference adds the full int64 product before saturating the residual, intv3_ref.forward)
    tl.store(Y + rm[:, None] * N + rn[None, :], y.to(Y.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def igemm_rq(a, w, rs, rs0, mq, sh, cfg=(64, 64, 128), out=None, dtype=torch.int32, rs1=False):
    """cfg (BM, BN, BK) or (BM, BN, BK, warps, stages); rs1: every row's (rs, rs0) is (1, 0) (static site; _igemm_rq RS1)."""
    M, K = a.shape
    N = w.shape[0]
    BM, BN, BK = cfg[:3]
    nw, ns = cfg[3:] if len(cfg) > 3 else (4 if BM * BN <= 64 * 128 else 8, 4)
    y = torch.empty(M, N, dtype=dtype, device=a.device) if out is None else out
    _igemm_rq[(triton.cdiv(M, BM), triton.cdiv(N, BN))](a, w, rs, rs0, mq, sh, y, M, N, K, a.stride(0), w.stride(0), BM=BM, BN=BN,
                                                        BK=BK, RS1=int(bool(rs1)), num_warps=nw, num_stages=ns)
    return y
