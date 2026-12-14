"""fused-cdf (report 01b): Triton kernels for the block-sum CDF of ilogs/engine/vllm_coder.py (block-cdf), reading the logits
once instead of a dozen elementwise passes over [rows, V].

Every weight is computed as vllm_coder._weights does: c = floor(exp(l - max l) * 2^24) in float32, with libdevice's
accurate expf (what torch.exp uses on CUDA), not Triton's fast exp, so c is bit-identical to torch's. Block sums of up to
512 integers <= 2^24 are exact in float64 in any order, so the bounds and the decoded tokens are bit-identical to
bounds_rows_block / decode_rows_block (tests/test_vllm_coder.py checks on GPU; scripts compare with DEBUG asserts).

block_prefix(logits)      -> (mx [rows] float32, Pc [rows, nb + 1] float64)  (Pc[:, b]: sum of c over blocks < b)
token_partial(logits, mx, tokens) -> (below [rows] float64, at [rows] float64): sums of c in the token's block below
                             the token and at the token
block_weights(logits, mx, k) -> [rows, BLOCK] float32: c over block k of each row (0 past V)
"""
import torch

BLOCK = 512
try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra.cuda import libdevice
    except ImportError:  # older Triton
        from triton.language.extra import libdevice
    HAVE = True
except ImportError:  # CPU-only environments: callers use the torch path
    HAVE = False


if HAVE:
    @triton.jit
    def _block_sums(L, MX, OUT, V, NB, stride, BLK: tl.constexpr):
        r = tl.program_id(0)
        b = tl.program_id(1)
        j = b * BLK + tl.arange(0, BLK)
        m = j < V
        x = tl.load(L + r * stride + j, mask=m, other=0.0).to(tl.float32)
        mx = tl.load(MX + r)
        c = libdevice.floor(libdevice.exp(x - mx) * 16777216.0)
        c = tl.where(m, c, 0.0)
        tl.store(OUT + r * NB + b, tl.sum(c.to(tl.float64), 0))

    @triton.jit
    def _partial(L, MX, T, BELOW, AT, V, stride, BLK: tl.constexpr):
        r = tl.program_id(0)
        t = tl.load(T + r)
        k = t // BLK
        j = k * BLK + tl.arange(0, BLK)
        m = j < V
        x = tl.load(L + r * stride + j, mask=m, other=0.0).to(tl.float32)
        mx = tl.load(MX + r)
        c = tl.where(m, libdevice.floor(libdevice.exp(x - mx) * 16777216.0), 0.0).to(tl.float64)
        tl.store(BELOW + r, tl.sum(tl.where(j < t, c, 0.0), 0))
        tl.store(AT + r, tl.sum(tl.where(j == t, c, 0.0), 0))

    @triton.jit
    def _weights_of(L, MX, K, OUT, V, stride, BLK: tl.constexpr):
        r = tl.program_id(0)
        k = tl.load(K + r)
        j = k * BLK + tl.arange(0, BLK)
        m = j < V
        x = tl.load(L + r * stride + j, mask=m, other=0.0).to(tl.float32)
        mx = tl.load(MX + r)
        c = tl.where(m, libdevice.floor(libdevice.exp(x - mx) * 16777216.0), 0.0)
        tl.store(OUT + r * BLK + tl.arange(0, BLK), c)


def usable(logits):
    return HAVE and logits.is_cuda


def _prep(logits):
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    return logits, logits.float().amax(-1).contiguous()


def block_prefix(logits):
    logits, mx = _prep(logits)
    rows, V = logits.shape
    nb = -(-V // BLOCK)
    out = torch.empty(rows, nb, dtype=torch.float64, device=logits.device)
    if rows:
        _block_sums[(rows, nb)](logits, mx, out, V, nb, logits.stride(0), BLK=BLOCK)
    Pb = torch.cumsum(out, -1)
    return logits, mx, torch.cat([Pb.new_zeros(rows, 1), Pb], -1)


def token_partial(logits, mx, tokens):
    rows, V = logits.shape
    t = tokens.clamp(0, V - 1).to(torch.int64).contiguous()
    below = torch.empty(rows, dtype=torch.float64, device=logits.device)
    at = torch.empty_like(below)
    if rows:
        _partial[(rows,)](logits, mx, t, below, at, V, logits.stride(0), BLK=BLOCK)
    return below, at


def block_weights(logits, mx, k):
    rows, V = logits.shape
    out = torch.empty(rows, BLOCK, dtype=torch.float32, device=logits.device)
    if rows:
        _weights_of[(rows,)](logits, mx, k.to(torch.int64).contiguous(), out, V, logits.stride(0), BLK=BLOCK)
    return out
