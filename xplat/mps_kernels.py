"""Metal kernels for the integer model on MPS (torch.mps.compile_shader): one kernel launch where the torch version
needs dozens of small int64 ops. Integer arithmetic only (Metal `long`: exact add, multiply, shift, division), so the
results equal intops.py's bit for bit; test_mps_kernels.py checks that. XPLAT_METAL=0 disables them.

normalize_rows: intops.normalize on rows of length d (one threadgroup of 256 threads per row).
qk_rope: IntModel.qk_norm (normalize to t, gain Q1.14, RoPE Q1.14) per head of 128, read in place from qkv.
silu_mul: IntModel.silu_mul, read in place from gu.
"""
import os
import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;

inline long fshr(long x, long k) {            // floor(x / 2^k) for any sign (no implementation-defined >> on negatives)
    return x >= 0 ? (x >> k) : -((-x + ((1L << k) - 1)) >> k);
}
inline long bitlen(long m) {                   // bits of m >= 0
    long n = 0;
    while (m > 0) { m >>= 1; n++; }
    return n;
}
inline long isqrt(long n) {                    // floor(sqrt(n)), n >= 0; the float only picks the start
    if (n <= 0) return 0;
    long r = (long)sqrt((float)n);
    if (r < 1) r = 1;
    r = (r + n / r) >> 1;
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

kernel void div_floor(device const long* a [[buffer(0)]], device const long* b [[buffer(1)]], device long* q [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    q[i] = a[i] / b[i];                        // a >= 0, b > 0: truncation = floor
}

// x [R, d] -> X [R, d], s [R], s0 [R]; prm = {d, t}
kernel void normalize_rows(device const long* x [[buffer(0)]], device long* X [[buffer(1)]],
                           device long* s_out [[buffer(2)]], device long* s0_out [[buffer(3)]],
                           device const long* prm [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint nt [[threads_per_threadgroup]]) {
    threadgroup long red[256];
    threadgroup long sh[3];
    const long d = prm[0], t = prm[1];
    device const long* xr = x + (long)row * d;
    long m = 0;
    for (long i = tid; i < d; i += nt) { long a = xr[i]; a = a < 0 ? -a : a; m = a > m ? a : m; }
    red[tid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = nt / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] = red[tid] > red[tid + w] ? red[tid] : red[tid + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) { long b = bitlen(red[0]) - 18; sh[0] = b > 0 ? b : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long s0 = sh[0];
    long n2 = 0;
    for (long i = tid; i < d; i += nt) { long v = fshr(xr[i], s0); n2 += v * v; }
    red[tid] = n2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = nt / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        long s = isqrt(red[0]) + 1;
        sh[1] = s;
        sh[2] = (t << 30) / s;
        s_out[row] = s; s0_out[row] = s0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long R = sh[2];
    device long* Xr = X + (long)row * d;
    for (long i = tid; i < d; i += nt) Xr[i] = fshr(fshr(xr[i], s0) * R + (1L << 29), 30);
}

// qkv [B*T, stride] -> out [B*T, h, 128]: rows (bt, head) read at qkv[bt, off + 128 head : +128].
// prm = {stride, off, h, T, pos0, t}; threadgroups of 128 threads, one per (bt, head).
kernel void qk_rope(device const long* qkv [[buffer(0)]], device long* out [[buffer(1)]],
                    device const long* G [[buffer(2)]], device const short* cs [[buffer(3)]],
                    device const short* sn [[buffer(4)]], device const long* prm [[buffer(5)]],
                    uint row [[threadgroup_position_in_grid]], uint i [[thread_position_in_threadgroup]]) {
    threadgroup long red[128];
    threadgroup long Xs[128];
    threadgroup long sh[2];
    const long stride = prm[0], off = prm[1], h = prm[2], T = prm[3], pos0 = prm[4], t = prm[5];
    const long bt = row / h, head = row % h;
    const long x = qkv[bt * stride + off + head * 128 + i];
    red[i] = x < 0 ? -x : x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] = red[i] > red[i + w] ? red[i] : red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) { long b = bitlen(red[0]) - 18; sh[0] = b > 0 ? b : 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long xs = fshr(x, sh[0]);
    red[i] = xs * xs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = 64; w > 0; w >>= 1) {
        if (i < w) red[i] += red[i + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0) sh[1] = (t << 30) / (isqrt(red[0]) + 1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long X = fshr(xs * sh[1] + (1L << 29), 30);
    Xs[i] = fshr(X * G[i] + (1L << 13), 14);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long pos = pos0 + bt % T;
    const uint j = i & 63;
    const long c = cs[pos * 64 + j], sv = sn[pos * 64 + j];
    const long a = Xs[j], b = Xs[j + 64];
    out[(long)row * 128 + i] = i < 64 ? fshr(a * c - b * sv + (1L << 13), 14) : fshr(b * c + a * sv + (1L << 13), 14);
}

// gu [R, 2F] -> out [R, F]; prm = {F}
kernel void silu_mul(device const long* gu [[buffer(0)]], device long* out [[buffer(1)]],
                     device const long* sig [[buffer(2)]], device const long* prm [[buffer(3)]],
                     uint k [[thread_position_in_grid]]) {
    const long F = prm[0];
    const long r = k / F, c = k % F;
    const long g = gu[r * 2 * F + c], u = gu[r * 2 * F + F + c];
    const long a = g < 0 ? -g : g;
    long idx = a >> 6;
    if (idx > 1024) idx = 1024;
    const long fr = idx >= 1024 ? 0 : (a & 63);
    const long s0 = sig[idx];
    long sg = s0 + fshr((sig[idx + 1] - s0) * fr + 32, 6);
    if (g < 0) sg = 65536 - sg;
    out[k] = fshr(fshr(g * sg + (1L << 15), 16) * u + (1L << 11), 12);
}
"""

_LIB = None


def enabled(dev):
    return torch.device(dev).type == "mps" and os.environ.get("XPLAT_METAL", "1") != "0"


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


_PRM = {}


def _prm(vals, dev):
    """Small constant parameter tensors, made once per value tuple (a host -> device copy per call would cost more
    than the kernel)."""
    key = (tuple(int(v) for v in vals), str(dev))
    if key not in _PRM:
        _PRM[key] = torch.tensor(key[0], dtype=torch.int64, device=dev)
    return _PRM[key]


def idiv(a, b):
    """floor(a / b) for int64 a >= 0, b > 0 (broadcast), exact: Metal long division."""
    a, b = torch.broadcast_tensors(a, b)
    a, b = a.contiguous(), b.contiguous()
    q = torch.empty_like(a)
    if q.numel():
        lib().div_floor(a, b, q)
    return q


def normalize(x, t):
    """Same as intops.normalize(x, t) for int64 x on MPS: (X, s, s0), s and s0 with a kept last axis."""
    shape = x.shape
    d = shape[-1]
    xc = x.contiguous().view(-1, d)
    R = xc.shape[0]
    X = torch.empty_like(xc)
    s = torch.empty(R, dtype=torch.int64, device=x.device)
    s0 = torch.empty(R, dtype=torch.int64, device=x.device)
    lib().normalize_rows(xc, X, s, s0, _prm((d, t), x.device), threads=R * 256, group_size=256)
    return X.view(shape), s.view(*shape[:-1], 1), s0.view(*shape[:-1], 1)


def qk_rope(qkv, off, h, G, cos, sin, pos0, t):
    """IntModel.qk_norm(qkv[..., off:off + 128 h].reshape(B, T, h, 128), G, pos0) for int64 qkv [B, T, n] on MPS."""
    B, T, n = qkv.shape
    qkv = qkv.contiguous()
    out = torch.empty((B, T, h, 128), dtype=torch.int64, device=qkv.device)
    lib().qk_rope(qkv, out, G, cos, sin, _prm((n, off, h, T, pos0, t), qkv.device), threads=B * T * h * 128, group_size=128)
    return out


def silu_mul(gu, sig):
    """IntModel.silu_mul(gu[..., :F], gu[..., F:]) for int64 gu [..., 2F] on MPS."""
    F = gu.shape[-1] // 2
    gu = gu.contiguous()
    out = torch.empty((*gu.shape[:-1], F), dtype=torch.int64, device=gu.device)
    lib().silu_mul(gu, out, sig, _prm((F,), gu.device), threads=out.numel())
    return out
