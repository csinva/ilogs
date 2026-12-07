"""Metal kernels for the integer model on MPS (torch.mps.compile_shader): one kernel launch where the torch version
needs dozens of small int64 ops. Integer arithmetic only (Metal `long`: exact add, multiply, shift, division), so the
results equal intops.py's bit for bit; test_mps_kernels.py checks that. XPLAT_METAL=0 disables them.

normalize_rows: intops.normalize on rows of length d (one threadgroup of 256 threads per row).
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
