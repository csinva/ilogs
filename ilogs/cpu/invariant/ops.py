"""ctypes wrappers around the shape-invariant kernels in kernels.c (fp32, CPU, contiguous tensors)."""
import ctypes as C

import torch

from ilogs.cpu.invariant.build import load

_lib = load()
_f, _l, _i, _p = C.c_float, C.c_long, C.c_int, C.c_void_p
_lib.inv_pack.argtypes = [_p, _l, _l, _i, _p]
_lib.inv_gemm.argtypes = [_p, _l, _l, _l, _p, _l, _p, _p, _l]
_lib.inv_attention.argtypes = [_p, _p, _p, _p, _i, _i, _l, _l, _i, _i, _l, _l, _l, _l, _f, _l, _p]
_lib.inv_conv1d.argtypes = [_p, _l, _l, _l, _l, _p, _i, _l, _p, _i]
_lib.inv_gdn.argtypes = [_p, _l, _l, _l, _l, _l, _i, _i, _i, _i, _p, _p, _p, _p]
_lib.inv_act.argtypes = [_p, _p, _l, _i]
_lib.inv_norm.argtypes = [_p, _l, _l, _p, _p, _f, _i, _i, _p, _p]
ACTS = {"silu": 0, "sigmoid": 1, "gelu_tanh": 2, "softplus": 3, "exp": 4}
NR = 48
_gemm = _lib.inv_gemm


def _ptr(t):
    return t.data_ptr() if t is not None else None


def _check(*ts):
    for t in ts:
        assert t.dtype == torch.float32 and t.device.type == "cpu", (t.dtype, t.device)


def pack(weight, nk=True):
    """weight [N, K] (nk=True, nn.Linear) or [K, N] (nk=False, transformers Conv1D) -> panels [ceil(N/48), K, 48]."""
    w = weight.detach().contiguous().float()
    N, K = w.shape if nk else w.shape[::-1]
    P = torch.empty(((N + NR - 1) // NR, K, NR), dtype=torch.float32)
    _lib.inv_pack(_ptr(w), N, K, int(nk), _ptr(P))
    return P, N, K


def gemm(x, P, N, bias=None):
    """x [..., K] @ W.T + bias with a fixed per-element summation order (see inv_gemm in kernels.c)."""
    K = x.shape[-1]
    if not x.is_contiguous():
        x = x.contiguous()
    if x.dtype != torch.float32 or P.shape[1] != K:
        raise ValueError("gemm needs fp32 input matching the packed weight")
    out = torch.empty((*x.shape[:-1], N), dtype=torch.float32)
    bp = None
    if bias is not None:
        bias = bias.detach()
        bp = (bias if bias.is_contiguous() else bias.contiguous()).data_ptr()
    _gemm(x.data_ptr(), x.numel() // K, K, K, P.data_ptr(), N, bp, out.data_ptr(), N)
    return out


def linear_fn(P, N, bias=None):
    """A fast gemm closure for one fixed weight (decode calls it hundreds of times per token)."""
    K, pp = P.shape[1], P.data_ptr()
    bias = bias.detach().contiguous() if bias is not None else None
    bp = bias.data_ptr() if bias is not None else None
    empty, f32 = torch.empty, torch.float32

    def f(x):
        if not x.is_contiguous():
            x = x.contiguous()
        if x.dtype != f32 or x.shape[-1] != K:
            raise ValueError("gemm needs fp32 input matching the packed weight")
        out = empty((*x.shape[:-1], N), dtype=f32)
        _gemm(x.data_ptr(), x.numel() // K, K, K, pp, N, bp, out.data_ptr(), N)
        return out

    f._keep = (P, bias)
    return f


def attention(q, k, v, scale, window=0):
    """Causal attention for batch 1. q [1, H, Lq, d], k/v [1, Hkv, Lk, d]; query i is at position Lk - Lq + i.
    Returns [1, Lq, H, dv]."""
    assert q.shape[0] == 1
    q = q[0].contiguous()
    k, v = k[0], v[0]
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    _check(q, k, v)
    H, Lq, d = q.shape
    Hkv, Lk, dv = v.shape
    out = torch.empty((1, Lq, H, dv), dtype=torch.float32)
    _lib.inv_attention(_ptr(q), _ptr(k), _ptr(v), _ptr(out), H, Hkv, Lq, Lk, d, dv, k.stride(1), v.stride(1),
                       k.stride(0), v.stride(0), float(scale), int(window), None)
    return out


def conv1d(x, weight, T, silu=True):
    """x [C, L] (any strides), weight [C, Kw]: causal depthwise conv over the last T positions -> [T, C]."""
    Cc, L = x.shape
    w = weight.detach().reshape(Cc, -1).contiguous()
    _check(x, w)
    out = torch.empty((T, Cc), dtype=torch.float32)
    _lib.inv_conv1d(_ptr(x), Cc, L, x.stride(0), x.stride(1), _ptr(w), w.shape[1], T, _ptr(out), int(silu))
    return out


def gdn(qkv, qo, ko, vo, Hk, Hv, dk, dv, g, beta, state):
    """Recurrent gated delta rule over T tokens; qkv [T, *] rows, g/beta [T, Hv], state [Hv, dk, dv] (in place)."""
    assert qkv.stride(-1) == 1 and g.is_contiguous() and beta.is_contiguous() and state.is_contiguous()
    _check(qkv, g, beta, state)
    T = qkv.shape[0]
    out = torch.empty((T, Hv, dv), dtype=torch.float32)
    _lib.inv_gdn(_ptr(qkv), T, qkv.stride(0), qo, ko, vo, Hk, Hv, dk, dv, _ptr(g), _ptr(beta), _ptr(state), _ptr(out))
    return out


def act(x, kind):
    """Lane-wise activation (silu, sigmoid, gelu_tanh, softplus, exp) with our own polynomial exp/log."""
    x = x.contiguous()
    _check(x)
    y = torch.empty_like(x)
    _lib.inv_act(_ptr(x), _ptr(y), x.numel(), ACTS[kind])
    return y


def norm(x, weight=None, bias=None, eps=1e-6, add_one=False, layer=False, gate=None):
    """Row norm over the last dim: RMSNorm (optionally (1 + w) and * silu(gate)) or LayerNorm (layer=True)."""
    D = x.shape[-1]
    a = x.contiguous()
    _check(a)
    y = torch.empty_like(a)
    w = weight.detach().contiguous() if weight is not None else None
    b = bias.detach().contiguous() if bias is not None else None
    g = gate.contiguous() if gate is not None else None
    _lib.inv_norm(_ptr(a), a.numel() // D, D, _ptr(w), _ptr(b), float(eps), int(add_one), int(layer), _ptr(g), _ptr(y))
    return y
