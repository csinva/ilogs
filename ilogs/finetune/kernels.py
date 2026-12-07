"""Faster kernels for the LoRA fine-tune (report 02 Sec. 4), usable inside torch.compile.

fa4_varlen(q, k, v, cu, max_len, scale)
    Causal varlen attention through FlashAttention 4 (flash-attn-4, CuTe DSL, SM90 forward and backward kernels), wrapped
    as torch custom ops so torch.compile keeps one graph per layer stack. On the training shapes it is 14% faster than
    torch's cuDNN varlen kernel in the forward and 7% in the backward (ilogs/finetune/bench_attn.py).

lora_linear(x, W, A, B, scale)
    y = x W^T + scale (x A^T) B^T with the LoRA add done in the matmul epilogue (addmm, beta = 1) in the forward and in
    dL/dx = dL/dy W + (dL/dy B) A in the backward, so no separate elementwise pass reads and writes the [tokens, out] and
    [tokens, in] tensors twice (5 passes become 3). Gradients for A and B only (W is frozen).

fp8_linear(x, w8, sw, wt8, swt)
    y = x W^T for a frozen weight W with FP8 (e4m3) tensor-core matmuls: W is quantized once with per-output-row scales
    for the forward (w8, sw) and per-input-column scales for the backward (wt8, swt: dL/dx = dL/dy W); x and dL/dy are
    quantized per row on the fly. No weight gradient (W is frozen); LoRA adapters stay in bf16 (qwen3.LoRALinear).
"""
import os

import torch

E4M3_MAX = 448.0
FA4_V_IN_REGS = os.environ.get("ILOGS_FA4_VREGS", "0") == "1"  # SM90 backward: keep V in registers (bench_attn.py)


# ------------------------------------------------------------------ FlashAttention 4, varlen causal
@torch.library.custom_op("ilogs::fa4_fwd", mutates_args=())
def fa4_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd
    out, lse, *_ = _flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
                                   softmax_scale=scale, causal=True, return_lse=True)
    return out, lse


@fa4_fwd.register_fake
def _(q, k, v, cu, max_len, scale):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ilogs::fa4_bwd", mutates_args=())
def fa4_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
            cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd
    dq, dk, dv = _flash_attn_bwd(q, k, v, out, do.contiguous(), lse, softmax_scale=scale, causal=True, cu_seqlens_q=cu,
                                 cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len, V_in_regs=FA4_V_IN_REGS)[:3]
    return dq, dk, dv


@fa4_bwd.register_fake
def _(do, q, k, v, out, lse, cu, max_len, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4_setup(ctx, inputs, output):
    q, k, v, cu, max_len, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu)
    ctx.max_len, ctx.scale = max_len, scale


def _fa4_backward(ctx, do, dlse):
    q, k, v, out, lse, cu = ctx.saved_tensors
    dq, dk, dv = fa4_bwd(do, q, k, v, out, lse, cu, ctx.max_len, ctx.scale)
    return dq, dk, dv, None, None, None


fa4_fwd.register_autograd(_fa4_backward, setup_context=_fa4_setup)


def fa4_varlen(q, k, v, cu, max_len, scale):
    """q [N, Hq, D], k / v [N, Hkv, D] bf16 (GQA), cu int32 cumulative unit lengths -> [N, Hq, D]."""
    return fa4_fwd(q, k, v, cu, max_len, scale)[0]


# ------------------------------------------------------------------ FlashAttention 4, varlen, local window plus sinks
WINDOW, SINKS = 1024, 4  # the engine's windowed layers: 1,024 keys counting the query itself, plus the unit's first 4 positions


def window_visible(p, k, window=WINDOW, sinks=SINKS):
    """THE RULE of a windowed layer (positions within one unit, 0 = its [EOS]): does the query at p see the key at k?"""
    return (k <= p) & ((k >= p - (window - 1)) | (k < sinks))


_WMASK = []


def _window_mask():
    """window_visible as a FlashAttention 4 mask_mod (compiled into the kernel; q_idx / kv_idx count within the unit)."""
    if not _WMASK:
        import cutlass
        import cutlass.cute as cute
        from flash_attn.cute import utils

        @cute.jit
        def window_sink_mask(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
            w = utils.scalar_to_ssa(WINDOW - 1, cutlass.Int32)
            s = utils.scalar_to_ssa(SINKS, cutlass.Int32)
            return (kv_idx <= q_idx) & ((kv_idx >= q_idx - w) | (kv_idx < s))

        _WMASK.append(window_sink_mask)
    return _WMASK[0]


@torch.library.custom_op("ilogs::fa4w_fwd", mutates_args=())
def fa4w_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd
    out, lse, *_ = _flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
                                   softmax_scale=scale, causal=False, mask_mod=_window_mask(), return_lse=True)
    return out, lse


@fa4w_fwd.register_fake
def _(q, k, v, cu, max_len, scale):
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("ilogs::fa4w_bwd", mutates_args=())
def fa4w_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
             cu: torch.Tensor, max_len: int, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd
    dq, dk, dv = _flash_attn_bwd(q, k, v, out, do.contiguous(), lse, softmax_scale=scale, causal=False, mask_mod=_window_mask(),
                                 cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len)[:3]
    return dq, dk, dv


@fa4w_bwd.register_fake
def _(do, q, k, v, out, lse, cu, max_len, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4w_backward(ctx, do, dlse):
    q, k, v, out, lse, cu = ctx.saved_tensors
    dq, dk, dv = fa4w_bwd(do, q, k, v, out, lse, cu, ctx.max_len, ctx.scale)
    return dq, dk, dv, None, None, None


fa4w_fwd.register_autograd(_fa4w_backward, setup_context=_fa4_setup)


def fa4_window(q, k, v, cu, max_len, scale):
    """fa4_varlen for a windowed layer: each query sees the last WINDOW positions of its unit (itself included) and the
    unit's first SINKS positions (window_visible). Checked against a dense mask in tests/test_window_mask.py."""
    return fa4w_fwd(q, k, v, cu, max_len, scale)[0]


# ------------------------------------------------------------------ FP8 matmul with a frozen weight
def quant_rows(x):
    """x [M, K] -> (e4m3 [M, K], fp32 dequant scale [M, 1]); one scale per row (absmax)."""
    amax = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-12)
    return (x.float() * (E4M3_MAX / amax)).to(torch.float8_e4m3fn), amax / E4M3_MAX


def quant_weight(W):
    """Frozen W [N, K] bf16 -> forward operand (w8 [N, K], sw [1, N]) and backward operand (wt8 [K, N], swt [1, K])."""
    w8, sw = quant_rows(W)
    wt8, swt = quant_rows(W.t().contiguous())
    return w8, sw.reshape(1, -1).contiguous(), wt8, swt.reshape(1, -1).contiguous()


class _FP8Linear(torch.autograd.Function):
    """mode "all": FP8 forward and FP8 dL/dx; "fwd": FP8 forward, bf16 dL/dx; "bwd": bf16 forward, FP8 dL/dx."""

    @staticmethod
    def forward(ctx, x, W, w8, sw, wt8, swt, mode):
        ctx.save_for_backward(W, wt8, swt)
        ctx.mode = mode
        if mode == "bwd":
            return x @ W.t()
        x8, sx = quant_rows(x)
        return torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, dy):
        W, wt8, swt = ctx.saved_tensors
        if ctx.mode == "fwd":
            return dy @ W, None, None, None, None, None, None
        dy8, sdy = quant_rows(dy)
        return torch._scaled_mm(dy8, wt8.t(), scale_a=sdy, scale_b=swt, out_dtype=torch.bfloat16), None, None, None, None, None, None


def fp8_linear(x, W, w8, sw, wt8, swt, mode="all"):
    shp = x.shape
    return _FP8Linear.apply(x.reshape(-1, shp[-1]), W, w8, sw, wt8, swt, mode).view(*shp[:-1], w8.shape[0])


# ------------------------------------------------------------------ LoRA with the adds in the matmul epilogues
class _LoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, A, B, scale):
        Ab, Bb = A.to(x.dtype), (B * scale).to(x.dtype)
        xa = x @ Ab.t()                                    # [M, k r]
        y = torch.addmm(xa @ Bb.t(), x, W.t())             # x W^T + (x A^T)(s B)^T
        ctx.save_for_backward(x, xa, W, Ab, Bb)
        ctx.scale, ctx.dtypes = scale, (A.dtype, B.dtype)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, xa, W, Ab, Bb = ctx.saved_tensors
        dxa = dy @ Bb                                      # [M, k r]
        dx = torch.addmm(dy @ W, dxa, Ab)                  # dy W + dxa A
        dA = (dxa.t() @ x).to(ctx.dtypes[0])
        dB = ((dy.t() @ xa) * ctx.scale).to(ctx.dtypes[1])
        return dx, None, dA, dB, None


def lora_linear(x, W, A, B, scale):
    """x [..., in] bf16; W [out, in] frozen; A [k r, in], B [out, k r] (block diagonal for fused groups) -> [..., out]."""
    shp = x.shape
    return _LoRALinear.apply(x.reshape(-1, shp[-1]), W, A, B, scale).view(*shp[:-1], W.shape[0])
