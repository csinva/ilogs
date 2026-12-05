"""Source patches of pysrc.quantization.QuantizeFunction.forward that make its math survive torch.compile (inductor).
  cast: round the scale to bf16 through a bit-level view (inductor may drop a plain .to(bf16).to(fp32) round trip)
  pre:  round the scale parameter to bf16 (bf16_round_op) before Quantize.forward hands it to QuantizeFunction, whose
        source stays untouched (dynamo traces it as before); its own .to(bf16) is then exact even if inductor drops it
  op:   round the scale to bf16 in a custom op (torch.library) that inductor cannot see into, with an identity backward
        (straight through, like the eager .to(bf16) round trip): same values as eager, gradients kept, no graph break
  bits: round the scale to bf16 with integer ops on its fp32 bits (round to nearest even), which inductor cannot fold:
        under torch.compile the plain .to(bf16).type_as(fp32) round trip is dropped, so compiled QAT quantized with the
        fp32 scale (every element off the shipped grid; loss +2.4%), found by a per-module diagnostic (qat_compile_diag4.py, removed; see git history)
  div:  compute blocks / scale as a true division kept by an explicit float64-free formulation (x / s, not x * (1/s))
"""
import inspect, textwrap
import torch
import pysrc.quantization as Q


def _bf16_round(x):
    return x.to(torch.bfloat16).view(torch.int16).view(torch.bfloat16).to(x.dtype)


def _bf16_round_bits(x):
    b = x.float().contiguous().view(torch.int32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536  # round to nearest even at bit 16, clear the low half
    return b.view(torch.float32).to(x.dtype)


@torch.library.custom_op('fxfix::bf16_round', mutates_args=())
def bf16_round_op(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(x.dtype)


@bf16_round_op.register_fake
def _(x):
    return torch.empty_like(x)


bf16_round_op.register_autograd(lambda ctx, g: g)


def _quantize_forward_pre(self, input, initialize_scales_steps, return_ints):
    assert self.quant.block_size is not None
    blocks = self.reshape_input(input)
    if initialize_scales_steps is not None:
        self.initialize_scale(blocks, steps=initialize_scales_steps)
        return input
    scale = self.scale.view(-1)
    if self.quant.scale_dtype == torch.bfloat16:
        scale = bf16_round_op(scale)
    fake_quantized = Q.QuantizeFunction.apply(blocks, scale, self.quant, return_ints)
    return fake_quantized.view(input.shape)


def apply(fixes):
    if 'pre' in fixes:
        Q.Quantize.forward = _quantize_forward_pre
        fixes = [f for f in fixes if f != 'pre']
        if not fixes:
            return
    src = textwrap.dedent(inspect.getsource(Q.QuantizeFunction.forward))
    if 'cast' in fixes:
        old = "scale = scale.to(quant.scale_dtype).type_as(blocks)"
        assert src.count(old) == 1
        src = src.replace(old, "scale = _bf16_round(scale.type_as(blocks)) if quant.scale_dtype == torch.bfloat16 else scale.to(quant.scale_dtype).type_as(blocks)")
    if 'op' in fixes:
        old = "scale = scale.to(quant.scale_dtype).type_as(blocks)"
        assert src.count(old) == 1
        src = src.replace(old, "scale = bf16_round_op(scale.type_as(blocks)) if quant.scale_dtype == torch.bfloat16 else scale.to(quant.scale_dtype).type_as(blocks)")
    if 'bits' in fixes:
        old = "scale = scale.to(quant.scale_dtype).type_as(blocks)"
        assert src.count(old) == 1
        src = src.replace(old, "scale = _bf16_round_bits(scale.type_as(blocks)) if quant.scale_dtype == torch.bfloat16 else scale.to(quant.scale_dtype).type_as(blocks)")
    if 'div' in fixes:
        old = "scaled_blocks = blocks / scale"
        assert src.count(old) == 1
        src = src.replace(old, "scaled_blocks = torch.div(blocks, scale, rounding_mode=None)")
    ns = {}
    exec(compile(src, '<patched QuantizeFunction.forward>', 'exec'), dict(Q.__dict__, _bf16_round=_bf16_round, _bf16_round_bits=_bf16_round_bits, bf16_round_op=bf16_round_op), ns)
    Q.QuantizeFunction.forward = staticmethod(ns['forward'])
