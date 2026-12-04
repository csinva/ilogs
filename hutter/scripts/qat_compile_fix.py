"""Source patches of pysrc.quantization.QuantizeFunction.forward that make its math survive torch.compile (inductor).
  cast: round the scale to bf16 through a bit-level view (inductor may drop a plain .to(bf16).to(fp32) round trip)
  bits: round the scale to bf16 with integer ops on its fp32 bits (round to nearest even), which inductor cannot fold:
        under torch.compile the plain .to(bf16).type_as(fp32) round trip is dropped, so compiled QAT quantized with the
        fp32 scale (every element off the shipped grid; loss +2.4%), found by qat_compile_diag4.py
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


def apply(fixes):
    src = textwrap.dedent(inspect.getsource(Q.QuantizeFunction.forward))
    if 'cast' in fixes:
        old = "scale = scale.to(quant.scale_dtype).type_as(blocks)"
        assert src.count(old) == 1
        src = src.replace(old, "scale = _bf16_round(scale.type_as(blocks)) if quant.scale_dtype == torch.bfloat16 else scale.to(quant.scale_dtype).type_as(blocks)")
    if 'bits' in fixes:
        old = "scale = scale.to(quant.scale_dtype).type_as(blocks)"
        assert src.count(old) == 1
        src = src.replace(old, "scale = _bf16_round_bits(scale.type_as(blocks)) if quant.scale_dtype == torch.bfloat16 else scale.to(quant.scale_dtype).type_as(blocks)")
    if 'div' in fixes:
        old = "scaled_blocks = blocks / scale"
        assert src.count(old) == 1
        src = src.replace(old, "scaled_blocks = torch.div(blocks, scale, rounding_mode=None)")
    ns = {}
    exec(compile(src, '<patched QuantizeFunction.forward>', 'exec'), dict(Q.__dict__, _bf16_round=_bf16_round, _bf16_round_bits=_bf16_round_bits), ns)
    Q.QuantizeFunction.forward = staticmethod(ns['forward'])
