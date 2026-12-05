"""Per-pass adapters for looped fx2-cmix-T transformers.

A looped model (n_layers > number of unique blocks, via the config's weight sharing patterns) runs the same block
weights several times. Here chosen layer evaluations get their own small bottleneck MLP, added to the block's output:
    out = block(x) + B relu^2(A rms_norm(x)),   A: r x d_model, B: d_model x r (initialised to 0)
so a pass can differ from the other uses of its block at 2 d_model r parameters (r = 64: 24,576 parameters, 12 KB int4
counted twice). B = 0 makes the model at initialisation identical to the plain looped model. The adapters are
registered on their Block (A, B are 2-D, so pysrc.optimizer puts them in Muon with the other block matrices).
"""
import torch
from torch import nn

import pysrc.model as M

_installed = False


def install():
    global _installed
    if _installed:
        return
    orig = M.Block.forward

    def forward(self, x, *a, **k):
        out = orig(self, x, *a, **k)
        ad = getattr(self, 'pass_adapter', None)
        if ad is not None:
            h = M.rms_norm(x)
            h = torch.relu(nn.functional.linear(h, ad[0].type_as(h))).square()
            out = out + nn.functional.linear(h, ad[1].type_as(h))
        return out

    M.Block.forward = forward
    _installed = True


def repeated_layers(cfg):
    """layer evaluations whose attention block was already used by an earlier layer"""
    seen, out = set(), []
    for l, a in enumerate(cfg.attention_weight_sharing_pattern):
        if a in seen:
            out.append(l)
        seen.add(a)
    return out


def add(model, spec: str):
    """spec 'repeats:R' (every repeated evaluation) or 'L1,L2,...:R' (explicit layers); returns the layers"""
    install()
    where, _, r = spec.partition(':')
    r = int(r)
    layers = repeated_layers(model.cfg) if where == 'repeats' else (
        list(range(model.cfg.n_layers)) if where == 'all' else [int(x) for x in where.split(',')])
    d = model.cfg.d_model
    dev = next(model.parameters()).device
    for l in layers:
        A = nn.Parameter(torch.randn(r, d, device=dev) / d ** 0.5)
        B = nn.Parameter(torch.zeros(d, r, device=dev))
        model.blocks[l].pass_adapter = nn.ParameterList([A, B])
    return layers
