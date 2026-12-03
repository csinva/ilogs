"""Exact-math speedups for fx2-cmix-T's transformer training on one H100 (applied as patches; upstream files untouched).

pack_micro_batches: the upstream recipe on 8 GPUs runs 8 micro batches of 131,072 positions per optimizer step. On one
GPU we run the same 8 micro batches (same articles, same padding) but concatenate G of them into one sequence of
G x 131,072 positions, so every kernel launch covers G times more tokens. This changes nothing in the math:
  - every article is its own document: flash-attn varlen (sliding window), the KDA linear attention and its causal
    convolutions all take cu_seqlens and reset at every document boundary, and each segment's padding stays its own
    (masked) document;
  - the loss is a sum over unmasked tokens, divided by the same gradient_accumulation_steps as upstream;
  - RoPE: upstream builds sin/cos (in bf16) from absolute positions 0..131071 of the micro batch. tile_rope makes the
    packed sequence use the 131,072-row table repeated G times, so every token gets bit-identical sin/cos values.
Only the floating-point summation order of gradients across tokens changes.
"""
import torch

import pysrc.model as M
from pysrc.data import MicroBatch

SEGMENT = 131072
_orig_make_rope_args = M.make_rope_args


def tile_rope(segment: int = SEGMENT) -> None:
    def make_rope_args(sequence_length, cfg, device):
        if sequence_length <= segment:
            return _orig_make_rope_args(sequence_length=sequence_length, cfg=cfg, device=device)
        assert sequence_length % segment == 0, sequence_length
        a = _orig_make_rope_args(sequence_length=segment, cfg=cfg, device=device)
        if a is None:
            return None
        k = sequence_length // segment
        return M.RoPEArgs(sines=a.sines.repeat(k, 1), cosines=a.cosines.repeat(k, 1))
    M.make_rope_args = make_rope_args


@torch.no_grad()
def batched_muon_step(opt: torch.optim.Muon) -> None:
    """Same update as torch.optim.Muon.step (torch 2.12 _single_tensor_muon, which loops over matrices one by one),
    with matrices of equal shape stacked so each Newton-Schulz iteration is one batched matmul instead of one per
    matrix. Per matrix: buf.lerp_(g, 1-mu); u = g.lerp(buf, mu) (nesterov); u = NS5(u) in bf16 with u /= ||u||_F
    (clamped at eps) on the wide orientation; p *= 1 - lr*wd; p -= adjusted_lr * u. Momentum buffers live in
    opt.state[p]['momentum_buffer'] exactly as in torch, so checkpoints stay interchangeable."""
    from torch.optim._muon import _adjust_lr
    for group in opt.param_groups:
        lr, wd, mu = float(group['lr']), group['weight_decay'], group['momentum']
        a, b, c = group['ns_coefficients']
        assert group['nesterov']
        by_shape: dict = {}
        for p in group['params']:
            if p.grad is None:
                continue
            st = opt.state[p]
            if 'momentum_buffer' not in st:
                st['momentum_buffer'] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
            by_shape.setdefault(tuple(p.shape), []).append(p)
        for shape, ps in by_shape.items():
            grads = [p.grad for p in ps]
            bufs = [opt.state[p]['momentum_buffer'] for p in ps]
            torch._foreach_lerp_(bufs, grads, 1 - mu)
            u = torch.stack(torch._foreach_lerp(grads, bufs, mu)).bfloat16()
            tall = shape[0] > shape[1]
            if tall:
                u = u.transpose(1, 2)
            u = u / u.norm(dim=(1, 2), keepdim=True).clamp(min=group['eps'])
            for _ in range(group['ns_steps']):
                gram = u @ u.transpose(1, 2)
                upd = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                u = torch.baddbmm(u, upd, u, beta=a)
            if tall:
                u = u.transpose(1, 2)
            adj = _adjust_lr(lr, group['adjust_lr_fn'], ps[0].shape)
            torch._foreach_mul_(ps, 1 - lr * wd)
            torch._foreach_add_(ps, list(u.to(ps[0].dtype).unbind(0)), alpha=-adj)  # exact upcast, as torch's add_ promotes


def use_batched_muon(optimizers) -> None:
    """make Optimizers.step() call batched_muon_step for its Muon (optimizers is pysrc.optimizer.Optimizers)"""
    muon = optimizers.second_order
    assert isinstance(muon, torch.optim.Muon)
    muon.step = lambda closure=None: batched_muon_step(muon)


def pack_micro_batches(micro_batches: list, group: int) -> list:
    """concatenate consecutive groups of `group` micro batches along the position axis"""
    if group <= 1:
        return micro_batches
    out = []
    for i in range(0, len(micro_batches), group):
        g = micro_batches[i:i + group]
        L = g[0].input_tokens.shape[1]
        assert all(m.input_tokens.shape[1] == L for m in g) and L == SEGMENT
        cs = [g[0].cumulative_sequence_lengths]
        for j, m in enumerate(g[1:], start=1):
            cs.append(m.cumulative_sequence_lengths[:, 1:] + j * L)
        out.append(MicroBatch(
            input_tokens=torch.cat([m.input_tokens for m in g], 1),
            output_tokens=torch.cat([m.output_tokens for m in g], 1),
            loss_mask=torch.cat([m.loss_mask for m in g], 1),
            priors=torch.cat([m.priors for m in g], 1),
            cumulative_sequence_lengths=torch.cat(cs, 1),
        ))
    return out
