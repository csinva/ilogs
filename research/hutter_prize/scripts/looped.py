"""Looped fx2-cmix-T transformer: after the normal 12-layer pass, run a chosen list of the SAME blocks again (shared
weights), each second-pass step gated:  x <- x + g_j * (block_l(x) - x),  g_j a per-channel vector (d_model params).

With every g_j = 0 (the init) the looped model computes exactly what the base model computes, so fine-tuning starts
from the shipped model. Added parameters: len(loop_layers) x d_model (12 x 192 = 2,304 for a full second pass, about
1.2 KB in bf16, against 2.93 MB of compressed weights). Cost: each looped layer is one more block evaluation per token
in the CPU decoder.

Implementation: Transformer.compute_last_activation is upstream's own source with the second pass inserted right
before the final rms_norm (source transform, so every other line stays upstream's). The second pass uses no U-net
skips, and the same token / prior / value embeddings, rope tables, window and cu_seqlens as the first.
"""
import inspect
import textwrap

import torch
from torch import nn

import pysrc.model as M
import pysrc.optimizer as O

_SECOND_PASS = '''
        loop_layers = getattr(self, "loop_layers", None)
        if loop_layers:
            for j, layer in enumerate(loop_layers):
                y = self.maybe_checkpoint(
                    self.blocks[layer],
                    x,
                    cumulative_sequence_lengths=cumulative_sequence_lengths,
                    rope_args=rope_args,
                    token_embeddings=token_embeddings,
                    prior_embeddings=prior_embeddings,
                    value_embedding=value_embeddings_by_layer[layer],
                    window_size=window_size,
                    flex_attention_block_mask=flex_attention_block_mask,
                    initialize_scales=initialize_scales,
                )
                x = x + self.loop_gates[j].to(x.dtype) * (y - x)

'''
_patched = False


def patch() -> None:
    """install the looped compute_last_activation on pysrc.model.Transformer (inactive unless a model has
    loop_layers) and make pysrc.optimizer.make_optimizers put loop_gates into the AdamW group"""
    global _patched
    if _patched:
        return
    src = textwrap.dedent(inspect.getsource(M.Transformer.compute_last_activation))
    anchor = '    x = rms_norm(x)\n\n    return x\n'
    assert src.count(anchor) == 1
    src = src.replace(anchor, textwrap.dedent(_SECOND_PASS).replace('\n', '\n    ').rstrip(' ') + anchor)
    ns = {}
    exec(compile(src, '<looped compute_last_activation>', 'exec'), M.__dict__, ns)
    M.Transformer.compute_last_activation = ns['compute_last_activation']

    osrc = inspect.getsource(O.make_optimizers)
    a2 = '    adamw_parameters += model.unembedding.parameters()\n'
    assert osrc.count(a2) == 1
    osrc = osrc.replace(a2, a2 + '    if getattr(model, "loop_gates", None) is not None:\n'
                                 '        adamw_parameters += [model.loop_gates]\n')
    ns = {}
    exec(compile(osrc, '<looped make_optimizers>', 'exec'), O.__dict__, ns)
    O.make_optimizers = ns['make_optimizers']
    import pysrc.train as T
    T.make_optimizers = ns['make_optimizers']
    _patched = True


def add_loop(model: M.Transformer, loop_layers: list[int]) -> M.Transformer:
    """give an (already built) Transformer a gated second pass over loop_layers, gates initialised to 0"""
    patch()
    model.loop_layers = list(loop_layers)
    p = next(model.parameters())
    model.loop_gates = nn.Parameter(torch.zeros(len(loop_layers), model.cfg.d_model, dtype=torch.float32,
                                                device=p.device))
    return model
