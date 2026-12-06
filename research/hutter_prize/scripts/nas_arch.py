"""Architecture search helpers: per-layer MLP widths and a CPU cost model for an fx2-cmix-T Transformer.

Per-layer MLP widths (--mlp-widths of train_scratch.py / score_model.py). Upstream's TransformerConfig has one scalar
d_mlp, so the model is built as usual and every MLP whose width differs from cfg.d_mlp is replaced by a fresh
pysrc.model.MLP built from a copy of the config with that width: upstream's own init for that width (kaiming bounds
depend on the fan-in, which slicing a wider matrix would get wrong) and quantizer scales of the right shape. After that
model.cfg.d_mlp is no longer the width of every block: read the widths with mlp_widths(model). Layers that share an MLP
(mlp_weight_sharing_pattern) must be given the same width. Nothing upstream reads cfg.d_mlp after construction, so
training, state_dict save / load, the optimizers (batched Muon groups matrices by shape) and scoring work unchanged.
Not handled: upstream's exporter and C++ inference (pysrc/export_weights.py, cpp_infer: DMLP = 768 is a constant);
a winning architecture needs that work before it can ship.

CPU cost model (cpu_cost): inference multiply-accumulates per token, and an estimate of the transformer's CPU time
relative to the record, calibrated on upstream's measured per-part cycles (cpp_infer/REPORT.md Sec. 3, shipped model:
int4 x int8 matmuls 253,116 cycles/token, 3 softmax attention layers 149,337, 9 KDA layers 88,406, the rest 18,246).
  matmul MACs    = elements of every weight matrix applied per token (per layer evaluation; embedding lookups are free)
  attention MACs = 2 x window x heads x d_head per softmax layer (scores and value sums over a full window)
  KDA MACs       = 4 x heads x d_head^2 per KDA layer (state decay, delta-rule update, read)
  cycles         = matmul MACs x (253,116 / the record's matmul MACs) + softmax layers x 49,779 x (window x d / (1024 x 192))
                   + KDA layers x 9,823 x (heads x d_head^2 / (3 x 64^2)) + 18,246 x layers x d_model / (12 x 192)
Limits: the C++ MLP down-projection skips inactive relu^2 units, kernels are tuned to 192 / 768, and cache effects are not
modelled, so this ranks arms against the ~1.33x ceiling; the winner's C++ time must be measured.
"""
import dataclasses

REC_CYCLES = dict(matmul=253_116, swa=149_337 / 3, kda=88_406 / 9, other=18_246)  # cpp_infer/REPORT.md Sec. 3
REC_MATMUL_MACS = 5_855_424  # matmul MACs of the record's config (cpu_cost of training_recipes.train_6m; test_nas_arch.py checks it)


def parse_mlp_widths(spec, n_layers):
    """'384,384,768' or a Python expression such as '[384]*4+[768]*8' -> list of n_layers ints"""
    w = eval(spec, {'__builtins__': {}}, {})
    w = [w] * n_layers if isinstance(w, int) else list(w)
    assert len(w) == n_layers and all(isinstance(x, int) and x > 0 for x in w), f'--mlp-widths needs {n_layers} positive ints: {spec}'
    return w


def mlp_widths(model):
    """hidden units of every layer's MLP"""
    return [b.mlp.up.weight.shape[0] for b in model.blocks]


def infer_mlp_widths(state_dict, n_layers):
    """per-layer widths of a saved state dict (keys may carry a '_orig_mod.' prefix)"""
    sd = {k.removeprefix('_orig_mod.'): v for k, v in state_dict.items()}
    return [sd[f'blocks.{l}.mlp.up.weight'].shape[0] for l in range(n_layers)]


def apply_mlp_widths(model, widths):
    """give layer l an MLP of widths[l] hidden units (see the module docstring); returns the model"""
    from pysrc.model import MLP
    cfg = model.cfg
    pat = cfg.mlp_weight_sharing_pattern
    assert len(widths) == cfg.n_layers, (len(widths), cfg.n_layers)
    w_of = {}
    for l, w in enumerate(widths):
        assert w_of.setdefault(pat[l], w) == w, f'layers sharing MLP {pat[l]} need one width'
    dev = next(model.parameters()).device
    new = {}
    for l, b in enumerate(model.blocks):
        i = pat[l]
        if i not in new:
            new[i] = b.mlp if w_of[i] == b.mlp.up.weight.shape[0] else MLP(dataclasses.replace(cfg, d_mlp=w_of[i])).to(dev)
        b.mlp = new[i]
    return model


def cpu_cost(model):
    """dict(params, matmul_macs, attn_macs, kda_macs, macs, cycles) per token of CPU inference (module docstring)"""
    cfg = model.cfg
    params = sum(q.numel() for q in model.parameters())
    mm = sum(q.numel() for n, q in model.named_parameters()
             if q.dim() >= 2 and not n.startswith(('embedding.', 'value_embeddings.', 'blocks.')))
    mm += sum(q.numel() for b in model.blocks for q in b.parameters() if q.dim() >= 2)  # shared weights count per use
    kimi = [bool(cfg.kimi_linear and cfg.kimi_linear[cfg.attention_weight_sharing_pattern[l]]) for l in range(cfg.n_layers)]
    mult = [1 if k else (cfg.window_size_multipliers[cfg.attention_weight_sharing_pattern[l]] if cfg.window_size_multipliers else 1)
            for l, k in enumerate(kimi)]
    d_att = cfg.n_query_heads * cfg.d_head
    swa_units = sum(cfg.window_size * m * d_att for k, m in zip(kimi, mult) if not k)  # window x width per softmax layer
    kda_units = sum(kimi) * cfg.kimi_linear_n_heads * cfg.kimi_linear_d_head ** 2
    cycles = (mm * REC_CYCLES['matmul'] / REC_MATMUL_MACS + swa_units / (1024 * 192) * REC_CYCLES['swa']
              + kda_units / (3 * 64 ** 2) * REC_CYCLES['kda'] + REC_CYCLES['other'] * cfg.n_layers * cfg.d_model / (12 * 192))
    return dict(params=params, matmul_macs=mm, attn_macs=2 * swa_units, kda_macs=4 * kda_units,
                macs=mm + 2 * swa_units + 4 * kda_units, cycles=cycles)


def cpu_recipe_config(recipe='training_recipes.train_6m'):
    """fxmodel.recipe_config on a machine without a GPU (the recipe's torch.cuda.set_device call is stubbed)"""
    import torch
    from fxmodel import recipe_config
    saved = torch.cuda.set_device
    torch.cuda.set_device = lambda *a, **k: None
    try:
        return recipe_config(recipe)
    finally:
        torch.cuda.set_device = saved
