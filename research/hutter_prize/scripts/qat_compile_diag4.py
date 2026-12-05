"""Which scale does the compiled weight quantizer use? For one weight Quantize module: per row, the ratio compiled/eager
over nonzero entries (constant per row = a different scale), the stored scale parameter, and whether the compiled
output equals the eager formula evaluated with another scale (row-shifted, fp32 unrounded, or the abs of the scale).
Run from the upstream work dir."""
import os, sys
import torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import load_recipe_model
import pysrc.model as M
import torch._inductor.config as ic
ic.emulate_precision_casts = True
dev = torch.device('cuda'); torch.cuda.set_device(0)
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
if len(sys.argv) > 1:
    import qat_compile_fix; qat_compile_fix.apply(sys.argv[1].split(','))
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
mods = dict(model.named_modules())
n = 'blocks.0.attention.query_projection'
q, w = mods[n + '.quantize_weight'], mods[n].weight.detach()
print('weight', tuple(w.shape), w.dtype, 'scale', tuple(q.scale.shape), q.scale.dtype, 'quant', q.quant, flush=True)
with torch.no_grad():
    e = q(w, None, False); c = torch.compile(q.forward)(w, None, False)
    s = q.scale.view(-1).float()
    E, C = e.reshape(-1, q.quant.block_size).float(), c.reshape(-1, q.quant.block_size).float()
    W = w.reshape(-1, q.quant.block_size).float()
    nz = (E != 0) & (C != 0)
    r = torch.where(nz, C / E, torch.nan)
    print('rows', E.shape[0], 'ratio c/e per row: first 6 medians', [round(float(x), 4) for x in r.nanmedian(1).values[:6]],
          'spread within rows (max-min) first 6', [round(float(x), 4) for x in (r.nan_to_num(1).amax(1) - r.nan_to_num(1).amin(1))[:6]], flush=True)
    # step size actually used per row: smallest positive gap between distinct values
    def step(X):
        out = []
        for row in X[:6]:
            u = torch.unique(row); out.append(float((u[1:] - u[:-1]).min()))
        return out
    print('eager step', [f'{x:.5g}' for x in step(E)], 'compiled step', [f'{x:.5g}' for x in step(C)], flush=True)
    print('scale param', [f'{x:.5g}' for x in s[:6].tolist()], 'bf16', [f'{x:.5g}' for x in s[:6].bfloat16().float().tolist()], flush=True)
    for tag, sc in [('scale bf16', s.bfloat16().float()), ('scale fp32', s), ('scale |.|', s.abs()),
                    ('scale shift+1', s.roll(1)), ('scale shift-1', s.roll(-1)), ('scale sorted', s.sort().values)]:
        F = (W / sc[:, None]).round().clamp(q.quant.qmin, q.quant.qmax) * sc[:, None]
        print(f'{tag:14s} matches eager {float((F == E).float().mean()):.4f} compiled {float((F == C).float().mean()):.4f}', flush=True)
    # per-column instead of per-row scaling (transposed blocks)?
    Wt = w.float().t().reshape(-1, q.quant.block_size)
    F = ((Wt / s[:, None]).round().clamp(q.quant.qmin, q.quant.qmax) * s[:, None]).reshape(w.shape[1], w.shape[0]).t()
    print(f'transposed     matches compiled {float((F.reshape(C.shape) == C).float().mean()):.4f}', flush=True)
os._exit(0)
