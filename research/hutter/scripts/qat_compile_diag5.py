"""Per-parameter gradients of the QAT model, eager vs compiled (inductor), on one fixed micro batch, after a fix from
qat_compile_fix.py (argv[1], e.g. pre). Prints the global norms and the parameters with the largest relative gradient
difference, and the share of the squared gradient norm by parameter kind. Run from the upstream work dir."""
import os, sys
import torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath
from fxmodel import load_recipe_model
import pysrc.model as M
import torch._inductor.config as ic
if len(sys.argv) > 1:
    import qat_compile_fix; qat_compile_fix.apply(sys.argv[1].split(','))
ic.emulate_precision_casts = True
dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
model.train()
R = '/data20/chandan.singh/hutter/data-5'
kw = dict(tokens_filename=f'{R}/ppmd-bytes.uint8', priors_filename=f'{R}/ppmd-probs.float16',
          article_boundaries_filename=f'{R}/article-boundaries.int32', mmap=True, epochs=1, micro_batch_tokens=131072,
          gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1)
it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=1, slots=1))
mb = next(it).micro_batches[0]
def grads(m):
    model.zero_grad(set_to_none=True)
    l = m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
          cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    l.backward()
    return float(l), {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
le, ge = grads(model)
lc, gc = grads(torch.compile(model))
nrm = lambda g: float(sum(v.pow(2).sum() for v in g.values()) ** 0.5)
print(f'loss eager {le:.3f} compiled {lc:.3f}; grad norm eager {nrm(ge):.1f} compiled {nrm(gc):.1f}; params eager {len(ge)} compiled {len(gc)}', flush=True)
rows = []
for n in ge:
    a, b = ge[n], gc.get(n)
    if b is None:
        rows.append((float('inf'), n, float(a.norm()), 0.0)); continue
    rows.append((float((a - b).norm() / a.norm().clamp_min(1e-30)), n, float(a.norm()), float(b.norm())))
rows.sort(reverse=True)
for r in rows[:20]:
    print(f'rel {r[0]:.2e}  |g| eager {r[2]:.3e} compiled {r[3]:.3e}  {r[1]}', flush=True)
kind = lambda n: 'scale' if n.endswith('.scale') else n.split('.')[-1]
tot = {}
for n, v in ge.items():
    tot[kind(n)] = tot.get(kind(n), 0) + float(v.pow(2).sum())
print('share of squared grad norm (eager):', {k: round(v / sum(tot.values()), 4) for k, v in sorted(tot.items(), key=lambda t: -t[1])[:8]}, flush=True)
print('median rel diff', sorted(r[0] for r in rows)[len(rows) // 2], flush=True)
os._exit(0)
