"""Per-module check of torch.compile (inductor) against eager for the quantized (QAT) fx2-cmix-T model.

Runs one fixed micro batch through the quantize recipe (shipped weights) in eager mode while recording the inputs of every
Quantize and CastedLinear module; then calls each module on its recorded input eagerly and compiled, and prints how much
the outputs differ (max abs, fraction of elements that differ), worst modules first, with the module's quantization
config. Run from the upstream work dir:  python qat_compile_diag2.py --data DIR
"""
import argparse, os, sys
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath
from fxmodel import load_recipe_model
import pysrc.model as M
import torch._inductor.config as ic

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--top', type=int, default=25)
args = p.parse_args()
ic.emulate_precision_casts = True
dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
model.train()
kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
          micro_batch_tokens=131072, gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None,
          device=dev, rank=0, world_size=1)
it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=1, slots=1))
mb = next(it).micro_batches[0]

rec = {}
names = {m: n for n, m in model.named_modules()}
mods = [m for m in model.modules() if type(m).__name__ in ('Quantize', 'CastedLinear')]


def hook(m, a, k):
    if m not in rec:
        rec[m] = (tuple(x.detach().clone() if torch.is_tensor(x) else x for x in a),
                  {kk: (v.detach().clone() if torch.is_tensor(v) else v) for kk, v in k.items()})


hs = [m.register_forward_pre_hook(hook, with_kwargs=True) for m in mods]
with torch.no_grad():
    model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
          cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
for h in hs:
    h.remove()
print(f'recorded {len(rec)} modules', flush=True)
rows = []
with torch.no_grad():
    for m, (a, k) in rec.items():
        e = m(*a, **k)
        c = torch.compile(m.forward)(*a, **k)
        torch._dynamo.reset()
        if not torch.is_tensor(e):
            continue
        d = (e.float() - c.float()).abs()
        q = getattr(m, 'quant', None)
        rel = float(d.norm() / e.float().norm().clamp_min(1e-30))
        rows.append((rel, float((d > 0).float().mean()), float(d.max()), names.get(m, '?'), type(m).__name__,
                     tuple(a[0].shape) if a and torch.is_tensor(a[0]) else None, str(a[0].dtype) if a and torch.is_tensor(a[0]) else '',
                     None if q is None else (q.buckets, q.block_size, str(q.scale_dtype), str(q.arithmetic_dtype), q.epsilon)))
rows.sort(reverse=True)
print(f'{sum(r[1] > 0 for r in rows)} of {len(rows)} modules differ', flush=True)
for kind in ('Quantize', 'CastedLinear'):
    rk = [r for r in rows if r[4] == kind]
    print(f'--- {kind}: {len(rk)} modules, median rel err {sorted(r[0] for r in rk)[len(rk) // 2]:.2e}', flush=True)
    for r in rk[:args.top]:
        print(f'rel {r[0]:.2e} frac {r[1]:.2e} max {r[2]:.2e}  {r[3]:58s} in {r[5]} {r[6]} quant {r[7]}', flush=True)
os._exit(0)
