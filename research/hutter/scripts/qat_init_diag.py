"""Why is QAT from models/6m.tch at loss ~2.2 after scale initialisation? Loads the quantize recipe with 6m.tch (as the
recipe does, non-strict), prints missing / unexpected keys, then the loss of one data-5 micro batch (nats/token) for:
the shipped QAT checkpoint (6m-q4-fp32), 6m.tch before scale init, and after init (as qat_train.py does it)."""
import os, sys
import torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qat_compile_fix; qat_compile_fix.apply(['pre'])
import fastloader, fastpath
from fxmodel import load_recipe_model
import pysrc.model as M
from pysrc.model import InitializeScales
dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
R = '/data20/chandan.singh/hutter/data-5'
kw = dict(tokens_filename=f'{R}/ppmd-bytes.uint8', priors_filename=f'{R}/ppmd-probs.float16',
          article_boundaries_filename=f'{R}/article-boundaries.int32', mmap=True, epochs=1, micro_batch_tokens=131072,
          gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1)
it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=2, slots=4))
batches = [next(it) for _ in range(20)]
mb = batches[0].micro_batches[0]
def L(m, **k):
    with torch.no_grad():
        return float(m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                       cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None, **k)) / float(mb.loss_mask.sum())
q = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True).train()
print('shipped QAT checkpoint, quantize recipe: loss', round(L(q), 4), flush=True)
del q
sd = torch.load('models/6m.tch', map_location=dev)
m = load_recipe_model('training_recipes.quantize', 'models/6m.tch', dev, force_strict=False).train()
mk = set(m.state_dict()); sk = set(sd)
print('missing (in model, not in 6m.tch):', len(mk - sk), sorted(mk - sk)[:8], flush=True)
print('unexpected (in 6m.tch, not in model):', len(sk - mk), sorted(sk - mk)[:8], flush=True)
print('scale params zero before init:', sum(int((p == 0).all()) for n, p in m.named_parameters() if n.endswith('.scale')), flush=True)
print('6m.tch before scale init: loss', round(L(m), 4), flush=True)
with torch.no_grad():
    L(m, initialize_scales=InitializeScales(weight_steps=1, activation_steps=None))
    isc = InitializeScales(weight_steps=None, activation_steps=16 * 8)
    for b in batches[1:17]:
        for x in b.micro_batches:
            m(input_tokens=x.input_tokens, priors=x.priors, loss_mask=x.loss_mask, output_tokens=x.output_tokens,
              cumulative_sequence_lengths=x.cumulative_sequence_lengths, override_window_size=None, initialize_scales=isc)
print('6m.tch after scale init (16 steps): loss', round(L(m), 4), flush=True)
# compare initialised scales with the shipped ones by kind
q = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
qs = dict(q.named_parameters())
for kind in ('quantize_weight.scale', 'quantize_activation.scale'):
    r = [float((p.float().mean() / qs[n].float().mean())) for n, p in m.named_parameters() if n.endswith(kind) and n in qs]
    print(kind, 'init / shipped mean ratio: median', round(sorted(r)[len(r) // 2], 3), 'min', round(min(r), 3), 'max', round(max(r), 3), flush=True)
os._exit(0)
