"""Does a compiled weight Quantize module of the QAT model put weights on the int4 grid? For the first few weight
quantizers: distinct levels per row (eager / compiled), relative distance of the compiled output to the eager output and
to the unquantized weight. Also each fix of qat_compile_fix.py. Run from the upstream work dir."""
import os, sys
import torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import load_recipe_model
import pysrc.model as M
import torch._inductor.config as ic
ic.emulate_precision_casts = True
dev = torch.device('cuda'); torch.cuda.set_device(0)
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
qs = [(n, m) for n, m in model.named_modules() if type(m).__name__ == 'Quantize' and n.endswith('quantize_weight')][:4]
lin = {n: m for n, m in model.named_modules()}
def stats(tag, f):
    for n, q in qs:
        w = lin[n.rsplit('.', 1)[0]].weight.detach()
        with torch.no_grad():
            e = q(w, None, False); c = f(q)(w, None, False)
        lv = lambda x: float(torch.tensor([len(torch.unique(r)) for r in x.reshape(-1, x.shape[-1])[:16]]).float().mean())
        rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
        print(f'{tag:14s} {n:52s} levels eager {lv(e):5.1f} compiled {lv(c):6.1f}  |c-e|/|e| {rel(c, e):.2e}  |c-w|/|w| {rel(c, w):.2e}  |e-w|/|w| {rel(e, w):.2e}', flush=True)
        torch._dynamo.reset()
stats('compiled', lambda q: torch.compile(q.forward))
stats('aot_eager', lambda q: torch.compile(q.forward, backend='aot_eager'))
import pysrc.quantization as Q
f0 = Q.QuantizeFunction.forward
for fx in ('div', 'cast'):
    import qat_compile_fix; Q.QuantizeFunction.forward = f0; qat_compile_fix.apply([fx])
    stats('fix ' + fx, lambda q: torch.compile(q.forward))
Q.QuantizeFunction.forward = f0
os._exit(0)
