"""Check fastpath.batched_muon_step against torch.optim.Muon on the 6m model's matrix shapes (random data, 3 steps)."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location('fp', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fastpath.py'))
torch.manual_seed(0)
shapes = [(192, 192)] * 24 + [(768, 192)] * 12 + [(192, 768)] * 12 + [(64, 192)] * 9 + [(192, 16)] * 6
def make():
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(s, device='cuda') * 0.05) for s in shapes]
pa, pb = make(), make()
kw = dict(lr=5e-4, weight_decay=0.1, momentum=0.95, adjust_lr_fn='match_rms_adamw')
oa, ob = torch.optim.Muon(pa, **kw), torch.optim.Muon(pb, **kw)
# fastpath imports pysrc; load only the function we need
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fastpath.py')).read()
ns = {}; exec(src.split('import pysrc.model')[0] + src[src.index('@torch.no_grad()'):src.index('def use_batched_muon')], ns)
for step in range(3):
    g = [torch.randn(s, device='cuda') for s in shapes]
    for p, x in zip(pa, g): p.grad = x.clone()
    for p, x in zip(pb, g): p.grad = x.clone()
    oa.step(); ns['batched_muon_step'](ob)
    d = max((x - y).abs().max().item() for x, y in zip(pa, pb))
    rel = max(((x - y).abs().max() / (x - x.detach() + 1e-30 + x).abs().max()).item() for x, y in zip(pa, pb))
    upd = max((x.detach() - y.detach()).abs().max().item() for x, y in zip(pa, make()))
    nbit = sum(int((x != y).sum()) for x, y in zip(pa, pb)); tot = sum(x.numel() for x in pa)
    print(f'step {step}: max |diff| {d:.3e} (total update so far max {upd:.3e}); elements differing {nbit}/{tot}')
