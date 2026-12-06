"""CPU-only checks of nas_arch (per-layer MLP widths, CPU cost model). Run from the upstream work dir:
  cd /data20/chandan.singh/hutter/train/fx2-cmix-T && CUDA_VISIBLE_DEVICES= \
    /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/test_nas_arch.py
Checks: (1) the record's config gives the calibration constants (5,897,145 params, REC_MATMUL_MACS, the measured cycles
within 1%); (2) a small softmax-only model (sdpa attention, so it runs without a GPU) with widths 64/128/768/256 has the
expected parameter count, trains one step, and its state dict reloads into a model rebuilt with the widths inferred from
the checkpoint, with the same loss; (3) widths equal to d_mlp leave the model untouched; (4) layers sharing an MLP must
agree; (5) a weight-quantized MLP gets scales of its own width. The GPU paths (KDA, flash attention, torch.compile,
batched Muon, resume) are covered by the smoke run in sweeps/n01.txt's header.
"""
import dataclasses, io, os, sys
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nas_arch
from pysrc.model import Transformer

cfg = nas_arch.cpu_recipe_config()
c = nas_arch.cpu_cost(Transformer(cfg))
assert c['params'] == 5_897_145 and c['matmul_macs'] == nas_arch.REC_MATMUL_MACS, c
assert abs(c['cycles'] / 509_105 - 1) < 0.01, c
print('1 ok: record config', c)

W = [64, 128, 768, 256]
tiny = dataclasses.replace(cfg, n_layers=4, attention_weight_sharing_pattern=[0, 1, 2, 3], mlp_weight_sharing_pattern=[0, 1, 2, 3],
                           kimi_linear=None, attention_implementation='sdpa', max_variable_sequence_length=None)
torch.manual_seed(0)
base = Transformer(tiny)
n_base = sum(q.numel() for q in base.parameters())
m = nas_arch.apply_mlp_widths(Transformer(tiny), W)
assert nas_arch.mlp_widths(m) == W
assert sum(q.numel() for q in m.parameters()) == n_base + 2 * tiny.d_model * (sum(W) - 4 * tiny.d_mlp)
x = torch.randint(0, 205, (2, 64)); pri = torch.rand(2, 64, 205).softmax(-1)
kw = dict(input_tokens=x, priors=pri, loss_mask=torch.ones(2, 64, dtype=torch.bool), output_tokens=x,
          cumulative_sequence_lengths=None, override_window_size=None)
opt = torch.optim.SGD(m.parameters(), lr=1e-3)
l0 = m(**kw); l0.backward()
assert all(b.mlp.up.weight.grad is not None and b.mlp.up.weight.grad.shape == (w, tiny.d_model) for b, w in zip(m.blocks, W))
opt.step(); m.eval()
with torch.no_grad():
    l1 = m(**kw)
buf = io.BytesIO(); torch.save({'_orig_mod.' + k: v for k, v in m.state_dict().items()}, buf); buf.seek(0)
sd = torch.load(buf)
m2 = nas_arch.apply_mlp_widths(Transformer(tiny), nas_arch.infer_mlp_widths(sd, tiny.n_layers))
m2.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in sd.items()}, strict=True); m2.eval()
with torch.no_grad():
    l2 = m2(**kw)
assert torch.equal(l1, l2), (l1, l2)
print(f'2 ok: widths {W}, loss {float(l0):.3f} -> {float(l1):.3f}, reload identical')

m3 = Transformer(tiny); mlps = [b.mlp for b in m3.blocks]
nas_arch.apply_mlp_widths(m3, nas_arch.parse_mlp_widths('[768]*4', 4))
assert all(a is b.mlp for a, b in zip(mlps, m3.blocks))
print('3 ok: widths equal to d_mlp change nothing')

shared = dataclasses.replace(tiny, mlp_weight_sharing_pattern=[0, 1, 0, 1])
m4 = nas_arch.apply_mlp_widths(Transformer(shared), nas_arch.parse_mlp_widths('64,128,64,128', 4))
assert m4.blocks[0].mlp is m4.blocks[2].mlp and nas_arch.mlp_widths(m4) == [64, 128, 64, 128]
try:
    nas_arch.apply_mlp_widths(Transformer(shared), W); raise SystemExit('sharing check missing')
except AssertionError:
    pass
print('4 ok: shared MLPs')

import qat_levels
q = dataclasses.replace(tiny, mlp_quantization=eval('MQ(weight=W4, activation=None)', qat_levels.set_env()))
m5 = nas_arch.apply_mlp_widths(Transformer(q), W)
for b, w in zip(m5.blocks, W):
    s = b.mlp.up.quantize_weight.scale
    assert s.numel() in (w, 1) or w in s.shape, (w, s.shape)
print('5 ok: quantizer scales', [tuple(b.mlp.up.quantize_weight.scale.shape) for b in m5.blocks])
print('all ok')
