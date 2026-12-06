"""v1 PyTorch checkpoint = q02_e16_lrh with (1) every fp32 tensor that is neither an int4 latent weight nor a
quantization scale rounded to bf16 (scripts/free_bytes.py fp32bf16, recomputed here and checked equal to
runs/freebytes/fp32bf16.tch) and (2) the exact symmetry rewrite applied in the state dict: the hidden units of the 12 MLPs
(768) and of the 18 KDA gate low-rank pairs (64) sorted by (bf16 bits of the up-row scale, then the up-row int4 codes).
Unit = up.weight row + up.quantize_weight.scale entry + down.weight column. The model function is unchanged by (2).
Loadable by score_model.py --recipe training_recipes.cooldown and qat_train.py --init.
usage: python make_checkpoint.py [src.tch] [out.tch]   (CPU, seconds)"""
import os, re, sys, numpy as np, torch
sys.path.insert(0, '/data20/chandan.singh/hutter/train/fx2-cmix-T')
from pysrc.export_weights import quantize_weight_rows, bf16_bits
SRC = sys.argv[1] if len(sys.argv) > 1 else '/data20/chandan.singh/hutter/runs/qat/q02_e16_lrh/model.tch'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data20/chandan.singh/hutter/runs/v1/model.tch'
sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(SRC, map_location='cpu', weights_only=False).items()}
qk = {k for k in sd if k.endswith('.weight') and k[:-7] + '.quantize_weight.scale' in sd}  # the exporter's int4 set
n = 0
for k, v in list(sd.items()):
    if v.is_floating_point() and not k.endswith('.scale') and k not in qk:
        sd[k] = v.to(torch.bfloat16).to(v.dtype); n += v.numel()
print('fp32 -> bf16:', n, 'params')
if SRC.endswith('q02_e16_lrh/model.tch'):
    fb = torch.load('/data20/chandan.singh/hutter/runs/freebytes/fp32bf16.tch', map_location='cpu', weights_only=False)
    assert list(fb) == list(sd) and all(torch.equal(fb[k], sd[k]) for k in sd); print('== runs/freebytes/fp32bf16.tch (the scored file)')
groups = [f'blocks.{b}.mlp' for b in range(12)]
groups += [f'blocks.{b}.attention.{g}_gate_projection' for b in range(12) for g in ('forget', 'output')
           if f'blocks.{b}.attention.{g}_gate_projection.up.weight' in sd]
moved = 0
for g in groups:
    up, sc, dn = g + '.up.weight', g + '.up.quantize_weight.scale', g + '.down.weight'
    q = quantize_weight_rows(sd[up], sd[sc])[0].numpy().astype(np.int64); s = bf16_bits(sd[sc]).astype(np.int64)
    perm = np.lexsort([q[:, j] for j in range(q.shape[1] - 1, -1, -1)] + [s]); p = torch.from_numpy(perm)
    sd[up] = sd[up][p].clone(); sd[sc] = sd[sc][p].clone(); sd[dn] = sd[dn][:, p].clone(); moved += int((perm != np.arange(len(perm))).sum())
print(len(groups), 'groups,', moved, 'units moved')
os.makedirs(os.path.dirname(OUT), exist_ok=True); torch.save(sd, OUT); print('wrote', OUT)
