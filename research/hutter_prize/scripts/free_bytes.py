"""Lossy 'free bytes' variants of a QAT checkpoint, to measure their loss cost (report 01 Sec. 5.3 idea 3).

Writes to OUT (default /data20/chandan.singh/hutter/runs/freebytes/):
  fp32bf16.tch  every fp32 tensor that is neither an int4 weight nor a quantization scale rounded to bf16 (stored back as fp32)
  scale8.tch    weight scales on an 8-bit log grid per tensor (256 levels between the tensor's min and max |scale|); the
                latent int4 weights are first set to code * old scale, so the int codes cannot change (|ratio - 1| < 0.5 %)
  both.tch      both changes
Score each with score_model.py --recipe training_recipes.cooldown (the int4 tensors are those of scripts/arch_sizes.py).
Run from /data20/chandan.singh/hutter/train/fx2-cmix-T:  python free_bytes.py [checkpoint] [out]
"""
import os, re, sys
import torch

CK = sys.argv[1] if len(sys.argv) > 1 else '/data20/chandan.singh/hutter/runs/qat/q02_e16_lrh/model.tch'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data20/chandan.singh/hutter/runs/freebytes'
os.makedirs(OUT, exist_ok=True)
INT4 = re.compile(r"(embedding\.weight|_projection\.weight|_projection\.(up|down)\.weight|mlp\.(up|down)\.weight)$")
sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(CK, map_location='cpu').items()}
is_int4 = lambda k: bool(INT4.search(k)) and 'beta_projection' not in k


def fp32bf16(d):
    d = dict(d); n = 0
    for k, v in d.items():
        if v.is_floating_point() and not k.endswith('.scale') and not is_int4(k):
            d[k] = v.to(torch.bfloat16).to(v.dtype); n += v.numel()
    print('fp32 -> bf16:', n, 'params')
    return d


def scale8(d):
    d = dict(d); n = 0
    for k in [k for k in d if k.endswith('quantize_weight.scale')]:
        w = k.removesuffix('.quantize_weight.scale') + '.weight'
        s = d[k].float().flatten()
        W = d[w].float()
        rows = W.reshape(s.numel(), -1) if W.shape[0] != s.numel() or W.dim() == 1 else W.reshape(s.numel(), -1)
        codes = torch.round(rows / s.to(torch.bfloat16).float()[:, None]).clamp(-7, 7)
        a = s.abs().clamp(min=1e-30).log(); lo, hi = a.min(), a.max(); step = (hi - lo) / 255 if hi > lo else torch.tensor(1.0)
        s8 = torch.sign(s) * torch.exp(lo + torch.round((a - lo) / step) * step)
        d[w] = (codes * s.to(torch.bfloat16).float()[:, None]).reshape(W.shape).to(d[w].dtype)  # latent = code * old scale
        d[k] = s8.reshape(d[k].shape).to(d[k].dtype)
        new = torch.round(rows.new_tensor(codes * s.to(torch.bfloat16).float()[:, None]) / s8.to(torch.bfloat16).float()[:, None]).clamp(-7, 7)
        assert torch.equal(new, codes), k
        n += s.numel()
    print('scales on 8-bit log grid:', n)
    return d


torch.save(fp32bf16(sd), f'{OUT}/fp32bf16.tch')
torch.save(scale8(sd), f'{OUT}/scale8.tch')
torch.save(scale8(fp32bf16(sd)), f'{OUT}/both.tch')
print('wrote', OUT)
