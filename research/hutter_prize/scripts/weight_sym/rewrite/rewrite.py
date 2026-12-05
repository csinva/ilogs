"""Export a QAT checkpoint on CPU exactly as upstream pysrc/export_weights.py does, then write
  out/base.bin, out/base.tfwc2   upstream order, upstream FX2TFWC2 coder (the Table 1 baseline)
  out/perm.bin, out/c1.tfwc2     hidden units sorted (MLP 12x768, gate low-rank 18x64), upstream coder, no C++ change
  out/c2.tfwc2                   same tensors as perm.bin, extended coder (wc3.py; needs the patched C++ decoder)
  out/perms.npz                  the permutations
and check every file decodes to the expected tensors and that un-permuting perm gives base bit for bit.
usage: python rewrite.py [checkpoint.tch] [outdir]"""
import os, re, sys, numpy as np, torch
sys.path.insert(0, '/data20/chandan.singh/hutter/train/fx2-cmix-T')
from pysrc import weights_compress as wc
from pysrc.export_weights import (DTYPE_BF16_BITS, DTYPE_FLOAT32, DTYPE_INT8, write_tensor_file, read_tensor_file,
                                  quantize_weight_rows, bf16_bits, _ACTIVATION_SCALE_SUFFIXES)
import wc3
UP = '/data20/chandan.singh/hutter/train/fx2-cmix-T/'
ckpt = sys.argv[1] if len(sys.argv) > 1 else '/data20/chandan.singh/hutter/runs/qat/q02_e16_lrh/model.tch'
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(out, exist_ok=True)
shipped = wc.read_tensor_file_v2(UP + 'models/6m-q4-fp32.tfwc2')

def export(path):
    """CPU port of export_weights.export_weights (same fp32 division, round half even, clamp, bf16 rounding);
    rope tables and config ints are architecture constants, taken from the shipped file"""
    sd = torch.load(path, map_location='cpu', weights_only=False); E = []
    qk = {k for k in sd if k.endswith('.weight') and k[:-7] + '.quantize_weight.scale' in sd}
    for k, v in sd.items():
        if k in qk:
            ints, _ = quantize_weight_rows(v, sd[k[:-7] + '.quantize_weight.scale'])
            E.append((k + '.q', DTYPE_INT8, ints.numpy())); E.append((k + '.scale', DTYPE_BF16_BITS, bf16_bits(sd[k[:-7] + '.quantize_weight.scale'])))
        elif k.endswith('.quantize_weight.scale'): pass
        elif k.endswith(_ACTIVATION_SCALE_SUFFIXES): E.append((k, DTYPE_BF16_BITS, bf16_bits(v)))
        else: assert v.dtype == torch.float32; E.append((k, DTYPE_FLOAT32, v.numpy()))
    for n in ('rope.inv_freq', 'rope.sin', 'rope.cos', 'config.ints', 'config.kimi'): E.append((n, shipped[n][0], shipped[n][1]))
    return E

def same(A, B):
    """bit-for-bit equality of two {name: (code, array)} dicts"""
    assert set(A) == set(B)
    for n in A:
        assert A[n][0] == B[n][0] and A[n][1].shape == B[n][1].shape and A[n][1].dtype == B[n][1].dtype, n
        assert A[n][1].tobytes() == B[n][1].tobytes(), n
    return True

# 0. the CPU exporter reproduces the shipped file from the shipped checkpoint, names, order and bits
E0 = export(UP + 'models/6m-q4-fp32.tch')
assert [e[0] for e in E0] == list(shipped) and same({n: (c, a) for n, c, a in E0}, shipped)
print('CPU exporter == upstream export of models/6m-q4-fp32.tch (all', len(E0), 'tensors bit-identical to models/6m-q4-fp32.tfwc2)')

E = export(ckpt); D = {n: a for n, c, a in E}; code = {n: c for n, c, a in E}
write_tensor_file(f'{out}/base.bin', E); wc.write_tensor_file_v2(f'{out}/base.tfwc2', E)

# 1. permutation groups: (up prefix, down codes name). Unit i = up row i + its scale + down column i.
groups = [(f'blocks.{b}.mlp.up.weight', f'blocks.{b}.mlp.down.weight.q') for b in range(12)]
groups += [(f'blocks.{b}.attention.{g}_gate_projection.up.weight', f'blocks.{b}.attention.{g}_gate_projection.down.weight.q')
           for b in range(12) if f'blocks.{b}.attention.forget_gate_projection.up.weight.q' in D for g in ('forget', 'output')]
if os.environ.get('SYM_GROUPS') == 'mlp': groups = groups[:12]
P = dict(D); perms = {}
for up, dn in groups:
    q = D[up + '.q'].astype(np.int64); s = D[up + '.scale'].astype(np.int64)
    perm = np.lexsort([q[:, j] for j in range(q.shape[1] - 1, -1, -1)] + [s])  # by scale bits, ties by codes lexicographically
    P[up + '.q'] = D[up + '.q'][perm]; P[up + '.scale'] = D[up + '.scale'][perm]; P[dn] = D[dn][:, perm]; perms[up] = perm
EP = [(n, c, P[n]) for n, c, a in E]
write_tensor_file(f'{out}/perm.bin', EP); wc.write_tensor_file_v2(f'{out}/c1.tfwc2', EP)
# c2: scale entry first, then its codes
EC = []; names = [e[0] for e in EP]; ups = {up for up, _ in groups}
for n, c, a in EP:
    if n.endswith('.q') and n[:-2] in ups: EC += [(n[:-2] + '.scale', DTYPE_BF16_BITS, P[n[:-2] + '.scale']), (n, c, a)]
    elif n.endswith('.scale') and n[:-6] in ups: pass
    else: EC.append((n, c, a))
wc3.write(f'{out}/c2.tfwc2', EC, delta_names={u + '.scale' for u in ups}, tied_names={u + '.q' for u in ups})
np.savez(f'{out}/perms.npz', **perms)

# 2. checks
base = {n: (c, a) for n, c, a in E}; permd = {n: (c, a) for n, c, a in EP}
assert same(wc.read_tensor_file_v2(f'{out}/base.tfwc2'), base) and same(read_tensor_file(f'{out}/base.bin'), base)
assert same(wc.read_tensor_file_v2(f'{out}/c1.tfwc2'), permd) and same(read_tensor_file(f'{out}/perm.bin'), permd)
dec2 = wc3.read(f'{out}/c2.tfwc2'); assert same(dec2, permd)
print('decode checks: base.tfwc2 == export; c1.tfwc2 == permuted; c2.tfwc2 (python decoder of the extended stream) == permuted')
U = {n: a for n, (c, a) in dec2.items()}; changed = 0
for up, dn in groups:
    inv = np.argsort(perms[up]); assert (np.sort(perms[up]) == np.arange(len(inv))).all()
    U[up + '.q'] = U[up + '.q'][inv]; U[up + '.scale'] = U[up + '.scale'][inv]; U[dn] = U[dn][:, inv]
    changed += int((perms[up] != np.arange(len(inv))).sum())
assert same({n: (code[n], U[n]) for n in U}, base)
untouched = [n for n in D if P[n].tobytes() == D[n].tobytes()]
print(f'un-permuting the decoded c2 file gives the original export bit for bit ({len(D)} tensors; {len(groups)} groups, {changed} units moved; {len(untouched)} tensors untouched)')
sz = {f: os.path.getsize(f'{out}/{f}') for f in ('base.tfwc2', 'c1.tfwc2', 'c2.tfwc2')}
b = sz['base.tfwc2']
for f, v in sz.items(): print(f'{f:12s} {v:9d} B  ({v - b:+d} B per copy, {2 * (v - b) / 1e6:+.4f} MB of S)')
