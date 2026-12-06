"""Exact cost breakdown of the v1 weight file (v1.tfwc2) by stream part, from the coder's own adaptive probabilities
(the same integer models as scripts/v1/wc4.py; ideal code length, the range coder adds a few bytes).
Parts: tensor names, other meta (lengths, dtype, shape, encoding), int4 codes, bf16 scales, delta-coded scales + tied rows, fp32-as-bf16.
Run from anywhere; about 3 min."""
import sys, os, math, collections, numpy as np
import wprobe_load
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v1'))
os.chdir('/data20/chandan.singh/hutter/train/fx2-cmix-T'); sys.path.insert(0, '.')
import wc4
from pysrc import weights_compress as wc
BITS = collections.Counter(); CUR = ['meta']
class Enc(wc4.Enc):
    def encode_tree(self, probs, nbits, symbol):
        node = 1
        for k in range(nbits - 1, -1, -1):
            bit = (symbol >> k) & 1; p = probs[node] / 2048.0
            BITS[LINE.get(sys._getframe(1).f_lineno, sys._getframe(1).f_lineno)] += -math.log2(p if bit == 0 else 1 - p); node = (node << 1) | bit
        super().encode_tree(probs, nbits, symbol)
    def encode_tree_hp(self, probs, nbits, symbol, pb, sh):
        node = 1
        for k in range(nbits - 1, -1, -1):
            bit = (symbol >> k) & 1; p = probs[node] / float(1 << pb)
            BITS['int4 codes'] += -math.log2(p if bit == 0 else 1 - p); node = (node << 1) | bit
        super().encode_tree_hp(probs, nbits, symbol, pb, sh)
wc4.Enc = Enc
E = wprobe_load.load()
import inspect
src = inspect.getsource(wc4).split('\n'); LINE = {}
for i, l in enumerate(src, 1):
    if 'enc.encode_tree(' not in l: continue
    LINE[i] = ('meta (len, dtype, shape, encoding)' if 'meta_tree' in l else 'tensor names' if 'name_tree' in l else 'scale delta' if 'S.delta' in l and 'bf16' not in l else
               'tied rows' if 'S.tie' in l else 'fp32 as bf16' if 'f32_trees' in l else 'bf16 scales (hi/lo)' if 'bf16_hi' in l else 'plane4' if 'plane' in l else 'raw')
ups = {n[:-len('.scale')] for i, (n, c, a) in enumerate(E[:-1]) if n.endswith('.weight.scale') and E[i + 1][0] == n[:-len('.scale')] + '.q'}
out = '/data20/chandan.singh/hutter/build/exact/v1_reenc.tfwc2'
wc4.write(out, E, delta_names={u + '.scale' for u in ups}, tied_names={u + '.q' for u in ups})
ref = '/data20/chandan.singh/hutter/build/v1/weights/v1.tfwc2'
print('re-encoded', os.path.getsize(out), 'v1', os.path.getsize(ref), 'identical', open(out, 'rb').read() == open(ref, 'rb').read())
tot = 0
for k, v in sorted(BITS.items(), key=lambda kv: -kv[1]): print(f'{str(k):40s} {v/8:12.1f} B'); tot += v / 8
print('sum', tot, '+ 12 B header')
n4 = sum(a.size for n, c, a in E if c == 0); print('int4 weights', n4, 'bits/weight', BITS['int4 codes'] / n4)
