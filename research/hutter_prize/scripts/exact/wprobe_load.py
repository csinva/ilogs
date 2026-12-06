"""Decode v1.tfwc2 once (python decoder of scripts/v1/wc4.py) and cache the tensors as an npz for the weight-coder probes."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v1'))
C = '/data20/chandan.singh/hutter/build/exact/v1_tensors.npz'
def load():
    if not os.path.exists(C):
        os.chdir('/data20/chandan.singh/hutter/train/fx2-cmix-T'); import wc4
        d = wc4.read('/data20/chandan.singh/hutter/build/v1/weights/v1.tfwc2')
        np.savez(C, names=np.array(list(d.keys())), codes=np.array([c for c, a in d.values()]), **{f't{i}': a for i, (c, a) in enumerate(d.values())})
    z = np.load(C, allow_pickle=False); return [(str(n), int(c), z[f't{i}']) for i, (n, c) in enumerate(zip(z['names'], z['codes']))]
if __name__ == '__main__':
    E = load(); import collections
    by = collections.defaultdict(lambda: [0, 0, 0])
    for n, c, a in E:
        k = (c, str(a.dtype), a.ndim); by[k][0] += 1; by[k][1] += a.size; by[k][2] += len(n) + 1
    for k, v in by.items(): print(k, v)
    for n, c, a in E[:40]: print(n, c, a.dtype, a.shape)
