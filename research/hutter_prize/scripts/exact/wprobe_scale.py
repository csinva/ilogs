"""int4 codes of v1: does the code distribution depend on the row's scale, the row index or the column index?
Static conditional entropies per tensor with K buckets (lower bounds; table side info not charged: 14 values * K per tensor)."""
import numpy as np, math, collections
import wprobe_load
L = wprobe_load.load(); D = {n: a for n, c, a in L}
def H(c): c = c[c > 0]; return -(c * np.log2(c / c.sum())).sum()
K = 8; base = 0; r = collections.Counter(); by = collections.defaultdict(lambda: np.zeros(4))
for n, c, a in L:
    if c != 0: continue
    a = a.astype(np.int64) + 7; sc = D[n[:-2] + '.scale'].astype(np.int64); R, C = a.shape
    h0 = H(np.bincount(a.ravel(), minlength=15)); base += h0
    rk = np.argsort(np.argsort(sc)) * K // R; ri = np.arange(R) * K // R; ci = np.arange(C) * K // C
    hs = sum(H(np.bincount(a[rk == k].ravel(), minlength=15)) for k in range(K))
    hr = sum(H(np.bincount(a[ri == k].ravel(), minlength=15)) for k in range(K))
    hc = sum(H(np.bincount(a[:, ci == k].ravel(), minlength=15)) for k in range(K))
    r['row scale rank'] += hs; r['row index'] += hr; r['col index'] += hc
    t = n.split('.')[-3] if 'blocks' in n else n.split('.')[0]; t = ('mlp.' if '.mlp.' in n else '') + ('gate.' if 'gate' in n else '') + t
    by[t] += np.array([h0, hs, hr, hc])
print('per-tensor static', base / 8)
for k, v in r.items(): print(f'{k:16s} {v/8:11.0f}  gain {(base-v)/8:8.0f} B (before {14*K} table entries per tensor x 111 tensors)')
for t, v in by.items(): print(f'{t:28s} base {v[0]/8:9.0f}  gain: scale rank {(v[0]-v[1])/8:7.0f} row idx {(v[0]-v[2])/8:7.0f} col idx {(v[0]-v[3])/8:7.0f}')
