"""Do the int4 codes of v1 have row / column / tensor structure a side-info-free adaptive coder could use?
Code lengths (bytes) of all int4 tensors under: one global static table; per-tensor static tables (lower bound of any
per-tensor adaptation); Dirichlet-adaptive per row / per column (prior = alpha * tensor table), closed form, no side info."""
import numpy as np, math
import torch
def gammaln(x): return torch.lgamma(torch.as_tensor(np.asarray(x, dtype=np.float64))).numpy()
import wprobe_load
E = [(n, a.astype(np.int64) + 7) for n, c, a in wprobe_load.load() if c == 0]
tot = np.zeros(15)
for n, a in E: tot += np.bincount(a.ravel(), minlength=15)
pg = tot / tot.sum(); N = tot.sum()
print('weights', int(N), 'global static', -(tot * np.log2(pg)).sum() / 8)
pt = 0; res = {}
def dir_len(cnt, prior):  # cnt [groups, 15], prior [15] (sums to alpha) -> bits
    a = prior.sum(); return -((gammaln(a) - gammaln(a + cnt.sum(1))).sum() + (gammaln(prior + cnt) - gammaln(prior)).sum()) / math.log(2)
for n, a in E:
    c = np.bincount(a.ravel(), minlength=15); p = np.maximum(c, 0.5) / np.maximum(c, 0.5).sum(); pt += -(c * np.log2(p)).sum()
    rows = np.stack([np.bincount(r, minlength=15) for r in a]); cols = np.stack([np.bincount(r, minlength=15) for r in a.T])
    for al in (20, 60, 200, 600, 2000):
        res[('row', al)] = res.get(('row', al), 0) + dir_len(rows, al * p); res[('col', al)] = res.get(('col', al), 0) + dir_len(cols, al * p)
print('per-tensor static', pt / 8)
for k, v in sorted(res.items()): print(k, round(v / 8), 'vs per-tensor static', round((v - pt) / 8))
