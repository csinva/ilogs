"""Probability floor of the arithmetic coder: how many bytes does the archive spend on decisions whose final probability
sits at the clamp (SSE output is 15 bit, the coder takes 16 bit: no decision can cost less than 2.2e-5 to 4.4e-5 bits)?
Input: histogram written by the enc_hist build (patches/enc_hist.patch; ENC_HIST=file), [65536][2] uint64 = count of
(discretized P(bit=1), coded bit). Reports the actual cost per probability band and the cost if each extreme bin were
coded with an adaptive (KT) estimate of its own hit rate instead of its nominal probability (needs a wider coder)."""
import sys, numpy as np, math
h = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(65536, 2).astype(np.float64); n = h.sum(1); N = n.sum()
p1 = np.arange(65536) / 65536.0
with np.errstate(divide='ignore', invalid='ignore'):
    cost = -(h[:, 1] * np.log2(np.where(p1 > 0, p1, 1)) + h[:, 0] * np.log2(np.where(p1 < 1, 1 - p1, 1)))
from math import lgamma
def kt(a, b): return -(lgamma(a + .5) + lgamma(b + .5) - 2 * lgamma(.5) - lgamma(a + b + 1)) / math.log(2)  # KT code length, bits
ktc = np.array([kt(a, b) if a + b > 0 else 0 for a, b in h])
print(f'decisions {N:.0f} ({N/8:.0f} bytes in), coded cost {cost.sum()/8:.0f} B')
bands = [('forced (p = 1 or 65535)', (np.arange(65536) <= 1) | (np.arange(65536) >= 65535)), ('SSE clamp (p <= 3 or >= 65533, not forced)', ((np.arange(65536) <= 3) | (np.arange(65536) >= 65533)) & (np.arange(65536) > 1) & (np.arange(65536) < 65535)),
         ('p within 16/65536 of 0 or 1, not clamp', ((np.arange(65536) <= 16) | (np.arange(65536) >= 65520)) & (np.arange(65536) > 3) & (np.arange(65536) < 65533)),
         ('p within 256/65536, rest', ((np.arange(65536) <= 256) | (np.arange(65536) >= 65280)) & (np.arange(65536) > 16) & (np.arange(65536) < 65520)), ('all other', (np.arange(65536) > 256) & (np.arange(65536) < 65280))]
for name, m in bands:
    miss = (h[m, 1] * (p1[m] < .5) + h[m, 0] * (p1[m] >= .5)).sum()
    print(f'{name:45s} decisions {n[m].sum():12.0f} ({n[m].sum()/N:6.2%}) misses {miss:8.0f} cost {cost[m].sum()/8:10.1f} B  per-bin KT cost {ktc[m].sum()/8:10.1f} B  gain {(cost[m].sum()-ktc[m].sum())/8:9.1f} B')
