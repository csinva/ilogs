"""Cost of the contributor-name article (text start slot 2) per line, split by record kind (new name 0x05 / repeated
name 0x03, in part-B rank order) and by how recently a repeated name was last used.
usage: slot2_cost.py <stream> <costdir>.  Prints counts and bits only (no names)."""
import sys, math, collections, numpy as np
s = open(sys.argv[1], 'rb').read(15400000)
c = np.fromfile(sys.argv[2] + '/cost.f32', np.float32).astype(float)
N = 243425
L = s[:3800000].split(b'\n', 3 + 2 * N)
B = L[3 + N:3 + 2 * N]
kinds = []
for b in B:
    nm = b.split(b'\t')[1]
    if nm in (b'\x03', b'\x05'): kinds.append(nm[0])
b0 = s.index(b'\x0b\x0b', 13023914) + 2
e0 = s.index(b'\x0b\x0b', b0)
lines = s[b0:e0].split(b'\n')
assert len(lines) - (1 if lines[-1] == b'' else 0) <= len(kinds) + 1, (len(lines), len(kinds))
p = b0; out = collections.defaultdict(lambda: [0, 0.0, 0]); last = {}; seen = []
rk = collections.defaultdict(lambda: [0, 0.0])
for j, ln in enumerate(lines):
    q = p + len(ln) + 1
    if q > len(c): break
    bits = c[p:q].sum(); k = kinds[j] if j < len(kinds) else 0
    o = out[k]; o[0] += 1; o[1] += bits; o[2] += len(ln) + 1
    if k == 3:
        # recency rank among distinct names (move-to-front distance), bucketed by log2
        r = j - last.get(ln, j)
        rk[int(math.log2(r + 1))][0] += 1; rk[int(math.log2(r + 1))][1] += bits
    last[ln] = j
    p = q
for k, (n, bits, by) in sorted(out.items()):
    print('kind 0x%02x lines %7d bytes %8d coded %9.0f B  %.2f bits/line' % (k, n, by, bits / 8, bits / max(n, 1)))
print('repeat lines by log2(lines since last use): n, bits/line')
for b in sorted(rk): print(b, rk[b][0], round(rk[b][1] / rk[b][0], 2))
