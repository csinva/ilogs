"""Headroom of the census number tokens against an explicit residual model.
For every plain integer token ("[_fmt]<r>", "" = 0) of a field, compare the coder's real cost (value bytes + tab)
with the adaptive cost of r under a two-sided geometric distribution whose scale tracks the running mean |r|
of the field (optionally per state), with a zero-inflation weight.  usage: census_resid.py <stream> <skala> <costdir>"""
import sys, re, math, collections, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import fieldparse
s = open(sys.argv[1], 'rb').read(15400000)
c = np.fromfile(sys.argv[3] + '/cost.f32', np.float32).astype(float)
lab, names, info = fieldparse.labels(s, sys.argv[2])
a, e = info['census']['start'], min(info['census']['end'], len(c))
tabid = {i: k[6:] for i, k in enumerate(names) if k.startswith('C.tab.')}
vid = {k[4:]: i for i, k in enumerate(names) if k.startswith('C.v.')}
tok = re.compile(rb'^(?:_\d+c?p?)?(-?\d+)$')
res = collections.defaultdict(list)   # field -> (r, real bits)
other = collections.Counter(); other_bits = collections.Counter()
for p in range(a, e):
    f = tabid.get(int(lab[p]))
    if f is None: continue
    q = p; vi = vid.get(f, -2)
    while lab[q - 1] == vi: q -= 1
    t = bytes(s[q:p]); bits = c[q:p + 1].sum()
    m = tok.match(t)
    if t == b'': res[f].append((0, bits))
    elif m: res[f].append((int(m.group(1)), bits))
    else: other[f] += 1; other_bits[f] += bits

def geo_cost(rs):
    # adaptive: zero prob z (KT), |r|>0 via two-sided geometric with mean tracked by EMA
    tot = 0.0; nz = 0.5; nn = 0.5; m = 8.0
    for r in rs:
        pz = nz / (nz + nn)
        if r == 0: tot += -math.log2(pz); nz += 1
        else:
            k = abs(r); th = m / (1 + m)            # geometric on k>=1 with mean 1+m
            tot += -math.log2(1 - pz) - math.log2(1 - th) - (k - 1) * math.log2(th) + 1   # +1 sign bit
            nn += 1; m += (k - 1 - m) * 0.02
    return tot
rows = []
for f, l in res.items():
    rs = [r for r, _ in l]; real = sum(b for _, b in l)
    g = geo_cost(rs)
    rows.append((f, len(l), real / 8, g / 8, other[f], other_bits[f] / 8))
rows.sort(key=lambda x: -x[2])
print('%-9s %7s %10s %10s %7s %9s' % ('field', 'n_int', 'real_B', 'geo_B', 'n_oth', 'oth_B'))
for r in rows: print('%-9s %7d %10.0f %10.0f %7d %9.0f' % r)
print('sum real %.0f geo %.0f' % (sum(r[2] for r in rows), sum(r[3] for r in rows)))
