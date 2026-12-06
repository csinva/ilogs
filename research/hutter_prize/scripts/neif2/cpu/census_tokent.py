"""Headroom check for the census number tokens: adaptive order-0 cost of each token string per field
(KT-style counts over whole tokens; a new token costs an escape + 3.5 bits per byte + tab), to compare with the
coder's real cost per field (fieldcost.json).  usage: census_tokent.py <coder stream> <censpruef_skala.tsv> <fieldcost.json>"""
import sys, json, math, collections, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import fieldparse
s = open(sys.argv[1], 'rb').read(15400000)
lab, names, info = fieldparse.labels(s, sys.argv[2])
fc = {r['field']: r for r in json.load(open(sys.argv[3]))['fields']}
a, e = info['census']['start'], info['census']['end']
# token spans: runs of one C.v.* label followed by C.tab
ids = {i: k for i, k in enumerate(names) if k.startswith('C.v.')}
tab = names.index('C.tab')
toks = collections.defaultdict(list)
p = a
L = lab
while p < e:
    k = L[p]
    if k in ids:
        q = p
        while L[q] == k: q += 1
        toks[ids[k]].append(bytes(s[p:q])); p = q
    else: p += 1
out = []
for f, tl in toks.items():
    cnt = collections.Counter(); n = 0; bits = 0.0
    for t in tl:
        c = cnt[t]
        if c: bits += -math.log2(c / (n + 1))
        else: bits += -math.log2(1 / (n + 1)) + 3.5 * len(t) + 1
        cnt[t] += 1; n += 1
    real = fc.get(f, {}).get('coded_bytes', float('nan'))
    realtab = None
    out.append((f, len(tl), round(bits / 8), real, len(cnt)))
out.sort(key=lambda x: -x[3] if x[3] == x[3] else 0)
print('%-14s %7s %9s %9s %7s' % ('field', 'tokens', 'order0_B', 'coded_B', 'uniq'))
for r in out: print('%-14s %7d %9d %9.0f %7d' % r)
print('sum order0', sum(r[2] for r in out), 'sum coded (values only, tabs separate)', sum(r[3] for r in out if r[3] == r[3]))
