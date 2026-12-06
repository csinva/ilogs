"""Per-field cost table of the neif2 metadata block, census line and text start from a costdump run.
usage: fieldcost.py <run dir with cost.u8 cost.f32> <censpruef_skala.tsv> <out.json> [reference coder stream]
With a reference stream the labels come from it (a dump cut short); the dumped bytes must equal its prefix.
cost.f32 = exact bits per stream byte from the arithmetic coder interval (costdump patch)."""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import fieldparse
R, werte, out = sys.argv[1:4]
s = open(R + '/cost.u8', 'rb').read()
c = np.fromfile(R + '/cost.f32', np.float32).astype(np.float64)[:len(s)]
src = s
if len(sys.argv) > 4:
    src = open(sys.argv[4], 'rb').read(16000000); assert src[:len(s)] == s
lab, names, info = fieldparse.labels(src, werte)
n = min(len(lab), len(c))
lab = lab[:n]; c = c[:n]
tot = c.sum() / 8
groups = {'metadata block (part A+B+head)': lambda k: k[0] in 'AB' or k == 'head',
          'census line': lambda k: k.startswith('C.'), 'text start': lambda k: k.startswith('T.')}
rows = []
for i, k in enumerate(names):
    m = lab == i
    rows.append(dict(field=k, bytes=int(m.sum()), coded_bytes=round(float(c[m].sum()) / 8, 1),
                     bits_per_byte=round(float(c[m].sum() / max(m.sum(), 1)), 3)))
rows.sort(key=lambda r: -r['coded_bytes'])
g = {gname: round(sum(r['coded_bytes'] for r in rows if f(r['field'])), 1) for gname, f in groups.items()}
# census values summed over all value labels
cv = [r for r in rows if r['field'].startswith(('C.v.', 'C.tab.'))]
# per census field: value bytes + its closing tab (an empty token, an exact hit, costs only its tab)
pf = {}
for r in cv:
    f = r['field'].split('.', 2)[2]
    d = pf.setdefault(f, dict(field=f, tokens=0, value_bytes=0, coded_bytes=0.0))
    d['coded_bytes'] = round(d['coded_bytes'] + r['coded_bytes'], 1)
    if r['field'].startswith('C.tab.'): d['tokens'] = r['bytes']
    else: d['value_bytes'] = r['bytes']
census_fields = sorted(pf.values(), key=lambda d: -d['coded_bytes'])
for d in census_fields: d['bits_per_token'] = round(8 * d['coded_bytes'] / max(d['tokens'], 1), 2)
res = dict(source=R, stream_bytes=n, coded_bytes_total=round(tot, 1), unlabelled=int((lab < 0).sum()),
           groups=g, census_values_total=round(sum(r['coded_bytes'] for r in cv), 1), info=info, fields=rows,
           census_fields=census_fields)
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('fields', 'census_fields')}, indent=1))
for r in rows[:60]: print('%-28s %10d %12.1f %7.3f' % (r['field'], r['bytes'], r['coded_bytes'], r['bits_per_byte']))
print('census fields (value bytes + tab):')
for d in census_fields[:40]: print('%-10s %7d tokens %9.1f B %6.2f bits/token' % (d['field'], d['tokens'], d['coded_bytes'], d['bits_per_token']))
