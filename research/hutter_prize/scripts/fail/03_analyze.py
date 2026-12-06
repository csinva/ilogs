"""Report 02 step 3: tables from the profile (02_profile.py) for report_02.py. Writes results/fail_profile.json.
  kinds    loss by unit kind (word codes by length, spelled-out words, flags, digits, spaces, newlines, punctuation)
  words    costliest units by total nats, and frequent units with the highest mean nats
  excess   'repeated failures': trigram contexts (u1 u2 -> u3, prefix count >= 2,000) where the model pays most above a
           counting oracle that predicts u3 with its corpus frequency after u1 u2 (in-sample, so a lower bound on cost)
  phrases  merge candidates: unit n-grams (n = 2..6, count >= 5,000) from a word start to a word end, with the nats of
           the units that are forced by their prefix (the n-gram follows the prefix in >= 99% / 95% of its occurrences),
           i.e. what a code for the whole n-gram could remove (Fable's B measure, on units)
Run: PY scripts/fail/03_analyze.py
"""
import json, math, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
pf = import_module('02_profile')

O = '/data20/chandan.singh/hutter/fail'; RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'results')
RAW = open(f'{O}/wrt_full.bin', 'rb').read().translate(L.PERM)
U = pickle.load(open(f'{O}/units.pkl', 'rb')); V = pickle.load(open(f'{O}/vocab.pkl', 'rb'))
VOC = {l: i for i, l in enumerate(V['labels'])}; OTHER = V['other']; E = L.english()
TOT = sum(r[1] for r in U.values()); NU = sum(r[0] for r in U.values())
P = np.uint64(1000003)


def lab_text(l, cls=False):
    """readable unit; with cls=True a unit outside the n-gram vocabulary (count < 50) is shown as its hash class,
    since the n-gram tables merge all such units of one kind (e.g. every rare spelled-out word)"""
    if cls and l not in VOC: return f'<rare {pf.kind(l)}>'
    c = l[0]
    if c == 0x40: return '<Cap>'
    if c == 0x07: return '<CAPS>'
    if c == 0x06: return '</CAPS>'
    if c == 0x0C: return repr(l[1:])[2:-1]
    if c >= 0x80: return E[L.uncode(l)].decode()
    return repr(l)[2:-1]


def kind(l):
    c = l[0]
    if c >= 0x80 and c != 0x0C: return f'{len(l)}-byte word code'
    return {0x40: 'capital flag', 0x07: 'all-caps flag', 0x06: 'end-caps flag', 0x0C: 'escaped byte'}.get(c) or (
        'spelled-out letters' if 97 <= c <= 122 else 'digits' if 48 <= c <= 57 else 'spaces' if c == 32 else 'newlines' if c == 10 else 'punctuation, markup')


def units_at(pos, n):
    out = []; p = pos
    for _ in range(n):
        m = pf.UNIT.match(RAW, p); out.append(m.group()); p = m.end()
    return out, p


def text_at(pos, end):
    return L.Codec(E, 'wrt').decode(RAW[pos:end].translate(L.PERM)).decode('latin1')


def h_of(labs):
    h = np.uint64(0)
    with np.errstate(over='ignore'):
        for l in labs: h = h * P + np.uint64(VOC.get(l, OTHER[pf.kind(l)]) + 1)
    return int(h)


out = dict(total_nats=TOT, units=NU)
# kinds
K = {}
for l, (c, t, f) in U.items():
    k = kind(l); r = K.setdefault(k, [0, 0.0, 0.0]); r[0] += c; r[1] += t; r[2] += len(l) * c
out['kinds'] = sorted(([k, c, t, s] for k, (c, t, s) in K.items()), key=lambda r: -r[2])
# words
top = sorted(U.items(), key=lambda kv: -kv[1][1])[:40]
out['top_total'] = [[lab_text(l), kind(l), c, t, t / c] for l, (c, t, f) in top]
freq = [(l, r) for l, r in U.items() if r[0] >= 20000]
out['top_mean'] = [[lab_text(l), kind(l), c, t, t / c] for l, (c, t, f) in sorted(freq, key=lambda kv: -kv[1][1] / kv[1][0])[:30]]
# n-gram tables
G = {n: np.load(f'{O}/ngrams_{n}.npz') for n in range(1, 7)}
IDX = {n: dict(zip(G[n]['h'].tolist(), range(len(G[n]['h'])))) for n in range(1, 6)}
cnt = lambda n, h: G[n]['count'][IDX[n][h]] if h in IDX[n] else 0
# excess over a trigram counting oracle
g3 = G[3]; sel = np.nonzero(g3['count'] >= 200)[0]; rows = []
pref_c = {}
for i in sel:
    labs, end = units_at(int(g3['pos'][i]), 3); h2 = h_of(labs[:2])
    c2 = cnt(2, h2)
    if c2 < 2000: continue
    c3 = g3['count'][i]; oracle = -math.log(c3 / c2) * c3; ex = g3['last'][i] - oracle
    rows.append([ex, c3, c2, g3['last'][i] / c3, -math.log(c3 / c2), labs, int(g3['pos'][i]), end])
rows.sort(key=lambda r: -r[0])
out['excess_total_top5000'] = float(sum(r[0] for r in rows[:5000])); out['excess_total_all'] = float(sum(r[0] for r in rows))
out['excess'] = [dict(ctx=' '.join(lab_text(l, True) for l in r[5][:2]), next=lab_text(r[5][2], True), count=int(r[1]), ctx_count=int(r[2]),
                      model=r[3], oracle=r[4], excess=r[0], text=text_at(max(0, r[6] - 40), r[7])[-60:]) for r in rows[:60]]
# phrase candidates
WS = lambda l: l[0] in (0x40, 0x07) or (l[0] >= 0x80 and l[0] != 0x0C) or 97 <= l[0] <= 122
WE = lambda l: (l[0] >= 0x80 and l[0] != 0x0C) or 97 <= l[0] <= 122
ph = []
for n in range(2, 7):
    g = G[n]; sel = np.nonzero(g['count'] >= 5000)[0]
    for i in sel:
        labs, end = units_at(int(g['pos'][i]), n)
        if not (WS(labs[0]) and WE(labs[-1])): continue
        c = g['count'][i]; hs = [h_of(labs[:j]) for j in range(1, n)]
        cp = [cnt(j, hs[j - 1]) for j in range(1, n)]
        if min(cp) == 0: continue
        # nats of unit j (j = 2..n) inside occurrences of the n-gram, approximated by prefix_j's last-unit nats scaled
        lastj = [G[j]['last'][IDX[j][hs[j - 1]]] / cp[j - 1] for j in range(2, n)] + [g['last'][i] / c]
        B = {}
        for thr in (0.99, 0.95):
            B[thr] = c * sum(lastj[j - 2] for j in range(2, n + 1) if c / cp[j - 2] >= thr)
        ph.append(dict(n=n, text=text_at(int(g['pos'][i]), end), units=' '.join(lab_text(l, True) for l in labs), count=int(c),
                       inner=float(g['inner'][i]), inner_per=float(g['inner'][i] / c), B99=float(B[0.99]), B95=float(B[0.95]),
                       forced=[round(c / x, 4) for x in cp]))
ph.sort(key=lambda r: -r['B99'])
out['phrases'] = ph[:200]; out['phrases_B99_total'] = sum(r['B99'] for r in ph); out['n_phrase_candidates'] = len(ph)
json.dump(out, open(f'{RES}/fail_profile.json', 'w'), indent=1, default=float)
print('kinds'); [print(' ', r[0], r[1], round(r[2] / TOT * 100, 2), '%', round(r[2] / r[1], 3)) for r in out['kinds']]
print('excess top5000', out['excess_total_top5000'], 'all', out['excess_total_all'])
for r in out['excess'][:25]: print(f"  {r['excess']:10.0f} {r['count']:8d} model {r['model']:.3f} oracle {r['oracle']:.3f} | {r['ctx']} -> {r['next']} | {r['text'][-40:]!r}")
print('phrases', len(ph), 'B99 total', out['phrases_B99_total'])
for r in ph[:40]: print(f"  B99 {r['B99']:9.0f} B95 {r['B95']:9.0f} inner {r['inner']:9.0f} n {r['count']:7d} {r['text']!r} forced {r['forced']}")
