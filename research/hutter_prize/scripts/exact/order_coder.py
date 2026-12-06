"""Exact coder for src/readalike_prepr/data/new_article_order (172,277 article indices; cmix -c gives 201,042 B, in the
compressor only). The order is 3,800 descending runs, so it is coded as: for each next article, g = its rank among the
not yet used articles below the previous one (g >= 1), or 0 = "run ends", then the new run's first article as a rank
among all unused ones. g: e = bit_length(g) in unary with contexts (e of the previous two symbols, unary index), the
bit under the top bit with context e, other mantissa bits raw. Binary arithmetic coder and adaptive contexts of
scripts/fail/ts_transform.py (integers only). Round trip checked. Run: PY order_coder.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fail')); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
from ts_transform import Enc, Dec
SRC = '/data20/chandan.singh/hutter/build/v1/src_tree/src/readalike_prepr/data/new_article_order'


class Fen:  # unused-article counts
    def __init__(s, n): s.n = n; s.t = [0] * (n + 1); s.lg = n.bit_length()
    def add(s, i, v):
        i += 1
        while i <= s.n: s.t[i] += v; i += i & -i
    def below(s, i):  # unused in [0, i)
        r = 0
        while i > 0: r += s.t[i]; i -= i & -i
        return r
    def kth(s, k):  # index of the k-th unused (k >= 0)
        pos = 0
        for b in range(s.lg, -1, -1):
            q = pos + (1 << b)
            if q <= s.n and s.t[q] <= k: pos = q; k -= s.t[q]
        return pos


def put_num(E, v, n):  # v in [0, n) raw, n > 0
    for k in range((n - 1).bit_length() - 1, -1, -1): E.bit((v >> k) & 1)
def get_num(D, n):
    v = 0
    for _ in range((n - 1).bit_length()): v = (v << 1) | D.bit()
    return v
def put_gap(E, g, c1, c2):
    e = g.bit_length()
    for i in range(e): E.bit(1, ('u', c1, c2, min(i, 12)))
    E.bit(0, ('u', c1, c2, min(e, 12)))
    if e >= 2:
        E.bit((g >> (e - 2)) & 1, ('m', e))
        for k in range(e - 3, -1, -1): E.bit((g >> k) & 1)
    return e
def get_gap(D, c1, c2):
    e = 0
    while D.bit(('u', c1, c2, min(e, 12))): e += 1
    if e == 0: return 0, 0
    g = 1
    if e >= 2:
        g = (g << 1) | D.bit(('m', e))
        for _ in range(e - 2): g = (g << 1) | D.bit()
    return g, e


def encode(a, M, present):
    F = Fen(M); E = Enc()
    for x in present: F.add(x, 1)
    prev = None; c1 = c2 = 0; left = len(a)
    for x in a:
        if prev is not None and x < prev:
            e = put_gap(E, F.below(prev) - F.below(x), c1, c2); c2, c1 = c1, e
        else:
            if prev is not None: put_gap(E, 0, c1, c2); c2, c1 = c1, 0
            put_num(E, F.below(x), left)
        F.add(x, -1); prev = x; left -= 1
    return E.done()


def decode(buf, n, M, present):
    F = Fen(M); D = Dec(buf)
    for x in present: F.add(x, 1)
    out = []; prev = None; c1 = c2 = 0; left = n
    while left:
        g = 0
        if prev is not None:
            g, e = get_gap(D, c1, c2); c2, c1 = c1, e
        x = F.kth(F.below(prev) - g) if g else F.kth(get_num(D, left))
        out.append(x); F.add(x, -1); prev = x; left -= 1
    return out


if __name__ == '__main__':
    a = [int(l) for l in open(SRC).read().split()]; M = max(a) + 1; present = sorted(a)
    missing = sorted(set(range(M)) - set(a))
    buf = encode(a, M, present); back = decode(buf, len(a), M, present)
    print(f'{len(a)} articles, max index {M - 1}, {len(missing)} indices absent (they must be stored too: about {len(missing) * 3} B raw)')
    print(f'coded {len(buf)} B (cmix -c with the lstm: 201,042 B), round trip identical: {back == a}')
