"""Report 02 step 2: where the shipped model (6m-q4, per-symbol nats of the whole stream) spends its nats.
The raw WRT stream (fail/wrt_full.bin, PERM undone) is cut into units: dictionary codes (1-3 bytes), escaped bytes,
spelled-out lowercase letter runs, the capital flags (0x40 first letter, 0x07 all caps, 0x06 end of caps), digit runs,
space runs, newline runs and single other bytes. Every unit gets the nats of its symbols.
Outputs (fail/): units.pkl (label -> count, nats, first-symbol nats), ngrams_<n>.npz for n = 1..6 (hash of the n-gram of
unit ids, count, nats of its last unit, nats of its units 2..n, first position), vocab.pkl (unit label <-> id).
Run: PY scripts/fail/02_profile.py   (about 10 min on 40 cores, 100 GB RAM)
"""
import collections, json, os, pickle, re, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L  # noqa: E402

O = '/data20/chandan.singh/hutter/fail'; NATS = '/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32'
UNIT = re.compile(rb'\x0c.|[\xf0-\xff][\xd0-\xef][\x80-\xcf]|[\xd0-\xff][\x80-\xcf]|[\x80-\xcf]|[a-z]+|[\x40\x07\x06]|[0-9]+| +|\n+|.', re.S)
NMAX, MINC, P = 6, 3, np.uint64(1000003)
RAW = None


def init():
    global RAW, NA
    RAW = open(f'{O}/wrt_full.bin', 'rb').read().translate(L.PERM)
    NA = np.memmap(NATS, dtype=np.float32, mode='r')


def units(a):
    s, e = a; st, en, lab = [], [], []
    for m in UNIT.finditer(RAW, s, e): st.append(m.start()); en.append(m.end()); lab.append(m.group())
    return np.array(st, np.int64), np.array(en, np.int64), lab


def pass_a(a):
    st, en, lab = units(a); nat = NA[a[0] + 6: a[1] + 6].astype(np.float64); cs = np.r_[0, np.cumsum(nat)]
    tot = cs[en - a[0]] - cs[st - a[0]]; first = nat[st - a[0]]
    d = {}
    for l, t, f in zip(lab, tot, first):
        r = d.get(l)
        if r is None: d[l] = [1, t, f]
        else: r[0] += 1; r[1] += t; r[2] += f
    return d


def pass_b(a):
    st, en, lab = units(a); nat = NA[a[0] + 6: a[1] + 6].astype(np.float64); cs = np.r_[0, np.cumsum(nat)]
    tot = cs[en - a[0]] - cs[st - a[0]]
    ids = np.array([VOC.get(l, OTHER[kind(l)]) for l in lab], np.uint64) + np.uint64(1)
    out = {}; h = np.zeros(len(ids), np.uint64); inner = np.zeros(len(ids))
    with np.errstate(over='ignore'):
        for n in range(1, NMAX + 1):
            m = len(ids) - n + 1
            h = h[:m] * P + ids[n - 1:n - 1 + m]
            if n > 1: inner = inner[:m] + tot[n - 1:n - 1 + m]
            u, inv, c = np.unique(h, return_inverse=True, return_counts=True)
            keep = c >= MINC
            last = np.bincount(inv, weights=tot[n - 1:n - 1 + m], minlength=len(u))
            inn = np.bincount(inv, weights=inner, minlength=len(u))
            pos = np.full(len(u), -1, np.int64); pos[inv[::-1]] = st[:m][::-1]
            out[n] = (u[keep], c[keep], last[keep], inn[keep], pos[keep])
    return out


def kind(l):
    c = l[0]
    if c == 0x0C: return 'esc'
    if c >= 0x80: return 'code'
    if 97 <= c <= 122: return 'spelled'
    if 48 <= c <= 57: return 'digits'
    return 'other'


def chunks():
    raw = open(f'{O}/wrt_full.bin', 'rb').read().translate(L.PERM); n = len(raw); cuts = [0]
    while cuts[-1] < n:
        p = min(cuts[-1] + (12 << 20), n)
        while p < n and not (raw[p - 1] == 10 and raw[p - 2] != 12): p += 1
        cuts.append(p)
    return list(zip(cuts, cuts[1:]))


if __name__ == '__main__':
    C = chunks(); print('chunks', len(C), flush=True)
    with Pool(40, initializer=init) as pool:
        U = {}
        for d in pool.imap_unordered(pass_a, C):
            for l, r in d.items():
                q = U.get(l)
                if q is None: U[l] = r
                else: q[0] += r[0]; q[1] += r[1]; q[2] += r[2]
    pickle.dump(U, open(f'{O}/units.pkl', 'wb'))
    print('unit types', len(U), 'units', sum(r[0] for r in U.values()), 'nats', sum(r[1] for r in U.values()), flush=True)
    labs = sorted((l for l, r in U.items() if r[0] >= 50), key=lambda l: -U[l][0])
    VOC = {l: i for i, l in enumerate(labs)}; OTHER = {k: len(labs) + j for j, k in enumerate(['esc', 'code', 'spelled', 'digits', 'other'])}
    pickle.dump(dict(labels=labs, other=OTHER), open(f'{O}/vocab.pkl', 'wb'))
    with Pool(40, initializer=init) as pool:
        acc = collections.defaultdict(list)
        for out in pool.imap_unordered(pass_b, C):
            for n, t in out.items(): acc[n].append(t)
    for n, ts in acc.items():
        u = np.concatenate([t[0] for t in ts]); uu, inv = np.unique(u, return_inverse=True)
        cat = lambda k: np.concatenate([t[k] for t in ts])
        c = np.bincount(inv, weights=cat(1)); last = np.bincount(inv, weights=cat(2)); inn = np.bincount(inv, weights=cat(3))
        pos = np.full(len(uu), -1, np.int64); pp = cat(4); pos[inv[::-1]] = pp[::-1]
        np.savez(f'{O}/ngrams_{n}.npz', h=uu, count=c, last=last, inner=inn, pos=pos)
        print('n', n, 'types', len(uu), flush=True)
