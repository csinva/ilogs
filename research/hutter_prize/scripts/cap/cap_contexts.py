"""Capital rate of the first word of every letter run of the main body (.ready4cmix, 895 MB) by the text just before it.
Outcome of a run: cap (Upper then lower, or one capital: WRT flag 0x40), lower, upper (two capitals or more: WRT 0x07).
Tail = the K bytes before the run with a-z -> a, A-Z -> A, 0-9 -> 0, >= 0x80 -> x. Output: S/ctx_counts.pkl {tail: [cap, lower, upper]}.
usage: PY cap_contexts.py count [K]; PY cap_contexts.py show REGEX... (rate of the runs whose tail matches each regex, in order)"""
import collections, pickle, re, sys
sys.path.insert(0, __file__.rsplit('/', 2)[0] + '/lbpe')
from make_lbpe_data import SRC, MAIN
S = '/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_cap'
RUN = re.compile(rb'[A-Za-z]+')
GEN = bytes(97 if 97 <= c <= 122 else 65 if 65 <= c <= 90 else 48 if 48 <= c <= 57 else 120 if c >= 128 else c for c in range(256))


def chunk(a):
    off, ln, K = a
    with open(SRC, 'rb') as f: f.seek(max(off - K, 0)); d = f.read(ln + off - max(off - K, 0))
    base = off - max(off - K, 0); g = d.translate(GEN); C = collections.Counter()
    for m in RUN.finditer(d, base):
        s = m.start(); c0 = d[s]
        o = 1 if c0 >= 97 else 2 if m.end() - s > 1 and d[s + 1] < 97 else 0
        C[(g[max(s - K, 0):s], o)] += 1
    return C


def cuts():
    CH = 16 << 20; c = [0]
    with open(SRC, 'rb') as f:
        while c[-1] < MAIN:
            p = min(c[-1] + CH, MAIN)
            if p < MAIN: f.seek(p); p += f.read(1 << 16).index(b'\n') + 1
            c.append(p)
    return c


if __name__ == '__main__':
    if sys.argv[1] == 'count':
        from multiprocessing import Pool
        K = int(sys.argv[2]) if len(sys.argv) > 2 else 8; c = cuts(); T = collections.Counter()
        with Pool(56) as p:
            for x in p.imap_unordered(chunk, [(s, e - s, K) for s, e in zip(c, c[1:])]): T.update(x)
        D = collections.defaultdict(lambda: [0, 0, 0])
        for (t, o), n in T.items(): D[t][o] += n
        pickle.dump(dict(D), open(f'{S}/ctx_counts.pkl', 'wb')); print(len(D), 'tails', sum(map(sum, D.values())), 'runs')
    else:
        D = pickle.load(open(f'{S}/ctx_counts.pkl', 'rb')); left = dict(D)
        print('pattern                                    runs        cap      lower     upper  cap/(cap+lower)  net symbols saved')
        for pat in sys.argv[2:]:
            r = re.compile(pat.encode() + rb'\Z', re.S); hit = [t for t in left if r.search(t)]
            c = [sum(left[t][i] for t in hit) for i in range(3)]
            for t in hit: del left[t]
            print(f'{pat:40s} {sum(c):10d} {c[0]:10d} {c[1]:9d} {c[2]:9d}  {100 * c[0] / max(c[0] + c[1], 1):7.2f}%  {c[0] - c[1]:10d}')
        c = [sum(v[i] for v in left.values()) for i in range(3)]
        print(f'{"(rest)":40s} {sum(c):10d} {c[0]:10d} {c[1]:9d} {c[2]:9d}  {100 * c[0] / max(c[0] + c[1], 1):7.2f}%')
