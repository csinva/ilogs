"""Tail of the stream (after the body): length lines, header block, interlanguage block, .intro, .coda,
each line WRT-encoded and aligned to the shipped model's per-symbol nats (nats.f32, offset +6).
load() -> lines (list of bytes), kind (np array of str), nats (per line, float64), elen (encoded symbols per line).
Cache: /data20/chandan.singh/hutter/build/exact/tail_lines.npz. First call about 2 min."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L
R4 = '/data20/chandan.singh/hutter/train_data/ppmd_run/.ready4cmix'
WRT = '/data20/chandan.singh/hutter/fail/wrt_full.bin'
NATS = '/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32'
CACHE = '/data20/chandan.singh/hutter/build/exact/tail_lines.npz'
KB = 8000 * np.log(2)

def raw_parts():
    f = open(R4, 'rb'); f.seek(L.MAIN); tail = f.read()
    p = tail.index(b'\n'); hl = int(tail[:p]); q = tail.index(b'\n', p + 1); ll = int(tail[p + 1:q])
    rest = tail[q + 1 + hl + ll:]; il = os.path.getsize(os.path.dirname(R4) + '/.intro')
    return [('len', tail[:q + 1]), ('hdr', tail[q + 1:q + 1 + hl]), ('lang', tail[q + 1 + hl:q + 1 + hl + ll]), ('intro', rest[:il]), ('coda', rest[il:])]

def load():
    lines, kind = [], []
    for k, b in raw_parts():
        ls = b.split(b'\n'); ls = [l + b'\n' for l in ls[:-1]] + ([ls[-1]] if ls[-1] else [])
        lines += ls; kind += [k] * len(ls)
    kind = np.array(kind)
    if os.path.exists(CACHE):
        z = np.load(CACHE); return lines, kind, z['nats'], z['elen']
    cd = L.Codec(L.english(), 'wrt'); enc = [cd.encode(l) for l in lines]
    elen = np.array([len(e) for e in enc]); tot = int(elen.sum())
    st = open(WRT, 'rb').read(); assert st.endswith(b''.join(enc)), 'per-line encoding does not match the stream tail'
    na = np.memmap(NATS, dtype=np.float32, mode='r'); n = len(st)
    nat = np.asarray(na[n - tot + 6: n + 6], dtype=np.float64)
    if len(nat) < tot: nat = np.r_[nat, np.zeros(tot - len(nat))]
    cs = np.r_[0, np.cumsum(nat)]; e = np.cumsum(elen); nats = cs[e] - cs[e - elen]
    np.savez(CACHE, nats=nats, elen=elen); return lines, kind, nats, elen

if __name__ == '__main__':
    lines, kind, nats, elen = load()
    for k in ['len', 'hdr', 'lang', 'intro', 'coda']:
        m = kind == k; print(f'{k:6s} lines {m.sum():8d} raw B {sum(len(lines[i]) for i in np.nonzero(m)[0]):9d} symbols {elen[m].sum():9d} nats {nats[m].sum():11.0f} = {nats[m].sum()/KB:8.1f} KB')
