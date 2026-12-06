"""Regrouped (corpus-tuned) word dictionary for cmix-neif 2.0: the method of scripts/lbpe/dict_cluster.py (fx2, wcl1/wcl2)
ported to neif2's dictionary/english.dic (54,857 words, 4 code bands). Same words, same code length per word; words move
between code blocks by balanced exchange clustering on (word, space, word) pairs of enwik9, so the first code byte (and for
3-byte words the second) is a better word class.

neif2 code plan (src/preprocess/dictionary.cpp CodeWord), rank r:
  T1 r < 80            1 byte 0x80+r                                    (kept fixed)
  T2 80 <= r < 3920    0xD0+(r-80)//80, 0x80+r%80                        48 first-byte blocks of 80
  T3 3920 <= r < 44880 0xF0+k//2560, 0xD0+(k//80)%32, 0x80+k%80 (k=r-3920)  16 classes x 32 sub-blocks of 80
  T4 r >= 44880        0xF0+k//1280, 0xF0+(k//80)%16, 0x80+k%80 (k=r-44880) 16 classes x 16 sub-blocks (9,977 words used)
neif2's bands 3+4 are already alphabetical inside each 80-word sub-block (637 alphabetical runs = 637 sub-blocks), the
sub-blocks being clusters chosen offline with embedding models (NOTICE.md). The output keeps that convention.

Steps (PY = /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python, W = /data20/chandan.singh/hutter/build/neif2/dict):
  PY dict_regroup.py bigrams --work W   # W/bigrams.npz: pair counts over enwik9, every 10th 24 MB chunk held out
  PY dict_regroup.py dicts --work W     # W/english_{wcl1,wcl2}.dic + W/dict_regroup_log.json (held-out MI per round,
                                        # words whose code changes)
"""
import argparse, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lbpe'))
from dict_cluster import exchange, mi  # noqa: E402  (same exchange / MI code as the fx2 run)

SRC = '/data20/chandan.singh/hutter/enwik9/enwik9'
DIC = '/data20/chandan.singh/hutter/ext/neif2/src/dictionary/english.dic'
N1, N2, N3 = 80, 3920, 44880
TOK = re.compile(rb'[A-Za-z]+|[^A-Za-z]+')
VOC = None


def english():
    return re.findall(rb'[a-z]+', open(DIC, 'rb').read())


def _init():
    global VOC
    VOC = {w: i for i, w in enumerate(english())}


def bigram_chunk(a):
    idx, off, ln = a
    with open(SRC, 'rb') as f: f.seek(off); d = f.read(ln)
    toks = TOK.findall(d); g = VOC.get
    ids = np.fromiter((g(t.lower(), -1) for t in toks), dtype=np.int64, count=len(toks))
    sp = np.fromiter((t == b' ' for t in toks), dtype=bool, count=len(toks))
    i = np.nonzero((ids[:-2] >= 0) & sp[1:-1] & (ids[2:] >= 0))[0]
    u, c = np.unique(ids[i] * len(VOC) + ids[i + 2], return_counts=True)
    return idx, u, c


def cmd_bigrams(a):
    from multiprocessing import Pool
    size = os.path.getsize(SRC); CH = 24 << 20; cuts = [0]
    with open(SRC, 'rb') as f:
        while cuts[-1] < size:
            p = min(cuts[-1] + CH, size)
            if p < size: f.seek(p); p += f.read(1 << 16).index(b'\n') + 1
            cuts.append(p)
    acc = {0: {}, 1: {}}
    with Pool(min(a.procs, len(cuts) - 1), initializer=_init) as pool:
        for idx, u, c in pool.imap_unordered(bigram_chunk, [(k, s, e - s) for k, (s, e) in enumerate(zip(cuts, cuts[1:]))]):
            acc[int(idx % 10 == 0)][idx] = (u, c)
    out = {}
    for h, name in ((0, 'train'), (1, 'held')):
        u = np.concatenate([v[0] for v in acc[h].values()]); c = np.concatenate([v[1] for v in acc[h].values()])
        uu, inv = np.unique(u, return_inverse=True); cc = np.bincount(inv, weights=c)
        out[name + '_pairs'] = uu; out[name + '_counts'] = cc
        print(f'{name}: {len(acc[h])} chunks, {int(cc.sum())} word pairs, {len(uu)} distinct', flush=True)
    np.savez(f'{a.work}/bigrams.npz', n_words=len(english()), **out)


def load_bigrams(work):
    z = np.load(f'{work}/bigrams.npz'); N = int(z['n_words'])
    sp = lambda k: (z[k + '_pairs'] // N, z[k + '_pairs'] % N, z[k + '_counts'])
    return N, sp('train'), sp('held')


def byte1(p):
    p = np.asarray(p)
    return np.where(p < N1, 0x80 + p, np.where(p < N2, 0xD0 + (p - N1) // 80,
                    np.where(p < N3, 0xF0 + (p - N2) // 2560, 0xF0 + (p - N3) // 1280)))


def cls2(p):  # 1-byte word itself, 2-byte block, 3-byte sub-block (T3 then T4)
    p = np.asarray(p)
    return np.where(p < N1, p, np.where(p < N2, N1 + (p - N1) // 80,
                    np.where(p < N3, N1 + 48 + (p - N2) // 80, N1 + 48 + 512 + (p - N3) // 80)))


def code(r):
    if r < N1: return bytes([0x80 + r])
    if r < N2: return bytes([0xD0 + (r - N1) // 80, 0x80 + r % 80])
    if r < N3: k = r - N2; return bytes([0xF0 + k // 2560, 0xD0 + (k // 80) % 32, 0x80 + k % 80])
    k = r - N3; return bytes([0xF0 + k // 1280, 0xF0 + (k // 80) % 16, 0x80 + k % 80])


def cmd_dicts(a):
    eng = english(); N, Btr, Bho = load_bigrams(a.work); assert N == len(eng)
    pos0 = np.arange(N); log = dict(n_words=N)
    pinned = np.zeros(N, bool)  # words whose code the neif2 source hard-codes (find_hardcoded.py): keep their exact rank
    if a.pin:
        idx = {w: i for i, w in enumerate(eng)}
        for w in json.load(open(a.pin)): pinned[idx[w.encode()]] = True
    log['pinned'] = int(pinned.sum()); print('pinned words', int(pinned.sum()), flush=True)
    tiers = [(np.arange(N1, N2), N1, 80), (np.arange(N2, N3), N2, 2560), (np.arange(N3, N), N3, 1280)]  # (words, base, class size)
    tiers = [(g[~pinned[g]], b, z) for g, b, z in tiers]  # only free words move
    # wcl1: learn the first byte inside each tier, english.dic order kept inside each class
    c = byte1(pos0).astype(np.int64)
    caps = [{k: int((c[g] == k).sum()) for k in np.unique(c[g])} for g, _, _ in tiers]
    best = (mi(Bho, c, 256), c.copy(), -1); rounds = []
    for r in range(a.rounds1):
        mv = 0
        for (g, _, _), cap in zip(tiers, caps):
            c, m = exchange(Btr, c, g, np.array(sorted(cap)), cap, 256, r >= 3); mv += m
        h, t = mi(Bho, c, 256), mi(Btr, c, 256); rounds.append(dict(round=r, moved=mv, mi_train=t, mi_held=h)); print('wcl1', rounds[-1], flush=True)
        if h > best[0]: best = (h, c.copy(), r)
    log['wcl1'] = dict(rounds=rounds, best_round=best[2], mi_held=best[0]); c = best[1]
    pos1 = pos0.copy()
    for (g, base, size), cap in zip(tiers, caps):
        for k, n in cap.items():
            lo = base + (k - (0xD0 if base == N1 else 0xF0)) * size
            slots = np.array([q for q in range(lo, min(lo + size, N)) if not pinned[q]])[:n]  # free slots of the class
            ws = np.sort(g[c[g] == k]); assert len(ws) == n == len(slots); pos1[ws] = slots
    assert len(np.unique(pos1)) == N and (pos1[pinned] == pos0[pinned]).all()
    # wcl2: learn the 3-byte sub-blocks inside each first-byte class of T3 and T4
    K2 = N1 + 48 + 512 + (N - N3 + 79) // 80; s = cls2(pos1).astype(np.int64)
    g34 = np.arange(N2, N); g34 = g34[~pinned[g34]]; capS = {k: int((s[g34] == k).sum()) for k in np.unique(s[g34])}
    groups = [g34[(pos1[g34] >= N2) & (pos1[g34] < N3) & ((pos1[g34] - N2) // 2560 == cl)] for cl in range(16)] + \
             [g34[(pos1[g34] >= N3) & ((pos1[g34] - N3) // 1280 == cl)] for cl in range(16)]
    groups = [g for g in groups if len(g)]
    best = (mi(Bho, s, K2), s.copy(), -1); rounds = []
    for r in range(a.rounds2):
        mv = 0
        for g in groups:
            s, m = exchange(Btr, s, g, np.unique(s[g]), capS, K2, r >= 3); mv += m
        h, t = mi(Bho, s, K2), mi(Btr, s, K2); rounds.append(dict(round=r, moved=mv, mi_train=t, mi_held=h)); print('wcl2', rounds[-1], flush=True)
        if h > best[0]: best = (h, s.copy(), r)
    log['wcl2'] = dict(rounds=rounds, best_round=best[2], mi_held=best[0], mi_held_wcl1_start=mi(Bho, cls2(pos1), K2)); s = best[1]
    pos2 = pos1.copy()
    for k, n in capS.items():  # alphabetical inside a sub-block (neif2's convention), pinned words keep their slot
        start = N2 + (k - N1 - 48) * 80 if k < N1 + 48 + 512 else N3 + (k - N1 - 48 - 512) * 80
        slots = np.array([q for q in range(start, min(start + 80, N)) if not pinned[q]])[:n]
        ws = sorted(g34[s[g34] == k], key=lambda w: eng[w]); assert len(ws) == n == len(slots)
        pos2[ws] = slots
    assert len(np.unique(pos2)) == N and (pos2[pinned] == pos0[pinned]).all()
    arms = dict(english=pos0, wcl1=pos1, wcl2=pos2)
    log['mi_byte1_held'] = {k: mi(Bho, byte1(v), 256) for k, v in arms.items()}
    log['mi_cls2_held'] = {k: mi(Bho, cls2(v), K2) for k, v in arms.items()}
    cnt = np.bincount(np.concatenate([Btr[0], Btr[1]]), weights=np.concatenate([Btr[2], Btr[2]]), minlength=N)
    for arm, p in arms.items():
        ch = np.array([code(int(p[w])) != code(w) for w in range(N)]); b1 = byte1(p) != byte1(pos0)
        e = [None] * N
        for w, q in enumerate(p): e[q] = eng[w]
        ser = b'\n'.join(e) + b'\n'
        log[f'changed_{arm}'] = dict(words_code=int(ch.sum()), words_byte1=int(b1.sum()),
                                     pair_mass_code=float(cnt[ch].sum() / cnt.sum()), pair_mass_byte1=float(cnt[b1].sum() / cnt.sum()),
                                     alpha_breaks_after_3921=int(sum(1 for i in range(3921, N) if e[i] < e[i - 1])))
        if arm != 'english': open(f'{a.work}/english_{arm}{a.tag}.dic', 'wb').write(ser)
        print(arm, log[f'changed_{arm}'], flush=True)
    json.dump(log, open(f'{a.work}/dict_regroup_log{a.tag}.json', 'w'), indent=1)
    print(json.dumps(dict(mi_byte1_held=log['mi_byte1_held'], mi_cls2_held=log['mi_cls2_held'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bigrams', 'dicts']); p.add_argument('--work', required=True)
    p.add_argument('--rounds1', type=int, default=12); p.add_argument('--rounds2', type=int, default=8)
    p.add_argument('--procs', type=int, default=16)
    p.add_argument('--pin', default='', help='JSON list of words kept at their english.dic rank')
    p.add_argument('--tag', default='', help='suffix of the output files')
    a = p.parse_args()
    dict(bigrams=cmd_bigrams, dicts=cmd_dicts)[a.cmd](a)
