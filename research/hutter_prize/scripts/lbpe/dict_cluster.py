"""Corpus-tuned regrouping of english.dic (Fable 5.2 plan, 2026-12-05): the same 44,515 words and the same code lengths,
with words re-assigned to code blocks by balanced exchange clustering on word-bigram contexts, so the first code byte
(and for 3-byte words the second) is a better word class than the hand-made grouping. Output = dict_<arm>.pkl in the
format of make_lbpe_data.py (entries[i] gets code(i)); build with `make_lbpe_data.py build --arm <arm>`.

Code layout of english.dic (index i): i < 80 one byte; 80 <= i < 3920 two bytes, block (i-80)//80 = first byte 0xD0+block
(48 blocks of 80); i >= 3920 three bytes, k = i-3920, first byte 0xF0 + k//2560 (16 classes), sub-block k//80 (32 per class).
First bytes 0xF0-0xFF are shared by 2-byte blocks 32-47 and the 3-byte classes, so classes are taken as the byte value.

Arms:
  wshuf  diagnostic: words shuffled within each code-length tier (seed 0): the value of the hand-made grouping
  wcl1   first byte learned (exchange from english.dic, 1-byte words fixed), english.dic order kept inside each class
  wcl2   wcl1 + 3-byte sub-blocks learned inside each first-byte class, alphabetical inside sub-blocks
  wcl2f  wcl2 with frequency order (most frequent first) inside every 2-byte block and 3-byte sub-block
  wcl2a  wcl2 with each class's 3-byte sub-block labels (second byte 0xD0+s) permuted so sub-block s has contexts like
         2-byte block s (same byte value): greedy max-cosine matching of context profiles, 3 passes
Steps (PY = /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python, W = make_lbpe_data.py's work dir):
  PY dict_cluster.py bigrams --work W     # W/bigrams.npz: (word, space, word) counts over the main body, 10% of chunks held out
  PY dict_cluster.py dicts --work W       # W/dict_{wshuf,wcl1,wcl2}.pkl + held-out mutual information per round
  PY dict_cluster.py variants --work W    # W/dict_{wcl2f,wcl2a}.pkl from dict_wcl2.pkl
"""
import argparse, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_lbpe_data as L  # noqa: E402

N1, N2 = 80, 3920
VOC = None


def _init():
    global VOC
    VOC = {w: i for i, w in enumerate(L.english())}


def bigram_chunk(a):
    idx, off, ln = a
    with open(L.SRC, 'rb') as f: f.seek(off); d = f.read(ln)
    toks = L.TOK.findall(d); g = VOC.get
    ids = np.fromiter((g(t.lower(), -1) for t in toks), dtype=np.int64, count=len(toks))
    sp = np.fromiter((t == b' ' for t in toks), dtype=bool, count=len(toks))
    i = np.nonzero((ids[:-2] >= 0) & sp[1:-1] & (ids[2:] >= 0))[0]
    u, c = np.unique(ids[i] * len(VOC) + ids[i + 2], return_counts=True)
    return idx, u, c


def cmd_bigrams(a):
    from multiprocessing import Pool
    CH = 24 << 20; cuts = [0]
    with open(L.SRC, 'rb') as f:
        while cuts[-1] < L.MAIN:
            p = min(cuts[-1] + CH, L.MAIN)
            if p < L.MAIN: f.seek(p); p += f.read(1 << 16).index(b'\n') + 1
            cuts.append(p)
    acc = {0: {}, 1: {}}
    with Pool(min(32, len(cuts) - 1), initializer=_init) as pool:
        for idx, u, c in pool.imap_unordered(bigram_chunk, [(k, s, e - s) for k, (s, e) in enumerate(zip(cuts, cuts[1:]))]):
            acc[int(idx % 10 == 0)][idx] = (u, c)
    out = {}
    for h, name in ((0, 'train'), (1, 'held')):
        u = np.concatenate([v[0] for v in acc[h].values()]); c = np.concatenate([v[1] for v in acc[h].values()])
        uu, inv = np.unique(u, return_inverse=True); cc = np.bincount(inv, weights=c)
        out[name + '_pairs'] = uu; out[name + '_counts'] = cc
        print(f'{name}: {len(acc[h])} chunks, {int(cc.sum())} word pairs, {len(uu)} distinct')
    np.savez(f'{a.work}/bigrams.npz', n_words=len(L.english()), **out)


def load_bigrams(work):
    z = np.load(f'{work}/bigrams.npz'); N = int(z['n_words'])
    sp = lambda k: (z[k + '_pairs'] // N, z[k + '_pairs'] % N, z[k + '_counts'])
    return N, sp('train'), sp('held')


def mi(B, c, K):
    M = np.bincount(c[B[0]] * K + c[B[1]], weights=B[2], minlength=K * K).reshape(K, K); T = M.sum()
    P = M / T; r = P.sum(1, keepdims=True); q = P.sum(0, keepdims=True); nz = P > 0
    return float((P[nz] * np.log(P[nz] / (r @ q)[nz])).sum())


def exchange(B, c, g, ks_of, cap, K, freeze_half):
    """one balanced exchange round over the words g: each word goes to the allowed class with the best smoothed-PMI context
    score, largest margin first, subject to the capacities cap[k]. ks_of(w) -> allowed classes (one shared array here)."""
    N = len(c)
    Rm = np.bincount(B[0] * K + c[B[1]], weights=B[2], minlength=N * K).reshape(N, K)
    Lm = np.bincount(B[1] * K + c[B[0]], weights=B[2], minlength=N * K).reshape(N, K)
    M = np.bincount(c[B[0]] * K + c[B[1]], weights=B[2], minlength=K * K).reshape(K, K); T = M.sum()
    lg = np.log((M + 0.5) * T / np.outer(M.sum(1) + 1, M.sum(0) + 1))
    ks = ks_of; Sc = Rm[g] @ lg[ks].T + Lm[g] @ lg[:, ks]
    srt = np.sort(Sc, 1); margin = srt[:, -1] - srt[:, -2]; order = np.argsort(-margin)
    pref = np.argsort(-Sc, 1); left = np.array([cap[k] for k in ks]); kpos = {k: j for j, k in enumerate(ks)}
    moving = np.ones(len(g), bool)
    if freeze_half:  # damp oscillation: only the confident half may move, the rest keep their class (and its capacity)
        moving[order[len(g) // 2:]] = False
        for w in np.nonzero(~moving)[0]: left[kpos[c[g[w]]]] -= 1
    new = c.copy()
    for w in order:
        if not moving[w]: continue
        for j in pref[w]:
            if left[j] > 0: left[j] -= 1; new[g[w]] = ks[j]; break
    return new, int((new[g] != c[g]).sum())


def byte1(pos):
    p = np.asarray(pos)
    return np.where(p < N1, 0x80 + p, np.where(p < N2, 0xD0 + (p - N1) // 80, 0xF0 + (p - N2) // 2560))


def cls2(pos):  # context classes for sub-block learning: 1B word itself, 2B block, 3B sub-block
    p = np.asarray(pos)
    return np.where(p < N1, p, np.where(p < N2, N1 + (p - N1) // 80, N1 + 48 + (p - N2) // 80))


def cmd_dicts(a):
    eng = L.english(); N, Btr, Bho = load_bigrams(a.work); assert N == len(eng)
    base = L.xz(b'\n'.join(eng)); pos0 = np.arange(N); log = {}
    out = {}
    # wshuf
    rng = np.random.default_rng(0); pos = pos0.copy()
    for lo, hi in ((N1, N2), (N2, N)): pos[lo:hi] = lo + rng.permutation(hi - lo)
    out['wshuf'] = pos
    log['mi_byte1'] = dict(english=mi(Bho, byte1(pos0), 256), wshuf=mi(Bho, byte1(pos), 256))
    # wcl1: learn the first byte per tier
    c = byte1(pos0).astype(np.int64); g2 = np.arange(N1, N2); g3 = np.arange(N2, N)
    cap2 = {k: int((c[g2] == k).sum()) for k in np.unique(c[g2])}; cap3 = {k: int((c[g3] == k).sum()) for k in np.unique(c[g3])}
    best = (mi(Bho, c, 256), c.copy(), -1); rounds = []
    for r in range(a.rounds1):
        mv = 0
        for g, cap in ((g2, cap2), (g3, cap3)):
            c, m = exchange(Btr, c, g, np.array(sorted(cap)), cap, 256, r >= 3); mv += m
        h, t = mi(Bho, c, 256), mi(Btr, c, 256); rounds.append(dict(round=r, moved=mv, mi_train=t, mi_held=h)); print('wcl1', rounds[-1], flush=True)
        if h > best[0]: best = (h, c.copy(), r)
    log['wcl1'] = dict(rounds=rounds, best_round=best[2], mi_held=best[0]); c = best[1]
    pos = pos0.copy()
    for k, cap in cap2.items():
        ws = np.sort(g2[c[g2] == k]); assert len(ws) == cap; pos[ws] = N1 + (k - 0xD0) * 80 + np.arange(cap)
    for k, cap in cap3.items():
        ws = np.sort(g3[c[g3] == k]); assert len(ws) == cap; pos[ws] = N2 + (k - 0xF0) * 2560 + np.arange(cap)
    assert len(np.unique(pos)) == N; out['wcl1'] = pos.copy()
    # wcl2: learn 3-byte sub-blocks inside each first-byte class
    K2 = N1 + 48 + (N - N2 + 79) // 80; s = cls2(pos).astype(np.int64)
    capS = {k: int((s == k).sum()) for k in np.unique(s[g3])}
    best = (mi(Bho, s, K2), s.copy(), -1); rounds = []
    for r in range(a.rounds2):
        mv = 0
        for cl in range(16):
            g = g3[(pos[g3] - N2) // 2560 == cl]; ks = np.unique(s[g]); s, m = exchange(Btr, s, g, ks, capS, K2, r >= 3); mv += m
        h, t = mi(Bho, s, K2), mi(Btr, s, K2); rounds.append(dict(round=r, moved=mv, mi_train=t, mi_held=h)); print('wcl2', rounds[-1], flush=True)
        if h > best[0]: best = (h, s.copy(), r)
    log['wcl2'] = dict(rounds=rounds, best_round=best[2], mi_held=best[0], mi_held_wcl1_start=mi(Bho, cls2(pos), K2)); s = best[1]
    pos2 = pos.copy()
    for k, cap in capS.items():
        ws = g3[s[g3] == k]; assert len(ws) == cap; ws = sorted(ws, key=lambda w: eng[w])  # alphabetical inside a sub-block
        pos2[ws] = N2 + (k - N1 - 48) * 80 + np.arange(cap)
    assert len(np.unique(pos2)) == N; out['wcl2'] = pos2
    log['mi_byte1'].update(wcl1=mi(Bho, byte1(out['wcl1']), 256), wcl2=mi(Bho, byte1(pos2), 256))
    log['mi_cls2'] = {k: mi(Bho, cls2(v), K2) for k, v in dict(english=pos0, wshuf=out['wshuf'], wcl1=out['wcl1'], wcl2=pos2).items()}
    for arm, p in out.items():
        e = [None] * N
        for w, q in enumerate(p): e[q] = eng[w]
        ser = b'\n'.join(e); z = L.xz(ser)
        open(f'{a.work}/dict_{arm}.txt', 'wb').write(ser)
        pickle.dump(dict(entries=e, mode='wrt', raw_bytes=len(ser), xz_bytes=z, xz_delta=z - base), open(f'{a.work}/dict_{arm}.pkl', 'wb'))
        log[f'xz_delta_{arm}'] = z - base; print(f'{arm}: xz {z} ({z - base:+d})')
    json.dump(log, open(f'{a.work}/dict_cluster_log.json', 'w'), indent=1)
    print(json.dumps(dict(mi_byte1=log['mi_byte1'], mi_cls2=log['mi_cls2'])))


def save_arm(work, arm, entries, base):
    ser = b'\n'.join(entries); z = L.xz(ser); open(f'{work}/dict_{arm}.txt', 'wb').write(ser)
    pickle.dump(dict(entries=entries, mode='wrt', raw_bytes=len(ser), xz_bytes=z, xz_delta=z - base), open(f'{work}/dict_{arm}.pkl', 'wb'))
    print(f'{arm}: xz {z} ({z - base:+d})')


def cmd_variants(a):
    eng = L.english(); N, Btr, Bho = load_bigrams(a.work); base = L.xz(b'\n'.join(eng)); idx = {w: i for i, w in enumerate(eng)}
    e2 = pickle.load(open(f'{a.work}/dict_wcl2.pkl', 'rb'))['entries']; assert len(e2) == N
    cnt = pickle.load(open(f'{a.work}/counts.pkl', 'rb'))['words']
    # wcl2f: frequency order inside blocks
    ef = list(e2)
    for lo, hi in [(N1 + 80 * b, N1 + 80 * (b + 1)) for b in range(48)] + [(q, min(q + 80, N)) for q in range(N2, N, 80)]:
        ef[lo:hi] = sorted(ef[lo:hi], key=lambda w: (-cnt.get(w, 0), w))
    save_arm(a.work, 'wcl2f', ef, base)
    # wcl2a: align 3-byte second bytes with the 2-byte blocks of the same byte value
    pos = np.empty(N, np.int64)
    for q, w in enumerate(e2): pos[idx[w]] = q
    c = byte1(pos).astype(np.int64); K = 256
    Rm = np.bincount(Btr[0] * K + c[Btr[1]], weights=Btr[2], minlength=N * K).reshape(N, K)
    Lm = np.bincount(Btr[1] * K + c[Btr[0]], weights=Btr[2], minlength=N * K).reshape(N, K)
    F = np.hstack([Rm, Lm]); gid = np.full(N, -1)
    for w in range(N):
        q = pos[w]
        if N1 <= q < N2 and (q - N1) // 80 < 32: gid[w] = (q - N1) // 80              # 2-byte blocks 0-31 -> 0..31
        elif q >= N2: gid[w] = 32 + (q - N2) // 80                                   # 3-byte sub-blocks -> 32..
    G = gid.max() + 1; prof = np.zeros((G, F.shape[1]))
    np.add.at(prof, gid[gid >= 0], F[gid >= 0]); prof /= np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12
    nsub = (N - N2 + 79) // 80; full = [(N - N2) - 80 * s >= 80 for s in range(nsub)]
    proto = prof[:32].copy(); label = {}
    for it in range(3):
        acc = prof[:32].copy()
        for cl in range(16):
            subs = [s for s in range(cl * 32, min(cl * 32 + 32, nsub)) if full[s]]
            labs = list(range(len(subs)))  # a class with fewer full sub-blocks keeps labels 0..n-1 (dense codes)
            S = prof[32 + np.array(subs)] @ proto[labs].T; free_s, free_l = set(range(len(subs))), set(labs)
            while free_s:
                i, j = max(((i, j) for i in free_s for j in free_l), key=lambda t: S[t[0], t[1]])
                label[subs[i]] = cl * 32 + j; free_s.discard(i); free_l.discard(j); acc[j] += prof[32 + subs[i]]
            for s in range(cl * 32, min(cl * 32 + 32, nsub)):
                if not full[s]: label[s] = s
        proto = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
    ea = list(e2)
    for s, t in label.items():
        lo = N2 + 80 * s; ea[N2 + 80 * t: N2 + 80 * t + min(80, N - lo)] = e2[lo: lo + min(80, N - lo)]
    assert sorted(ea) == sorted(e2) and len(set(ea)) == N
    print('wcl2a: sub-blocks relabelled', sum(1 for s, t in label.items() if s != t), 'of', len(label))
    save_arm(a.work, 'wcl2a', ea, base)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bigrams', 'dicts', 'variants']); p.add_argument('--work', required=True)
    p.add_argument('--rounds1', type=int, default=12); p.add_argument('--rounds2', type=int, default=8)
    a = p.parse_args()
    dict(bigrams=cmd_bigrams, dicts=cmd_dicts, variants=cmd_variants)[a.cmd](a)
