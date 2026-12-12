"""Multiprocess CPU drafter for speculative unzip (specx task 4): context-keyed draft chains with calibrated scores.

Shared memory (multiprocessing.shared_memory, numpy views; one writer per region, no locks):
  tok   int32 [L]        mirror of the decoder's GPU token log (gpu_range.GpuRange.tok), filled by the main process
  off   int64 [S + 1]    stream offsets in the log;   n  int64 [S]  decoded tokens per stream (published counts)
  ctl   int64 [8]        ctl[0] epoch (bumped by the main process after it publishes new tokens), ctl[1] stop
  key   int64 [O, T]     the draft table: per order o and hash slot (gpu_draft._slot of the window hash, T = 2^tbits),
  dtok  int32 [O, T, DM] the window's key, its best continuation path (DM tokens) and the calibrated
  dsc   float32 [O, T, DM] cumulative score (estimated P(the first j + 1 tokens are accepted))
  dirty int64 [W, DR]    per worker ring of table rows it rewrote; pub int64 [W, 4]: published count, epochs done, busy ns, entries
Worker w owns the hash slots with slot % W == w (its own windows only: no write conflicts). Per epoch it reads the new
tokens of every stream, inserts each new window occurrence (orders ORDERS) into its occurrence chains, and for every
window whose newest occurrence now has DEPTH tokens of continuation (or reached its stream's end) it first scores the
old entry against that continuation (online calibration, buckets of order x depth x count / parent count x count) and
then rebuilds the entry from the window's NOCC most recent occurrences (a trie of their continuations, best child per
level). The GPU reads entries by the hash of its fresh context (ilogs/specx/engine.py), so the table may lag.
Torn entries (main copying while a worker writes) only give drafts that fail verification; they never change bits.
"""
import os, time
from multiprocessing import get_context, shared_memory

import numpy as np
import numba as nb

ORDERS = np.array([32, 16, 8, 6, 4, 3, 2, 1], np.int64)
DM = 7
NOB, DEPB, FRB, CNB = 8, 8, 8, 6


@nb.njit(cache=True, inline="always")
def ghash(tok, a, m):
    """gpu_draft._hash: h = h * 1000003 + t + 1 over tok[a:a+m] (int64 wrap), 0 -> 1."""
    h = np.int64(0)
    for j in range(m):
        h = h * np.int64(1000003) + np.int64(tok[a + j]) + np.int64(1)
    return np.int64(1) if h == 0 else h


@nb.njit(cache=True, inline="always")
def gslot(key, mask):
    """gpu_draft._slot (draft.c mix())."""
    x = key ^ ((key >> np.int64(33)) & np.int64(2147483647))
    x = x * np.int64(-49064778989728563)
    x = x ^ ((x >> np.int64(33)) & np.int64(2147483647))
    return x & mask


@nb.njit(cache=True, inline="always")
def _bk(oi, d, cnt, pcnt):
    fr = min(int(8.0 * cnt / pcnt), 7) if pcnt > 0 else 7
    cb = 0 if cnt <= 1 else (1 if cnt == 2 else (2 if cnt <= 4 else (3 if cnt <= 8 else (4 if cnt <= 16 else 5))))
    return ((oi * DEPB + min(d, DEPB - 1)) * FRB + fr) * CNB + cb


@nb.njit(cache=True)
def work_epoch(w, W, tok, off, n, seen, key, dtok, dsc, dirty, pub, lkey, lpos, prev, hits, trials, orders, mask, NOCC, DEPTH,
               t_tok, t_par, t_cnt, t_fc, t_ns, path):
    """One epoch of worker w: windows of new tokens, then entry rebuilds. Returns entries rebuilt."""
    S = len(n)
    O = len(orders)
    DR = dirty.shape[1]
    built = 0
    for s in range(S):
        ns = n[s]
        if ns <= seen[s]:
            continue
        a = off[s]
        for q in range(seen[s], ns):  # token q (stream index) is now known: windows ending before q get occurrence q
            for o in range(O):
                m = orders[o]
                if q < m:
                    continue
                k = ghash(tok, a + q - m, m)
                sl = gslot(k, mask)
                if sl % W != w:
                    continue
                if lkey[o, sl] == k:
                    prev[o, a + q] = lpos[o, sl]
                else:
                    prev[o, a + q] = -1
                lkey[o, sl] = k; lpos[o, sl] = a + q
        # rebuild windows whose occurrence at qe now has DEPTH tokens of continuation (or the stream ended)
        lo = max(seen[s] - DEPTH, 0)
        for qe in range(lo, ns):
            if qe + DEPTH > ns and ns < off[s + 1] - off[s] - 1:
                continue
            if qe + DEPTH <= seen[s]:
                continue
            for o in range(O):
                m = orders[o]
                if qe < m:
                    continue
                k = ghash(tok, a + qe - m, m)
                sl = gslot(k, mask)
                if sl % W != w or lkey[o, sl] != k:
                    continue
                # calibration: the old entry's path vs this occurrence's continuation
                if key[o, sl] == k:
                    for d in range(DM):
                        if qe + d >= ns:
                            break
                        if dtok[o, sl, d] < 0:
                            break
                        # bucket of the old node is not stored: use its score bucket proxy (order, depth, frac 7, count 0)
                        b = _bk(o, d, 1, 1)
                        trials[b] += 1.0
                        if dtok[o, sl, d] == tok[a + qe + d]:
                            hits[b] += 1.0
                        else:
                            break
                # trie over the NOCC most recent occurrences with a continuation
                nt = 1
                t_par[0] = -1; t_cnt[0] = 0; t_fc[0] = -1; t_ns[0] = -1
                qq = lpos[o, sl]
                nocc = 0
                while qq >= 0 and nocc < NOCC:
                    ss = 0  # stream of qq: by binary search over off
                    lo_, hi_ = 0, S
                    while hi_ - lo_ > 1:
                        md = (lo_ + hi_) // 2
                        if off[md] <= qq:
                            lo_ = md
                        else:
                            hi_ = md
                    ss = lo_
                    end = off[ss] + n[ss]
                    if qq < end:
                        nocc += 1
                        t_cnt[0] += 1
                        cur = 0
                        for d in range(DM):
                            p = qq + d
                            if p >= end:
                                break
                            tk = tok[p]
                            c = t_fc[cur]
                            while c >= 0 and t_tok[c] != tk:
                                c = t_ns[c]
                            if c < 0:
                                c = nt; nt += 1
                                t_tok[c] = tk; t_par[c] = cur; t_cnt[c] = 0; t_fc[c] = -1
                                t_ns[c] = t_fc[cur]; t_fc[cur] = c
                            t_cnt[c] += 1
                            cur = c
                    qq = prev[o, qq]
                # best path (most supported child), scored by the calibration
                cur = 0; sc = 1.0
                for d in range(DM):
                    c = t_fc[cur]; best = -1; bc = 0
                    while c >= 0:
                        if t_cnt[c] > bc:
                            bc = t_cnt[c]; best = c
                        c = t_ns[c]
                    if best < 0:
                        dtok[o, sl, d] = -1; dsc[o, sl, d] = 0.0
                        for d2 in range(d + 1, DM):
                            dtok[o, sl, d2] = -1; dsc[o, sl, d2] = 0.0
                        break
                    b = _bk(o, d, 1, 1)
                    p_ = hits[b] / trials[b]
                    # support: the share of occurrences that agree, shrunk toward the bucket rate
                    p_ = p_ * (0.5 + 0.5 * t_cnt[best] / t_cnt[cur])
                    sc *= p_
                    dtok[o, sl, d] = t_tok[best]; dsc[o, sl, d] = sc
                    cur = best
                key[o, sl] = k
                i = pub[w, 0]
                dirty[w, i % DR] = o * (mask + 1) + sl
                pub[w, 0] = i + 1
                built += 1
        seen[s] = ns
    return built


def _shm(name, shape, dtype):
    sh = shared_memory.SharedMemory(name=name)
    try:  # the creator owns the segment: a worker must not let its resource tracker unlink it at exit (py3.12 has no track=False)
        from multiprocessing import resource_tracker
        resource_tracker.unregister(sh._name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass
    return sh, np.ndarray(shape, dtype=dtype, buffer=sh.buf)


def worker(w, W, names, shapes, tbits, NOCC, DEPTH):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    hs, ar = [], {}
    for k, nm in names.items():
        shape, dt = shapes[k]
        h, a = _shm(nm, shape, dt)
        hs.append(h); ar[k] = a
    L = ar["tok"].shape[0]; S = ar["n"].shape[0]; O = len(ORDERS)
    T = 1 << tbits
    lkey = np.zeros((O, T), np.int64); lpos = np.full((O, T), -1, np.int64)
    prev = np.full((O, L), -1, np.int64)
    seen = np.zeros(S, np.int64)
    NB = NOB * DEPB * FRB * CNB
    hits = np.ones(NB); trials = np.full(NB, 2.0)
    MX = NOCC * DM + 2
    tt = np.zeros(MX, np.int32); tp, tc, tf, tn = (np.zeros(MX, np.int64) for _ in range(4))
    path = np.zeros(DM, np.int64)
    ctl, pub = ar["ctl"], ar["pub"]
    ep = 0
    while not ctl[1]:
        e = int(ctl[0])
        if e == ep:
            time.sleep(0.0002)
            continue
        t0 = time.perf_counter_ns()
        nloc = ar["n"].copy()
        b = work_epoch(w, W, ar["tok"], ar["off"], nloc, seen, ar["key"], ar["dtok"], ar["dsc"], ar["dirty"], pub, lkey, lpos, prev,
                       hits, trials, ORDERS, np.int64(T - 1), NOCC, DEPTH, tt, tp, tc, tf, tn, path)
        pub[w, 2] += time.perf_counter_ns() - t0
        pub[w, 3] += b
        pub[w, 1] = e
        ep = e
    for h in hs:
        h.close()


class CpuDrafter:
    """Main-process side: shared arrays, W worker processes, publish() / pull()."""

    def __init__(self, L, S, off, W=8, tbits=19, NOCC=16, DEPTH=8, DR=1 << 20):
        self.W, self.T, self.DR = W, 1 << tbits, DR
        O = len(ORDERS)
        spec = dict(tok=((L,), np.int32), off=((S + 1,), np.int64), n=((S,), np.int64), ctl=((8,), np.int64),
                    key=((O, self.T), np.int64), dtok=((O, self.T, DM), np.int32), dsc=((O, self.T, DM), np.float32),
                    dirty=((W, DR), np.int64), pub=((W, 4), np.int64))
        self.shm, self.a, names = [], {}, {}
        for k, (shape, dt) in spec.items():
            sz = int(np.prod(shape)) * np.dtype(dt).itemsize
            h = shared_memory.SharedMemory(create=True, size=max(sz, 8))
            a = np.ndarray(shape, dtype=dt, buffer=h.buf)
            a[...] = 0
            self.shm.append(h); self.a[k] = a; names[k] = h.name
        self.a["off"][:] = off
        self.a["dtok"][...] = -1
        self.taken = np.zeros(W, np.int64)
        ctx = get_context("fork")
        self.procs = [ctx.Process(target=worker, args=(w, W, names, spec, tbits, NOCC, DEPTH), daemon=True) for w in range(W)]
        for p in self.procs:
            p.start()

    def publish(self, streams, n_new, toks):
        """streams: int64 [k]; n_new: their decoded counts; toks: the concatenated new tokens of each (from the old count)."""
        a = self.a
        n0 = a["n"][streams]
        lens = n_new - n0
        if lens.sum():
            idx = np.repeat(a["off"][streams] + n0 - (np.cumsum(lens) - lens), lens) + np.arange(lens.sum())
            a["tok"][idx] = toks
        a["n"][streams] = n_new
        a["ctl"][0] += 1

    def pull(self, uniq=True):
        """Rows (flat o * T + slot) rewritten since the last pull (uniq=False: a row may repeat; engine_coder ILOGS_CPU_FAST=2)."""
        a = self.a
        out = []
        for w in range(self.W):
            c = int(a["pub"][w, 0])
            k0 = self.taken[w]
            if c - k0 > self.DR:
                k0 = c - self.DR
            if c > k0:
                r = np.arange(k0, c) % self.DR
                out.append(a["dirty"][w, r].copy())
            self.taken[w] = c
        if not out:
            return np.zeros(0, np.int64)
        return np.unique(np.concatenate(out)) if uniq else np.concatenate(out)

    def stats(self):
        p = self.a["pub"]
        return dict(workers=self.W, busy_s=[round(float(x) / 1e9, 3) for x in p[:, 2]], entries=int(p[:, 3].sum()),
                    epochs_done=[int(x) for x in p[:, 1]], epochs=int(self.a["ctl"][0]))

    def close(self):
        self.a["ctl"][1] = 1
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        for h in self.shm:
            h.close()
            try:
                h.unlink()
            except FileNotFoundError:
                pass
