"""Streaming GB archive unzip (ILOGS_UNZIP_STREAM=1, default off): the CPU post-processing of each input (pair expansion,
copy expansion, detokenize, field restore, unhoist) runs in a forked worker process while the GPU is still decoding the
other segments, instead of after the whole decode.

Order. The coder admits segments input by input (jobs in archive order), except the last `cap` jobs, which keep the
longest-first order so the drain (the phase after the queue empties) is as before; inputs then finish all through the run.
The decoded tokens do not depend on the order (each segment is decoded from its own bits by the exact integer engine;
drafts only choose which rows a step verifies), so the texts are the same.

Parent (EngineCoder._decode_spec hooks): start(jobs) forks the worker before the decode; order(...) gives the admission
order; on_done(finished jobs, g) copies their tokens from the GPU log (one gather per host sync) and, once every segment of
an input is in, sends the input's events to the worker; finish() collects the texts. A receiver thread takes the texts as
the worker sends them.
Worker: inputs in archive order; events -> tokens (pairs.expand), the copy list expanded incrementally over the global
token array (sources always sit earlier), then for every input whose tokens are complete: fast_detok (the tokenizer's
single-text decode where it does not apply), gb_fields.Restorer, unhoist. Same functions as decompress_archive's
post-processing, one input at a time, so the strings are the same.
"""
import os
import threading

import numpy as np

ON = os.environ.get("ILOGS_UNZIP_STREAM", "1") == "1"


class _Expander:
    """gb_archive.expand over a growing residual: feed(r) appends residual tokens and fills G as far as they allow."""

    def __init__(self, copies, total, n_res):
        self.c = np.asarray(copies, dtype=np.int64).reshape(-1, 3)
        self.G = np.empty(total, dtype=np.int32)
        self.R = np.empty(n_res, dtype=np.int32)
        self.total, self.nr = total, 0
        self.o = self.p = self.ci = 0

    def feed(self, r):
        r = np.asarray(r)
        if self.nr + len(r) > len(self.R):
            raise ValueError("GB residual length mismatch")
        self.R[self.nr:self.nr + len(r)] = r; self.nr += len(r)
        G, R, c = self.G, self.R, self.c
        while True:
            tgt = int(c[self.ci, 0]) if self.ci < len(c) else self.total
            take = min(tgt - self.o, self.nr - self.p)
            if take < 0:
                raise ValueError("bad GB copy")
            G[self.o:self.o + take] = R[self.p:self.p + take]; self.o += take; self.p += take
            if self.o < tgt or self.ci >= len(c):
                return self.o
            i, j, L = (int(v) for v in c[self.ci])
            if not 0 <= j < i or i + L > self.total:
                raise ValueError("bad GB copy")
            if j + L <= i:
                G[i:i + L] = G[j:j + L]
            else:
                d = i - j
                for q in range(0, L, d):
                    m = min(d, L - q)
                    G[i + q:i + q + m] = G[j + q:j + q + m]
            self.o = i + L; self.ci += 1


def _worker(rx, tx, counts, copies, pr, fside, flags, fd, fast):
    from ilogs.archive import pairs as P
    from ilogs.archive import hoist as hoist_mod
    rest = None
    if fside is not None:
        from ilogs.archive import fields as gb_fields
        rest = gb_fields.Restorer(fside)
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    total = int(offs[-1])
    n_res = total - int(np.asarray(copies, dtype=np.int64).reshape(-1, 3)[:, 2].sum())
    ex = _Expander(copies, total, n_res)
    n = len(counts)
    pend, nin, nout = {}, 0, 0
    while True:
        m = rx.recv()
        if m is None:
            break
        pend[m[0]] = m[1]
        while nin in pend:
            ev = pend.pop(nin); nin += 1
            o = ex.feed(P.expand(ev, pr) if pr is not None else ev)
            while nout < n and offs[nout + 1] <= o:
                ids = ex.G[offs[nout]:offs[nout + 1]]
                s = fd.decode(ids) if fd is not None else None
                if s is None:
                    s = fast.decode(ids.tolist(), skip_special_tokens=False)
                if rest is not None:
                    s = rest.one(s)
                if flags is not None and flags[nout]:
                    s = hoist_mod.unhoist(s)
                tx.send((nout, s)); nout += 1
    if nin != n or nout != n or ex.o != total or ex.p != ex.nr:
        raise ValueError(f"streaming unzip incomplete: {nin}/{nout} of {n} inputs, {ex.o} of {total} tokens")
    tx.send(None)


class Stream:
    def __init__(self, coder, counts, copies, pr, fside):
        from ilogs.tok import detok as fast_detok
        self.coder, self.counts, self.copies, self.pr, self.fside = coder, list(counts), copies, pr, fside
        self.fd = fast_detok.get(coder.tok)
        self.texts, self.err, self.proc = [None] * len(self.counts), None, None
        self.stats = dict(sent=0, gather_s=0.0)

    # ---- hooks called by EngineCoder._decode_spec
    def start(self, jobs):
        import multiprocessing as mp
        import time
        ctx = mp.get_context("fork")
        self.job_in = [j[0] for j in jobs]
        self.left = np.bincount([j[0] for j in jobs if j[2][0] > 0], minlength=len(self.counts)).astype(np.int64)  # segments still decoding per input (the coder skips empty ones)
        self.seg_k = {}
        for jj, j in enumerate(jobs):
            self.seg_k[jj] = j[3][1] if len(j) > 3 else 0
        self.parts = {}
        r1, w1 = ctx.Pipe(duplex=False)
        r2, w2 = ctx.Pipe(duplex=False)
        flags = self.coder._hflags_dec if self.coder.hoist else None
        fast = getattr(self.coder.tok, "_tokenizer", None)

        def run():
            w1.close(); r2.close()
            try:
                _worker(r1, w2, self.counts, self.copies, self.pr, self.fside, flags, self.fd, fast)
            except BaseException as e:  # noqa: BLE001
                import traceback
                w2.send(("error", traceback.format_exc()))
                raise SystemExit(1) from e

        t = time.time()
        self.proc = ctx.Process(target=run, daemon=True)
        self.proc.start()
        r1.close(); w2.close()
        self.tx, self.rx = w1, r2
        import queue
        self.q = queue.Queue()  # sends go through a thread: a full pipe never blocks the decode loop
        self.th = threading.Thread(target=self._recv, daemon=True)
        self.th.start()
        self.ts = threading.Thread(target=self._send, daemon=True)
        self.ts.start()
        self.stats["fork_s"] = round(time.time() - t, 3)
        for i in np.flatnonzero(self.left == 0):  # inputs with no coded segment (all copies or empty)
            self.q.put((int(i), np.zeros(0, dtype=np.int64))); self.stats["sent"] += 1

    def order(self, counts, cap):
        n = len(counts)
        K = min(n, cap)
        head = list(range(n - K))
        return head + sorted(range(n - K, n), key=lambda j: -counts[j])

    def on_done(self, fin, g, async_=False):
        """Finished jobs' tokens to the worker. async_ (ILOGS_UNZIP_PIPE): the gather goes to pinned memory without a host
        sync and is handed over at the next call (its copy is done by then); on_done([], g, True) flushes it."""
        import time
        import torch
        t = time.time()
        if async_ and getattr(self, "_pend", None) is not None:
            pf, ptok, pev = self._pend; self._pend = None
            pev.synchronize()
            self._hand(pf, ptok.numpy())
        if not fin:
            self.stats["gather_s"] += time.time() - t
            return
        if not hasattr(self, "off_np"):
            self.off_np = g.off.cpu().numpy()
            self.cnt_np = g.count.cpu().numpy()
        a = self.off_np[fin]; c = self.cnt_np[fin]
        idx = np.repeat(a - (np.cumsum(c) - c), c) + np.arange(int(c.sum()))
        if async_:
            th = torch.empty(len(idx), dtype=g.tok.dtype, pin_memory=True)
            th.copy_(g.tok[torch.from_numpy(idx).pin_memory().to(g.tok.device, non_blocking=True)], non_blocking=True)
            ev = torch.cuda.Event(); ev.record()
            self._pend = (list(fin), th, ev)
        else:
            self._hand(fin, g.tok[torch.from_numpy(idx).to(g.tok.device)].cpu().numpy())
        self.stats["gather_s"] += time.time() - t

    def _hand(self, fin, tok):
        c = self.cnt_np[fin]
        ends = np.cumsum(c)
        for jj, e, n_ in zip(fin, ends, c):
            i = self.job_in[jj]
            self.parts.setdefault(i, {})[self.seg_k[jj]] = tok[e - n_:e]
            self.left[i] -= 1
            if self.left[i] == 0:
                ps = self.parts.pop(i)
                self.q.put((i, np.concatenate([ps[k] for k in sorted(ps)])))
                self.stats["sent"] += 1

    # ---- sender, receiver and end
    def _send(self):
        try:
            while True:
                m = self.q.get()
                self.tx.send(m)
                if m is None:
                    return
        except (BrokenPipeError, OSError):
            self.err = self.err or "streaming unzip worker pipe closed"

    def _recv(self):
        try:
            while True:
                m = self.rx.recv()
                if m is None:
                    return
                if m[0] == "error":
                    self.err = m[1]; return
                self.texts[m[0]] = m[1]
        except EOFError:
            self.err = self.err or "streaming unzip worker exited"

    def finish(self):
        import time
        t = time.time()
        self.q.put(None)
        self.ts.join()
        self.th.join()
        self.proc.join()
        self.stats["finish_wait_s"] = round(time.time() - t, 3)
        if self.err:
            raise RuntimeError("streaming unzip failed:\n" + self.err)
        if any(x is None for x in self.texts):
            raise RuntimeError("streaming unzip: missing texts")
        return self.texts

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.kill()
