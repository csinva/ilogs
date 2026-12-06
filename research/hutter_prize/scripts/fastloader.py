"""Multi-process replacement for pysrc.data.CollatedArticlesDataLoader iteration (single GPU, rank 0 of world 1).

Upstream builds each micro batch in one Python prefetch thread of the training process (per-article numpy copies of
~410 MB of fp16 priors per 2^20-token step), which competes with the thread that launches kernels. Here W worker
processes build whole batches straight into a shared-memory ring of slots; the training process pins the ring once
(cudaHostRegister) and only issues asynchronous host-to-device copies.

The produced batches are the same as upstream's: same epochs and permutations (the upstream loader object is built in
each worker with the same arguments), same article-to-micro-batch grouping (_iter_batch_article_groups), same packing
order and zero padding, padding as its own document in cu_seqlens. With pack=G, G consecutive micro batches of a batch
are laid out back to back and returned as one micro batch (fastpath.pack_micro_batches semantics). Tokens travel as
uint8 and are widened to int64 on the GPU (same values).

Article subsets (off by default; report 01 clusters, sweeps/c01*.txt): the loader kwargs may carry 'articles_file', a .npy
of article indices into article-boundaries.int32. make_ds then restricts the loader to the pieces of those articles
(an article above max_article_tokens is several pieces): the epoch permutations run over the subset only (seed 0) and
the ordered pass visits the subset in file order. Nothing is copied; tokens and priors are read from the same files.
"""
import multiprocessing as mp
from multiprocessing import shared_memory
import numpy as np
import torch

from pysrc.data import Batch, CollatedArticlesDataLoader, MicroBatch

MAX_DOCS = 8192  # per packed micro batch; checked


def _layout(L, V, M):
    """byte offsets of one slot holding M micro batches of L positions"""
    n = M * L
    off = {}
    pos = 0
    for name, nbytes in [('inp', n), ('out', n), ('mask', n), ('priors', n * V * 2)]:
        off[name] = pos
        pos += (nbytes + 4095) // 4096 * 4096
    return off, pos


def _wait(sem, parent):
    """acquire sem, exiting if the training process died (else an orphaned worker keeps the job's stdout open)"""
    import os
    while not sem.acquire(timeout=10):
        if os.getppid() != parent:
            os._exit(1)


def make_ds(kw):
    """CollatedArticlesDataLoader(**kw) and, if kw has 'articles_file', the sorted loader pieces of that article subset
    (else None); the loader's permutations and batch counts then cover the subset only"""
    kw = dict(kw)
    f = kw.pop('articles_file', None)
    seed = kw.pop('data_seed', 0)
    ds = CollatedArticlesDataLoader(**kw)
    if not f:
        if seed:  # data_seed != 0: other epoch permutations of all pieces (0 = upstream's batches exactly)
            rng = np.random.default_rng(seed=seed); n = len(ds._article_starts) - 1
            perms = [rng.permutation(n) for _ in range(ds.epochs)]
            object.__setattr__(ds, '_permutations', perms)
            bpe = [sum(1 for _ in ds._iter_batch_article_groups(q)) for q in perms]
            object.__setattr__(ds, '_batches_per_epoch', bpe); object.__setattr__(ds, '_total_batches', sum(bpe))
        return ds, None
    assert kw.get('max_merge_tokens') is None, 'article subsets are not combined with merging'
    arts = np.unique(np.load(f).astype(np.int64))
    b = np.fromfile(kw['article_boundaries_filename'], dtype=np.int32).astype(np.int64)
    assert len(arts) and arts[0] >= 0 and arts[-1] < len(b) - 1, 'article index out of range'
    owner = np.searchsorted(b, np.asarray(ds._article_starts[:-1]), side='right') - 1  # file article of every piece
    pieces = np.nonzero(np.isin(owner, arts))[0]
    rng = np.random.default_rng(seed=seed)
    perms = [pieces[rng.permutation(len(pieces))] for _ in range(ds.epochs)]
    object.__setattr__(ds, '_permutations', perms)
    bpe = [sum(1 for _ in ds._iter_batch_article_groups(q)) for q in perms]
    assert sum(bpe) > 0, 'article subset too small for one batch'
    object.__setattr__(ds, '_batches_per_epoch', bpe)
    object.__setattr__(ds, '_total_batches', sum(bpe))
    return ds, pieces


def ordered_groups(ds, M, pieces=None):
    """file-order micro batches of ds (as CollatedArticlesDataLoader.iter_ordered_micro_batches: trailing incomplete
    micro batch kept), in groups of M; the last group is padded with empty micro batches. pieces: only these articles"""
    mbs = list(ds._iter_micro_batch_articles(range(ds.n_articles) if pieces is None else pieces.tolist(), drop_last=False))
    groups = [mbs[i:i + M] for i in range(0, len(mbs), M)]
    groups[-1] = groups[-1] + [[] for _ in range(M - len(groups[-1]))]
    return groups


def _worker(w, W, kw, shm_name, n_slots, free_sems, msg_q, M, pack, parent, start=0, ordered=False):
    kw = dict(kw, device=torch.device('cpu'), rank=0, world_size=1)
    ds, pieces = make_ds(kw)
    L, V = ds.micro_batch_tokens, ds.vocabulary_size
    off, slot_bytes = _layout(L, V, M)
    shm = shared_memory.SharedMemory(name=shm_name)
    from multiprocessing import resource_tracker  # the parent owns the segment: do not let this process unlink it
    resource_tracker.unregister(shm._name, 'shared_memory')
    buf = np.frombuffer(shm.buf, dtype=np.uint8)
    tokens, priors_src, starts = ds._tokens, ds._priors, ds._article_starts
    index = 0
    done = 0
    if ordered:
        og = ordered_groups(ds, M, pieces)
        plan = [(0, len(og), og)]
        total = len(og)
    else:
        plan = [(e, ds._batches_per_epoch[e], ds._iter_batch_article_groups(ds._permutations[e])) for e in range(ds.epochs)]
        total = ds._total_batches
    for epoch, n_epoch, it_groups in plan:
        for b_in_epoch, groups in enumerate(it_groups, start=1):
            done += 1
            mine = index % W == w
            index += 1
            if not mine or index - 1 < start:  # batches before `start` (resume) are skipped without reading them
                continue
            slot = (index - 1) % n_slots
            _wait(free_sems[slot], parent)
            base = slot * slot_bytes
            inp = buf[base + off['inp']: base + off['inp'] + M * L]
            out = buf[base + off['out']: base + off['out'] + M * L]
            mask = buf[base + off['mask']: base + off['mask'] + M * L]
            pri = buf[base + off['priors']: base + off['priors'] + M * L * V * 2].view(np.float16).reshape(M * L, V)
            assert len(groups) == M
            cus = []
            for g0 in range(0, M, pack):
                cu = [0]
                for j in range(pack):
                    m = g0 + j
                    p0 = m * L
                    pos = 0
                    for a in groups[m]:
                        s, e = int(starts[a]), int(starts[a + 1])
                        n = e - s - 1
                        inp[p0 + pos: p0 + pos + n] = tokens[s:e - 1]
                        out[p0 + pos: p0 + pos + n] = tokens[s + 1:e]
                        mask[p0 + pos: p0 + pos + n] = 1
                        pri[p0 + pos: p0 + pos + n] = priors_src[s:e - 1]
                        pos += n
                        cu.append(j * L + pos)
                    if pos < L:
                        inp[p0 + pos: p0 + L] = 0
                        out[p0 + pos: p0 + L] = 0
                        mask[p0 + pos: p0 + L] = 0
                        pri[p0 + pos: p0 + L] = 0
                        cu.append((j + 1) * L)
                assert len(cu) <= MAX_DOCS
                cus.append(cu)
            msg_q.put((index - 1, slot, epoch + b_in_epoch / n_epoch, done / total, done == total, cus))
    del buf
    try:
        shm.close()
    except BufferError:  # numpy views of the ring may still be referenced; the process exits next anyway
        pass


class ProcessLoader:
    def __init__(self, loader_kwargs: dict, device, pack: int = 1, workers: int = 3, slots: int = 6, start: int = 0,
                 ordered: bool = False):
        """ordered=True: one pass over the articles in file order (the micro batches of iter_ordered_micro_batches, in
        groups of gradient_accumulation_steps, the last group padded with empty micro batches) for evaluation;
        self.groups lists each batch's micro batch articles"""
        self.start = start  # first batch index to yield (resume after `start` optimizer steps)
        self.ordered = ordered
        self.kw = dict(loader_kwargs)
        self.device = device
        self.pack = pack
        probe, pieces = make_ds(dict(self.kw, device=torch.device('cpu'), rank=0, world_size=1))
        assert self.kw.get('world_size', 1) == 1
        self.L, self.V = probe.micro_batch_tokens, probe.vocabulary_size
        self.M = probe.gradient_accumulation_steps
        assert self.M % pack == 0
        self.total = probe._total_batches
        if ordered:
            self.groups = ordered_groups(probe, probe.gradient_accumulation_steps, pieces)
            self.total = len(self.groups)
        self.gradient_accumulation_steps = self.M
        self.rank, self.world_size = 0, 1
        self.epochs = probe.epochs
        del probe
        self.W, self.S = workers, slots
        assert slots % workers == 0
        self.off, self.slot_bytes = _layout(self.L, self.V, self.M)

    def approximate_length(self):
        return self.total

    def __iter__(self):
        # spawn, not fork: the training process already has CUDA and torch.compile threads, and forking it can deadlock
        import os, sys
        os.environ['PYTHONPATH'] = os.pathsep.join([os.getcwd(), os.path.dirname(os.path.abspath(__file__))] +
                                                   [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])
        ctx = mp.get_context('spawn')
        shm = shared_memory.SharedMemory(create=True, size=self.S * self.slot_bytes)
        host = torch.frombuffer(shm.buf, dtype=torch.uint8)
        torch.cuda.cudart().cudaHostRegister(host.data_ptr(), host.numel(), 0)
        free = [ctx.Semaphore(1) for _ in range(self.S)]
        q = ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(w, self.W, self.kw, shm.name, self.S, free, q, self.M, self.pack, os.getpid(), self.start, self.ordered),
                             daemon=True) for w in range(self.W)]
        # spawned children re-import the parent's __main__ unless it is hidden (train_bench.py and the recipes run their
        # work at import time); the worker only needs this module
        main = sys.modules['__main__']
        saved = {k: getattr(main, k) for k in ('__file__', '__spec__') if hasattr(main, k)}
        if '__file__' in saved:
            del main.__file__
        main.__spec__ = None
        try:
            for p in procs:
                p.start()
        finally:
            for k, v in saved.items():
                setattr(main, k, v)
        pending, prev = {}, None
        L, V, M, G = self.L, self.V, self.M, self.pack
        try:
            for i in range(self.start, self.total):
                while i not in pending:
                    try:
                        msg = q.get(timeout=30)
                    except Exception:  # queue.Empty: fail loudly if a worker died
                        dead = [p.exitcode for p in procs if not p.is_alive() and p.exitcode]
                        if dead:
                            raise RuntimeError(f'fastloader worker died, exit codes {dead}')
                        continue
                    pending[msg[0]] = msg
                _, slot, epoch, frac, last, cus = pending.pop(i)
                base = slot * self.slot_bytes
                o = self.off
                n = M * L
                inp = host[base + o['inp']: base + o['inp'] + n].to(self.device, non_blocking=True)
                out = host[base + o['out']: base + o['out'] + n].to(self.device, non_blocking=True)
                mask = host[base + o['mask']: base + o['mask'] + n].to(self.device, non_blocking=True)
                pri = host[base + o['priors']: base + o['priors'] + n * V * 2].to(self.device, non_blocking=True)
                ev = torch.cuda.Event(); ev.record()
                if prev is not None:  # the previous slot's copies were issued before this step's compute: done by now
                    prev[1].synchronize(); free[prev[0]].release()
                prev = (slot, ev)
                pri = pri.view(torch.float16).view(n, V)
                mbs = []
                for k, cu in enumerate(cus):
                    sl = slice(k * G * L, (k + 1) * G * L)
                    mbs.append(MicroBatch(
                        input_tokens=inp[sl].long()[None], output_tokens=out[sl].long()[None],
                        loss_mask=mask[sl].bool()[None], priors=pri[sl][None],
                        cumulative_sequence_lengths=torch.tensor([cu], dtype=torch.int32).to(self.device, non_blocking=True)))
                yield Batch(micro_batches=mbs, epoch=epoch, fraction_done=frac, is_last=last)
        finally:
            for p in procs:
                p.terminate()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaHostUnregister(host.data_ptr())
            del host
            try:
                shm.close()
            except BufferError:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
