"""Per-input CPU work of the GB archive in forked worker processes (hoist on zip; unhoist stays inline: its outputs travel back pickled and it lost).

pmap(fn, items, procs) gives [fn(x) for x in items] in order: the workers are forked, inherit the items and fn (nothing is
pickled on the way in; results come back pickled), and never touch CUDA or torch. Groups of consecutive items of about
equal size, 4 per worker. Small jobs (under min_chars characters) run inline. ILOGS_PAR_HOIST=1 turns it on in
ilogs/archive/gb.py; default off. The per-input functions are deterministic, so the outputs are the same either way.
"""
import os

PROCS = int(os.environ.get("ILOGS_PAR_PROCS", "12"))
ON = os.environ.get("ILOGS_PAR_HOIST", "1") == "1"
_JOB = None


def _run(g):
    fn, items = _JOB
    return [fn(items[i]) for i in g]


def pmap(fn, items, procs=None, min_chars=4 << 20, size=len):
    global _JOB
    procs = PROCS if procs is None else procs
    sz = [size(x) for x in items]
    n = sum(sz)
    from ilogs.procs import can_fork
    if procs <= 1 or n < min_chars or len(items) < 2 or not can_fork():  # daemonic process (Pool worker): serial, same outputs
        return [fn(x) for x in items]
    groups, cur, s = [], [], 0
    for i, z in enumerate(sz):
        cur.append(i); s += z
        if s >= n / (4 * procs):
            groups.append(cur); cur, s = [], 0
    if cur:
        groups.append(cur)
    _JOB = (fn, items)
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(procs, len(groups))) as pool:
            res = pool.map(_run, groups, chunksize=1)
    finally:
        _JOB = None
    out = [None] * len(items)
    for g, r in zip(groups, res):
        for i, y in zip(g, r):
            out[i] = y
    return out


def in_child(fn, *args):
    """fn(*args) in one forked, non-daemonic child process (it may fork its own pools), result pickled back through a pipe.
    Used to keep long pure-Python work (gb_fields.extract) off the parent's GIL while the parent drives the GPU."""
    import multiprocessing as mp
    import traceback
    from ilogs.procs import can_fork
    if not can_fork():  # daemonic process (Pool worker): run here
        return fn(*args)
    ctx = mp.get_context("fork")
    r, w = ctx.Pipe(duplex=False)

    def target():
        try:
            w.send((True, fn(*args)))
        except BaseException:  # noqa: BLE001  re-raised in the parent
            w.send((False, traceback.format_exc()))
        w.close()

    p = ctx.Process(target=target, daemon=False)
    p.start()
    w.close()
    ok, res = r.recv()
    p.join()
    if not ok:
        raise RuntimeError("cpu_par.in_child failed:\n" + res)
    return res
