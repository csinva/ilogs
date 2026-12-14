"""gb_fields.extract with the per-text work in forked worker processes (prep speed, 2026-12-12; ILOGS_FIELDS_PAR=1).

Same texts and side blob as gb_fields.extract. The per-text work does not depend on other texts: the candidate scan, the
regex confirm, the timestamp parse and format check, the placeholder replacement, lnum2's line-number runs and ncol's number
spans and column keys. That runs in PROCS long-lived forked workers, each holding a contiguous group of texts. What crosses
texts stays here, in text order: placeholder choice (a reduction of which candidate characters occur), the "auto" drop of a
kind (a reduction of the characters it removed), the field encoders (timestamp deltas, the hex / id LRU), lnum2's format
table, ncol's column state and every LZMA payload. Kinds of gb_xforms other than lnum2 and ncol fall back to gb_fields.extract.
    texts2, side = extract(texts, kinds)   # == gb_fields.extract(texts, kinds)
"""
import lzma
import multiprocessing as mp
import os
import traceback

PROCS = int(os.environ.get("ILOGS_FIELDS_PAR_PROCS", "16"))
XK_OK = ("lnum2", "ncol")
MIN_CHARS = int(os.environ.get("ILOGS_FIELDS_PAR_MIN", str(32 << 20)))  # smaller archives: serial (forking 16 workers cost more than it saved on 6-8 MB, job 2678641)


def _scan(F, kind, t):
    if F.SCAN == "nb":
        from ilogs.archive import fields_scan
        return fields_scan.starts(kind, F.RES[kind], t)
    return [m.start() for m in F.RES[kind].finditer(t)]


def _worker(conn, texts):
    from ilogs.archive import fields as F
    from ilogs.archive import xforms as X
    from ilogs.archive import numcol as NC
    cur, tent, found = list(texts), None, None
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "present":  # which of these characters occur in the current texts
                conn.send({c for c in cmd[1] if any(c in t for t in cur)})
            elif op == "field":  # kind, placeholder: values per text and the characters removed; texts kept tentatively
                kind, ph = cmd[1], cmd[2]
                rx = F.RES[kind]
                vals, tent, diff = [], [], 0
                for t in cur:
                    parts, a, v = [], 0, []
                    for b in _scan(F, kind, t):
                        m = rx.match(t, b)
                        if kind == "ts":
                            p = F._ts_parse(m)
                            if p is None or F._ts_format(*p) != m.group():
                                continue
                            v.append(p)
                        else:
                            v.append(m.group())
                        parts.append(t[a:m.start()]); parts.append(ph); a = m.end()
                    if v:
                        parts.append(t[a:])
                        u = "".join(parts)
                        diff += len(t) - len(u)
                    else:
                        u = t
                    vals.append(v); tent.append(u)
                conn.send((vals, diff))
            elif op == "commit":
                if cmd[1]:
                    cur = tent
                tent = None
                conn.send(True)
            elif op == "lnum2":
                runs, out = [], []
                for t in cur:
                    r, u = X._lnum2_one(t)
                    runs.append(r); out.append(u)
                cur = out
                conn.send(runs)
            elif op == "ncol_find":
                found = [NC.find(t, cmd[1]) for t in cur]
                conn.send(sum(map(len, found)))
            elif op == "ncol_apply":
                ph = cmd[1]
                its = [NC.items(t, ms) for t, ms in zip(cur, found)]
                cur = [NC.replace(t, ms, ph) if ms else t for t, ms in zip(cur, found)]
                found = None
                conn.send(its)
            elif op == "texts":
                conn.send(cur)
            elif op == "exit":
                return
    except BaseException:  # noqa: BLE001
        conn.send(("__error__", traceback.format_exc()))


class _Pool:
    def __init__(self, texts, procs):
        n = sum(len(t) for t in texts)
        bounds, s, a = [0], 0, 0
        for i, t in enumerate(texts):
            s += len(t)
            if s >= n * len(bounds) / procs and i + 1 < len(texts):
                bounds.append(i + 1)
        bounds.append(len(texts))
        self.groups = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        for a, b in self.groups:
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(cc, texts[a:b]), daemon=True)
            p.start(); cc.close()
            self.conns.append(pc); self.procs.append(p)

    def ask(self, *cmd):
        for c in self.conns:
            c.send(cmd)
        out = []
        for c in self.conns:
            r = c.recv()
            if isinstance(r, tuple) and len(r) == 2 and r[0] == "__error__":
                raise RuntimeError("fields_par worker failed:\n" + r[1])
            out.append(r)
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(("exit",))
            except OSError:
                pass
        for p in self.procs:
            p.join()


def _lz(b):
    return lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)


def _field_pay(F, kind, nfield, dec10, res):
    """the kind's encoder over every text's values in text order, LZMA-coded (gb_fields.extract's payload)."""
    enc = F.ENC[kind](nfield)
    if dec10 and kind == "hex":
        enc.dec10 = True
    for vals, _ in res:
        for v in vals:
            enc.reset()
            if kind == "ts":
                for shape, x in v:
                    enc.put(shape, x)
            else:
                for s in v:
                    enc.put(s)
    return _lz(enc.payload())


def extract(texts, kinds, procs=None):
    from ilogs.archive import fields as F
    from ilogs.archive import xforms as X
    from ilogs.archive import numcol as NC
    texts = list(texts)
    procs = PROCS if procs is None else procs
    dec10 = "dec10" in kinds
    kinds = tuple(k for k in kinds if k != "dec10")
    xk = [k for k in kinds if k in X.KINDS]
    from ilogs.procs import can_fork
    if not can_fork() or any(k not in XK_OK for k in xk) or procs <= 1 or len(texts) < 2 or sum(len(t) for t in texts) < MIN_CHARS:
        return F.extract(texts, kinds + (("dec10",) if dec10 else ()), _serial=True)
    kinds = tuple(k for k in kinds if k not in X.KINDS)
    auto = tuple(kinds) == ("auto",)
    kinds = F.KINDS if auto else kinds
    nchar = sum(len(t) for t in texts)
    nfield = nchar // 16 + 16
    pool = _Pool(texts, procs)
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(2)  # the encoders (Python) and LZMA run here while the workers scan the next kind
    try:
        used, pieces = set(), []
        for kind in kinds:
            present = set().union(*pool.ask("present", F.PH_CAND[kind]))  # on the current texts, as _pick_ph
            ph = next((c for c in F.PH_CAND[kind] if c not in used and c not in present), None)  # gb_fields._pick_ph
            if ph is None:
                continue
            used.add(ph)
            res = pool.ask("field", kind, ph)
            diff = sum(d for _, d in res)
            if auto and nchar and diff < F.AUTO_MIN_FRAC[kind] * nchar:
                used.discard(ph)
                pool.ask("commit", False)
                continue
            pool.ask("commit", True)
            pieces.append((kind, ph, ex.submit(_field_pay, F, kind, nfield, dec10, res)))
        for kind in xk:  # gb_xforms.extract: payload None when no text changed
            if kind == "lnum2":
                runs = [r for g in pool.ask("lnum2") for r in g]
                if any(runs):
                    pieces.append((kind, "", ex.submit(lambda r: _lz(X._lnum2_raw(r)), runs)))
            else:  # ncol (gb_numcol.extract)
                pres = set().union(*pool.ask("present", NC.PH_CAND))
                ph = next((c for c in NC.PH_CAND if c not in pres), None)
                if ph is None:
                    continue
                n_take = sum(pool.ask("ncol_find", NC.MIN_SIG))
                if n_take < NC.MIN_COUNT:
                    continue
                its = [x for g in pool.ask("ncol_apply", ph) for x in g]
                pieces.append((kind, "", ex.submit(lambda a: _lz(NC.encode(*a)), (its, ph, n_take, NC.MIN_SIG))))
        out = [t for g in pool.ask("texts") for t in g]
        pieces = [(k, ph, f.result()) for k, ph, f in pieces]
    finally:
        pool.close()
        ex.shutdown()
    head = bytearray()
    F._uv(len(pieces), head)
    for kind, ph, pay in pieces:
        head.append(F.KINDS.index(kind) if kind in F.KINDS else X.CODE0 + X.KINDS.index(kind))
        e = ph.encode(); F._uv(len(e), head); head += e; F._uv(len(pay), head); head += pay
    return out, bytes(head)
