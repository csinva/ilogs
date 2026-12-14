"""Fast candidate scan for the gb_fields regexes (prep speed work, 2026-12-12; ILOGS_FIELDS_SCAN=nb, default off).

gb_fields._spans runs each kind's regex (TS_RE, HEX_RE, ID_RE) with finditer over every text, in forked workers: Python's
re scans 16-26 MB/s per core for these patterns (no literal prefix), about 1.9 s of the 4 s fields stage per 64 MB on 8 cores.
Here a numba kernel over the text's code points lists every position where a match of the kind could start (a necessary
condition, so a superset of the match starts), and the same compiled regex confirms each candidate with rx.match(t, p) in
order, skipping candidates inside the previous match. finditer's next match is the first position at or after the previous
match's end where rx.match succeeds, and every such position is a candidate, so the starts are exactly finditer's.

Necessary conditions (ASCII characters at fixed offsets; lookbehinds and digits are left to rx.match):
  ts : t[p+4] = t[p+7] = '-', t[p+10] in 'T ', t[p+13] = t[p+16] = ':'
  hex: t[p-1] not in [0-9A-Za-z_] and a run of >= 16 [0-9A-Fa-f] at p, or exactly 8 followed by '-' (UUID)
  id : t[p-1] not in [0-9A-Za-z_], t[p], t[p+1] in [a-z], a '_' at p+2..p+8 after lower-case letters only, then >= 16
       [0-9A-Za-z]
    starts = spans(kind, texts)   # == [[m.start() for m in RES[kind].finditer(t)] for t in texts]
"""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _isw(c):  # [0-9A-Za-z_]
    return (48 <= c <= 57) or (65 <= c <= 90) or (97 <= c <= 122) or c == 95


@njit(cache=True, nogil=True)
def _ishex(c):
    return (48 <= c <= 57) or (65 <= c <= 70) or (97 <= c <= 102)


@njit(cache=True, nogil=True)
def _cand_ts(a, out):
    n, k = len(a), 0
    for p in range(n - 16):
        if a[p + 4] == 45 and a[p + 7] == 45 and a[p + 13] == 58 and a[p + 16] == 58 and (a[p + 10] == 84 or a[p + 10] == 32):
            out[k] = p; k += 1
    return k


@njit(cache=True, nogil=True)
def _cand_hex(a, out):
    n, k = len(a), 0
    p = n - 1
    # backward pass: h[p] = length of the hex run starting at p
    h = np.zeros(n + 1, np.int32)
    while p >= 0:
        h[p] = h[p + 1] + 1 if _ishex(a[p]) else 0
        p -= 1
    for p in range(n):
        if (h[p] >= 16 or (h[p] == 8 and p + 8 < n and a[p + 8] == 45)) and (p == 0 or not _isw(a[p - 1])):
            out[k] = p; k += 1
    return k


@njit(cache=True, nogil=True)
def _cand_id(a, out):
    n, k = len(a), 0
    for p in range(n - 2):
        c = a[p]
        if not (97 <= c <= 122) or not (97 <= a[p + 1] <= 122) or (p > 0 and _isw(a[p - 1])):
            continue
        j = 2
        while j <= 8 and p + j < n and 97 <= a[p + j] <= 122:
            j += 1
        if j <= 8 and p + j < n and a[p + j] == 95:
            q = p + j + 1
            while q < n and q - (p + j + 1) < 16 and _isw(a[q]) and a[q] != 95:
                q += 1
            if q - (p + j + 1) >= 16:
                out[k] = p; k += 1
    return k


@njit(cache=True, nogil=True)
def _cand(kind, a, out):
    """one entry point (one compiled signature per array type: loading each from numba's cache costs 0.1-0.4 s)."""
    if kind == 0:
        return _cand_ts(a, out)
    if kind == 1:
        return _cand_hex(a, out)
    return _cand_id(a, out)


KID = {"ts": 0, "hex": 1, "id": 2}


def warm():
    """load (or compile) the kernel for both array types, once per process (gb_archive calls it at import when on)."""
    for t in ("x" * 32, "\u00e9" * 32):  # read-only frombuffer arrays, as code_points gives (a different numba type than writable)
        _cand(0, code_points(t), np.empty(32, np.int64))


def code_points(t):
    """the text as a numpy array of code points (uint8 view for ASCII text, else uint32 from UTF-32)."""
    if t.isascii():
        return np.frombuffer(t.encode("ascii"), dtype=np.uint8)
    return np.frombuffer(t.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)


def starts(kind, rx, t, a=None):
    """finditer starts of rx (the kind's regex) in t, via the kernel's candidates."""
    a = code_points(t) if a is None else a
    if len(a) == 0:
        return []
    out = np.empty(len(a), dtype=np.int64)
    k = _cand(KID[kind], a, out)
    res, end = [], 0
    for p in out[:k].tolist():
        if p < end:
            continue
        m = rx.match(t, p)
        if m is not None:
            res.append(p); end = max(m.end(), p + 1)
    return res


def spans(kind, rx, texts):
    return [starts(kind, rx, t) for t in texts]
