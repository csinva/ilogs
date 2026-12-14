"""Table integer columns to a side stream (last round, 2026-12-13; kind "wcol" of ilogs/archive/xforms.py): in a delimited table
(tab, space or, with the "wcolc" field option, comma separated; auto-detected, any text), the columns that hold plain decimal
integers leave the (hoisted, field-extracted) texts for an LZMA side stream, column by column, so the model no longer decodes
their digits one event each. The text columns stay in the text, still separated by the delimiter.

Detection (fixed rule, no per-set tuning): over a sample of up to SAMPLE lines spread evenly over the archive, the first
delimiter (tab, space[, comma]) for which at least FIELD_SHARE of the non-empty lines split into the same number k >= 2 of
fields; a column is an integer column when at least NUM_SHARE of those k-field lines hold a canonical decimal integer there
(0 or -?[1-9][0-9]{0,17}: no sign on 0, no leading zeros, so int -> str gives the same characters). At least one column must
stay text and the sample must hold at least MIN_LINES such lines; else no-op (no payload).

A line is taken when it splits into exactly k fields and every integer column holds a canonical integer; the text keeps the
other fields joined by the delimiter. A taken line's remaining fields hold no delimiter, so the decoder splits them again and
puts the integers back at their columns. Lines that are not taken stay as they are.

Payload (LZMA-coded as a whole by gb_xforms.extract):
  u8 version 0 | u8 delimiter | varint k | varint m | m x (varint column, u8 mode) | varint n runs | n x varint run length
  (alternating taken / not taken, starting with taken; lines counted over all texts in order) | m x (varint length, column
  values as ASCII decimals joined by "\\n"; mode 1: differences from the column's previous value, the first from 0)
Mode per column: the one whose LZMA size over the column's first MODE_PROBE values is smaller (literal on ties).
    texts2, raw = extract(texts); restore(texts2, raw) == texts
"""
import lzma
import re

SAMPLE = 20000
FIELD_SHARE = 0.9
NUM_SHARE = 0.95
MIN_LINES = 256
MODE_PROBE = 1 << 16
INT_RE = re.compile(r"0|-?[1-9][0-9]{0,17}\Z")


def _uv(x, out):
    while x >= 0x80:
        out.append((x & 0x7F) | 0x80); x >>= 7
    out.append(x)


def _ruv(b, p):
    x = s = 0
    while True:
        c = b[p]; p += 1
        x |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return x, p


def _isint(s):
    return INT_RE.fullmatch(s) is not None


def _sample(texts):
    lines = [ln for t in texts for ln in t.split("\n")] if sum(len(t) for t in texts) < (64 << 20) else None
    if lines is None:  # large archives: lines from up to 64 evenly spaced windows of each text
        lines = []
        for t in texts:
            step = max(1, len(t) // 64)
            for a in range(0, len(t), step):
                lines += t[a:a + 65536].split("\n")[1:-1]
    if len(lines) > SAMPLE:
        st = len(lines) / SAMPLE
        lines = [lines[int(i * st)] for i in range(SAMPLE)]
    return [ln for ln in lines if ln]


def detect(texts, seps=("\t", " ")):
    """(delimiter, k, integer columns) or None"""
    lines = _sample(texts)
    if len(lines) < MIN_LINES:
        return None
    for sep in seps:
        cnt = {}
        split = [ln.split(sep) for ln in lines]
        for f in split:
            cnt[len(f)] = cnt.get(len(f), 0) + 1
        k, c = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))
        if k < 2 or c < FIELD_SHARE * len(lines) or c < MIN_LINES:
            continue
        rows = [f for f in split if len(f) == k]
        cols = [j for j in range(k) if sum(1 for f in rows if _isint(f[j])) >= NUM_SHARE * len(rows)]
        if cols and len(cols) < k:
            return sep, k, cols
    return None


def _lz(s):
    return len(lzma.compress(s.encode(), preset=9 | lzma.PRESET_EXTREME))


def extract(texts, seps=("\t", " ")):
    d = detect(texts, seps)
    if d is None:
        return list(texts), b""
    sep, k, cols = d
    cs = set(cols)
    keep = [j for j in range(k) if j not in cs]
    vals = [[] for _ in cols]
    runs, cur, n = [], True, 0
    out = []
    for t in texts:
        lines = t.split("\n")
        for i, ln in enumerate(lines):
            f = ln.split(sep)
            take = len(f) == k and all(_isint(f[j]) for j in cols)
            if take != cur:
                runs.append(n); n, cur = 0, take
            n += 1
            if take:
                for q, j in enumerate(cols):
                    vals[q].append(f[j])
                lines[i] = sep.join(f[j] for j in keep)
        out.append("\n".join(lines))
    runs.append(n)
    if not vals[0]:
        return list(texts), b""
    raw = bytearray([0, ord(sep)])
    _uv(k, raw); _uv(len(cols), raw)
    streams = []
    for q, j in enumerate(cols):
        lit = "\n".join(vals[q])
        iv = [int(v) for v in vals[q]]
        dl = "\n".join(str(b - a) for a, b in zip([0] + iv[:-1], iv))
        probe = min(len(iv), MODE_PROBE)
        mode = 1 if _lz("\n".join(str(b - a) for a, b in zip([0] + iv[:probe - 1], iv[:probe]))) < _lz("\n".join(vals[q][:probe])) else 0
        _uv(j, raw); raw.append(mode)
        streams.append((dl if mode else lit).encode())
    _uv(len(runs), raw)
    for r in runs:
        _uv(r, raw)
    for s in streams:
        _uv(len(s), raw); raw += s
    return out, bytes(raw)


class Restorer:
    """restore one text at a time, in archive order (also the streaming unzip's restorer): r.one(t) == restore(texts, raw)[i]"""
    def __init__(self, raw):
        assert raw[0] == 0, "unknown wcol version"
        self.sep = chr(raw[1]); p = 2
        self.k, p = _ruv(raw, p)
        m, p = _ruv(raw, p)
        self.cols, self.modes = [], []
        for _ in range(m):
            j, p = _ruv(raw, p); self.cols.append(j); self.modes.append(raw[p]); p += 1
        nr, p = _ruv(raw, p)
        self.runs = []
        for _ in range(nr):
            r, p = _ruv(raw, p); self.runs.append(r)
        self.vals = []
        for _ in range(m):
            L, p = _ruv(raw, p)
            self.vals.append(iter(raw[p:p + L].decode().split("\n")) if L else iter(()))
            p += L
        self.prev = [0] * m
        self.ri, self.left, self.take = 0, self.runs[0], True
        self.keep = [j for j in range(self.k) if j not in set(self.cols)]

    def _next_take(self):
        while self.left == 0:
            self.ri += 1; self.left = self.runs[self.ri]; self.take = not self.take
        self.left -= 1
        return self.take

    def one(self, t):
        lines = t.split("\n")
        sep, k, cols, keep = self.sep, self.k, self.cols, self.keep
        for i, ln in enumerate(lines):
            if not self._next_take():
                continue
            g = ln.split(sep)
            f = [None] * k
            for j, x in zip(keep, g):
                f[j] = x
            for q, j in enumerate(cols):
                v = next(self.vals[q])
                if self.modes[q]:
                    self.prev[q] += int(v); v = str(self.prev[q])
                f[j] = v
            lines[i] = sep.join(f)
        return "\n".join(lines)


def restore(texts, raw):
    r = Restorer(raw)
    return [r.one(t) for t in texts]
