"""Base64 runs to a byte side stream (last round, 2026-12-13; kind "b64" of ilogs/archive/xforms.py, field option "b64"): long runs
of standard base64 whose decoded bytes are incompressible (compressed images and archives, keys, random data) leave the
(hoisted, field-extracted) texts; the side stream holds their decoded bytes, 3 bytes per 4 characters. On such bytes no coder
beats about 6 bits per character, which the side stream reaches with no model step (the model decodes base64 at a low draft
acceptance rate, so these runs are the slowest text to unzip).

Which runs (auto-detected, any text): every maximal run [A-Za-z0-9+/]{MIN_LEN,}={0,2} not touching another word character,
whose length is a multiple of 4, that holds an upper-case letter, a lower-case letter and a digit, and that base64-decodes and
re-encodes to the same characters (canonical padding bits). Per archive, all or nothing: the runs are taken only if they hold
at least MIN_BYTES decoded bytes and LZMA shrinks their concatenated decoded bytes by less than MAX_SAVE (incompressible);
else no-op (no payload). Each run becomes one placeholder character absent from the archive.

Payload (LZMA-coded as a whole by gb_xforms.extract): u8 version 0 | placeholder (UTF-8, varint length first) | varint n runs |
n x varint (quads << 2 | padding) | decoded bytes of every run, in order.
    texts2, raw = extract(texts); restore(texts2, raw) == texts
"""
import base64
import lzma
import re

MIN_LEN = 64
MIN_BYTES = 4096
MAX_SAVE = 0.05
SAMPLE_MIN, SAMPLE_WIN, SAMPLE_LEN, SAMPLE_SHARE = 1 << 20, 64, 16384, 0.01
PH = ("\x07", "\x06", "\x05", "\x04")
RUN_RE = re.compile(r"(?<![\w+/=])[A-Za-z0-9+/]{%d,}={0,2}(?![\w+/=])" % MIN_LEN)
UP, LO, DG = re.compile(r"[A-Z]"), re.compile(r"[a-z]"), re.compile(r"[0-9]")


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


def _ok(r):
    if len(r) % 4 or not (UP.search(r) and LO.search(r) and DG.search(r)):
        return None
    try:
        b = base64.b64decode(r, validate=True)
    except ValueError:
        return None
    return b if base64.b64encode(b).decode("ascii") == r else None


def _sampled(texts):
    """True when the archive is small (full scan) or SAMPLE_WIN windows of SAMPLE_LEN characters, evenly spaced over the archive,
    hold at least SAMPLE_SHARE of their characters in eligible runs (so text without base64 pays only for the windows)"""
    tot = sum(len(t) for t in texts)
    if tot <= SAMPLE_MIN:
        return True
    hit, seen, step, pos = 0, 0, tot / SAMPLE_WIN, 0
    for t in texts:
        for i in range(SAMPLE_WIN):  # window i starts at archive offset i * step (over the texts in order)
            off = int(i * step) - pos
            if off < 0 or off >= len(t):
                continue
            w = t[off:off + SAMPLE_LEN]
            seen += len(w)
            hit += sum(m.end() - m.start() for m in RUN_RE.finditer(w) if _ok(m.group()) is not None)
        pos += len(t)
    return seen > 0 and hit >= SAMPLE_SHARE * seen


def extract(texts):
    ph = next((c for c in PH if not any(c in t for t in texts)), None)
    if ph is None or not _sampled(texts):
        return list(texts), b""
    spans = []  # per text: [(start, end, bytes)]
    for t in texts:
        sp = []
        for m in RUN_RE.finditer(t):
            b = _ok(m.group())
            if b is not None:
                sp.append((m.start(), m.end(), b))
        spans.append(sp)
    data = b"".join(b for sp in spans for _, _, b in sp)
    if len(data) < MIN_BYTES:
        return list(texts), b""
    probe = data[:1 << 20]
    if len(lzma.compress(probe, preset=6)) < (1 - MAX_SAVE) * len(probe):
        return list(texts), b""
    raw = bytearray([0]); e = ph.encode(); _uv(len(e), raw); raw += e
    _uv(sum(len(sp) for sp in spans), raw)
    out = []
    for t, sp in zip(texts, spans):
        parts, a = [], 0
        for s, e_, b in sp:
            n = e_ - s
            pad = len(t[s:e_]) - len(t[s:e_].rstrip("="))
            _uv((n // 4) << 2 | pad, raw)
            parts.append(t[a:s]); parts.append(ph); a = e_
        parts.append(t[a:])
        out.append("".join(parts))
    return out, bytes(raw) + data


class Restorer:
    """restore one text at a time, in archive order (also the streaming unzip's restorer)"""
    def __init__(self, raw):
        assert raw[0] == 0, "unknown b64 version"
        L, p = _ruv(raw, 1); self.ph = raw[p:p + L].decode(); p += L
        n, p = _ruv(raw, p)
        self.lens = []
        for _ in range(n):
            x, p = _ruv(raw, p); self.lens.append(3 * (x >> 2) - (x & 3))
        self.data, self.p, self.i = raw[p:], 0, 0

    def one(self, t):
        if self.ph not in t:
            return t
        sp = t.split(self.ph)
        res = [sp[0]]
        for s in sp[1:]:
            n = self.lens[self.i]; self.i += 1
            res.append(base64.b64encode(self.data[self.p:self.p + n]).decode("ascii")); self.p += n
            res.append(s)
        return "".join(res)


def restore(texts, raw):
    r = Restorer(raw)
    return [r.one(t) for t in texts]
