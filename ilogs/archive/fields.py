"""GB field side streams (report 01b Table 0b, header levers; 01c Sec. 4.1): move typed fields out of the (hoisted) texts
into side streams coded by simple classical coders, so the LLM codes fewer and easier tokens.

Each kind replaces a field by one placeholder character absent from the whole archive and appends its value to a side
stream; restore() puts the values back in order of appearance. Kinds:
  ts   : ISO-like timestamps YYYY-MM-DD[T ]HH:MM:SS[.,f{1,9}][Z|+-HH[:]MM]: shape (separators, fraction digits, zone text)
         from a per-archive table, the fraction's trailing-zero count, and the value delta-coded against the previous
         timestamp of the same text (any shape; zigzag varints), then LZMA.
  hex  : UUIDs and runs of 16-64 hex digits of one letter case: an LRU dictionary over the archive (rank of the value
         among earlier distinct values, or a new literal as packed nibbles), then LZMA.
  id   : random API ids (toolu_01..., call_..., msg_...): the hex LRU with base-62 literals and a prefix table.
A field is taken only where its codec gives back the exact characters (no leading-zero, case or calendar surprises).

Side blob: varint n_kinds | per kind: kind byte, placeholder (UTF-8, varint length), varint len | LZMA payload.
    texts2, side = extract(texts, ("ts", "hex")); restore(texts2, side) == texts
The archive applies it after hoist and before tokenization (gb_archive.compress_archive fields=...), so hoisted JSON stays valid.
"""
import calendar
import lzma
import os
import re


KINDS = ("ts", "hex", "id")
PH_CAND = {"ts": ["\x1d", "\x17", "\x16", "\x15"], "hex": ["\x1c", "\x14", "\x13", "\x12"], "id": ["\x1f", "\x11", "\x10", "\x0f"]}

TS_RE = re.compile(r"(?<!\d)(\d{4})-(\d\d)-(\d\d)([T ])(\d\d):(\d\d):(\d\d)(?:([.,])(\d{1,9}))?(Z|[+-]\d\d:?\d\d)?(?!\d)")
HEX_RE = re.compile(r"(?<![0-9A-Za-z_])(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}|[0-9a-f]{16,64}|[0-9A-F]{16,64})(?![0-9A-Za-z_])")


def _unxz(pay):
    """a payload: an xz stream (version-2 archives; first byte 0xFD) or b"\x00" + raw bytes (compact archives, ilogs/archive/compact.py)"""
    return bytes(pay[1:]) if pay[:1] == b"\x00" else lzma.decompress(pay)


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


def _zz(x):
    return 2 * x if x >= 0 else -2 * x - 1


def _unzz(z):
    return z // 2 if z % 2 == 0 else -(z + 1) // 2


# ---- timestamps -------------------------------------------------------------------------------------------------------
def _ts_parse(m):
    """(shape, value) or None: value = seconds since 0001-01-01 * 10^f + fraction."""
    Y, Mo, D, sep, h, mi, s, fs, fr, tz = m.groups()
    Y, Mo, D, h, mi, s = int(Y), int(Mo), int(D), int(h), int(mi), int(s)
    if not (1 <= Mo <= 12 and 1 <= D <= calendar.monthrange(max(Y, 1), Mo)[1] and h < 24 and mi < 60 and s < 60 and Y >= 1):
        return None
    f = len(fr) if fr else 0
    secs = calendar.timegm((Y, Mo, D, h, mi, s)) + 62135596800  # from 0001-01-01: non-negative
    shape = f"{sep}{fs or ''}{f}{tz or ''}"
    return shape, secs * 10 ** f + (int(fr) if fr else 0)


def _ts_format(shape, v):
    sep, rest = shape[0], shape[1:]
    fs = rest[0] if rest and rest[0] in ".," else ""
    rest = rest[len(fs):]
    k = 0
    while k < len(rest) and rest[k].isdigit():
        k += 1
    f, tz = int(rest[:k]), rest[k:]
    secs, fr = divmod(v, 10 ** f) if f else (v, 0)
    import time as _t
    tt = _t.gmtime(secs - 62135596800) if secs >= 62135596800 else None
    if tt is None:  # years before 1970 are fine for gmtime on Linux, but be safe with datetime
        import datetime as _d
        d = _d.datetime(1, 1, 1) + _d.timedelta(seconds=secs)
        Y, Mo, D, h, mi, s = d.year, d.month, d.day, d.hour, d.minute, d.second
    else:
        Y, Mo, D, h, mi, s = tt[:6]
    out = f"{Y:04d}-{Mo:02d}-{D:02d}{sep}{h:02d}:{mi:02d}:{s:02d}"
    if f:
        out += fs + f"{fr:0{f}d}"
    return out + tz


def _ts_f(shape):
    r = shape[1:].lstrip(".,")
    return int(r[:len(r) - len(r.lstrip("0123456789"))] or 0)


class _TsEnc:
    """streams: shape ids (bytes; 255 escapes to a varint), trailing-zero counts z of the fraction, and the value in units of
    10^z fraction digits as a zigzag delta from the previous timestamp of the text (any shape, compared in nanoseconds)."""
    def __init__(self):
        self.shapes, self.sid = [], {}
        self.s_ids, self.s_z, self.s_val = bytearray(), bytearray(), bytearray()
        self.prev = 0

    def reset(self):
        self.prev = 0

    def take(self, m):
        p = _ts_parse(m)
        if p is None:
            return False
        shape, v = p
        if _ts_format(shape, v) != m.group():
            return False
        self.put(shape, v)
        return True

    def put(self, shape, v):
        """the stream part of take, for a timestamp already parsed and checked (ilogs/archive/fields_par.py)."""
        if shape not in self.sid:
            self.sid[shape] = len(self.shapes); self.shapes.append(shape)
        k = self.sid[shape]
        if k < 255:
            self.s_ids.append(k)
        else:
            self.s_ids.append(255); _uv(k - 255, self.s_ids)
        f = _ts_f(shape)
        z = 0
        while z < f and v % 10 ** (z + 1) == 0:
            z += 1
        self.s_z.append(z)
        u = 10 ** (9 - f + z)  # nanoseconds per coded unit
        _uv(_zz(v // 10 ** z - self.prev // u), self.s_val)
        self.prev = v * 10 ** (9 - f)

    def payload(self):
        hb = bytearray(); _uv(len(self.shapes), hb)
        for s in self.shapes:
            e = s.encode(); _uv(len(e), hb); hb += e
        _uv(len(self.s_ids), hb); _uv(len(self.s_z), hb)
        return bytes(hb) + bytes(self.s_ids) + bytes(self.s_z) + bytes(self.s_val)


class _TsDec:
    def __init__(self, raw):
        p = 0
        n, p = _ruv(raw, p)
        self.shapes = []
        for _ in range(n):
            L, p = _ruv(raw, p); self.shapes.append(raw[p:p + L].decode()); p += L
        L, p = _ruv(raw, p)
        Lz, p = _ruv(raw, p)
        self.ids, self.ip = raw[p:p + L], 0
        self.zs, self.zp = raw[p + L:p + L + Lz], 0
        self.raw, self.p = raw, p + L + Lz
        self.fs = [_ts_f(s) for s in self.shapes]
        self.prev = 0

    def reset(self):
        self.prev = 0

    def next(self):
        k = self.ids[self.ip]; self.ip += 1
        if k == 255:
            x, self.ip = _ruv(self.ids, self.ip); k = 255 + x
        z = self.zs[self.zp]; self.zp += 1
        f = self.fs[k]
        d, self.p = _ruv(self.raw, self.p)
        v = (self.prev // 10 ** (9 - f + z) + _unzz(d)) * 10 ** z
        self.prev = v * 10 ** (9 - f)
        return _ts_format(self.shapes[k], v)


# ---- hex / UUID ---------------------------------------------------------------------------------------------------------
def _hex_shape(s):
    """(shape byte, nibble string): bit 0 upper case, bit 1 UUID dashes; length from the literal."""
    up = any(c in "ABCDEF" for c in s)
    return int(up) | 2 * int("-" in s), s.replace("-", "").lower()


def _d10n(n):
    """bytes of an n-digit decimal literal: ceil(log2(10^n) / 8)."""
    return ((10 ** n - 1).bit_length() + 7) // 8


class _LRU:
    """rank queries in O(log n): a Fenwick tree over use times (rank = number of values used after this value's last use)."""
    def __init__(self, cap):
        self.n = cap + 2; self.t = [0] * (self.n + 1)  # a list: Python ints beat numpy scalars here

    def add(self, i, d):
        i += 1
        while i <= self.n:
            self.t[i] += d; i += i & -i

    def pre(self, i):  # sum over [0, i)
        s = 0
        while i > 0:
            s += self.t[i]; i -= i & -i
        return s


class _HexEnc:
    """LRU over distinct values: a repeat codes 1 + its recency rank (values used since its last use, via a Fenwick tree over
    use times), a new value 0 and the literal (shape byte, nibble count, packed nibbles)."""
    def __init__(self, cap):
        self.lru, self.s_ctl, self.s_lit, self.clock, self.f = {}, bytearray(), bytearray(), 0, _LRU(cap)

    dec10 = False  # [round 4] decimal-only literals as base-10 integers (shape bit 2; kinds "dec10"), about log2(10) bits a digit

    def lit_enc(self, s):
        if self.dec10 and s.isdigit() and s.isascii():
            self.s_lit.append(4); _uv(len(s), self.s_lit)
            self.s_lit += int(s).to_bytes(_d10n(len(s)), "big")
            return
        sh, nib = _hex_shape(s)
        self.s_lit.append(sh); _uv(len(nib), self.s_lit)
        self.s_lit += bytes.fromhex(nib + "0" * (len(nib) % 2))

    def reset(self):
        pass

    def take(self, m):
        return self.put(m.group())

    def put(self, s):
        last = self.lru.get(s)
        if last is not None:
            _uv(self.f.pre(self.clock + 1) - self.f.pre(last + 1) + 1, self.s_ctl)
            self.f.add(last, -1)
        else:
            _uv(0, self.s_ctl)
            self.lit_enc(s)
        self.clock += 1; self.lru[s] = self.clock; self.f.add(self.clock, 1)
        return True

    def payload(self):
        hb = bytearray(); _uv(len(self.s_ctl), hb)
        return bytes(hb) + bytes(self.s_ctl) + bytes(self.s_lit)


class _HexDec:
    def __init__(self, raw, cap):
        L, p = _ruv(raw, 0)
        self.ctl, self.cp = raw[p:p + L], 0
        self.raw, self.p = raw, p + L
        self.clock, self.f, self.by_t = 0, _LRU(cap), {}

    def lit_dec(self):
        sh = self.raw[self.p]; self.p += 1
        n, self.p = _ruv(self.raw, self.p)
        if sh & 4:  # [round 4] decimal literal (dec10)
            nb = _d10n(n)
            v = int.from_bytes(self.raw[self.p:self.p + nb], "big"); self.p += nb
            return str(v).zfill(n)
        nb = (n + 1) // 2
        nib = self.raw[self.p:self.p + nb].hex()[:n]; self.p += nb
        if sh & 2:
            nib = f"{nib[:8]}-{nib[8:12]}-{nib[12:16]}-{nib[16:20]}-{nib[20:]}"
        return nib.upper() if sh & 1 else nib

    def reset(self):
        pass

    def _kth_recent(self, r):
        """the live use time with exactly r - 1 live times after it (Fenwick descent to prefix count total - r + 1)."""
        rem = self.f.pre(self.clock + 1) - r + 1
        pos, step = 0, 1 << self.f.n.bit_length()
        while step:
            nx = pos + step
            if nx <= self.f.n and self.f.t[nx] < rem:
                pos = nx; rem -= self.f.t[nx]
            step >>= 1
        return pos

    def next(self):
        r, self.cp = _ruv(self.ctl, self.cp)
        if r:
            t = self._kth_recent(r); s = self.by_t.pop(t); self.f.add(t, -1)
        else:
            s = self.lit_dec()
        self.clock += 1; self.by_t[self.clock] = s; self.f.add(self.clock, 1)
        return s


B62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
B62I = {c: i for i, c in enumerate(B62)}


class _IdEnc(_HexEnc):
    """random API ids (toolu_01..., call_..., msg_...): the same LRU; a literal is the prefix (an archive table: 0 = new prefix
    follows as length + bytes, else 1 + its index), the body length and the body as a base-62 integer in
    ceil(len * log2(62) / 8) bytes."""
    def __init__(self, cap):
        super().__init__(cap); self.pre = {}

    def lit_enc(self, s):
        k = s.index("_") + 1
        pf, body = s[:k], s[k:]
        if pf in self.pre:
            _uv(self.pre[pf] + 1, self.s_lit)
        else:
            _uv(0, self.s_lit); e = pf.encode(); _uv(len(e), self.s_lit); self.s_lit += e; self.pre[pf] = len(self.pre)
        v = 0
        for c in body:
            v = v * 62 + B62I[c]
        self.s_lit.append(len(body)); self.s_lit += v.to_bytes(_b62n(len(body)), "big")


def _b62n(n):
    return (62 ** n - 1).bit_length() // 8 + 1


class _IdDec(_HexDec):
    def __init__(self, raw, cap):
        super().__init__(raw, cap); self.pre = []

    def lit_dec(self):
        k, self.p = _ruv(self.raw, self.p)
        if k:
            pf = self.pre[k - 1]
        else:
            L, self.p = _ruv(self.raw, self.p); pf = self.raw[self.p:self.p + L].decode(); self.p += L; self.pre.append(pf)
        n = self.raw[self.p]; self.p += 1
        nb = _b62n(n)
        v = int.from_bytes(self.raw[self.p:self.p + nb], "big"); self.p += nb
        out = []
        for _ in range(n):
            v, r = divmod(v, 62); out.append(B62[r])
        return pf + "".join(reversed(out))


# id: a lower-case prefix ending in "_" and a body of 16-40 letters and digits with at least one digit, upper and lower case letter
ID_RE = re.compile(r"(?<![A-Za-z0-9_])[a-z]{2,8}_(?=[A-Za-z0-9]*[0-9])(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[a-z])[A-Za-z0-9]{16,40}(?![A-Za-z0-9_])")
RES = {"ts": TS_RE, "hex": HEX_RE, "id": ID_RE}
ENC = {"ts": lambda cap: _TsEnc(), "hex": _HexEnc, "id": _IdEnc}
DEC = {"ts": lambda raw, cap: _TsDec(raw), "hex": _HexDec, "id": _IdDec}


def _pick_ph(texts, kind, used):
    for c in PH_CAND[kind]:
        if c not in used and not any(c in t for t in texts):
            return c
    return None


# "auto": every kind, but a kind whose fields cover less than this share of the characters is skipped (timestamps on enwik8
# and held-out agent traces cost 0.1-0.16% ratio for under 1% fewer steps; data/benchmarks/results/gb_fields/summary.json)
AUTO_MIN_FRAC = {"ts": 0.01, "hex": 0.0, "id": 0.0}


PROCS = int(os.environ.get("ILOGS_FIELDS_PROCS", "8"))  # regex scans in forked workers (Python re runs at about 40 MB/s)
SCAN = os.environ.get("ILOGS_FIELDS_SCAN", "nb")  # default nb since v19.4  # [prep speed] "nb": numba candidate scan instead of finditer in forked workers (same starts)
_JOB = None  # (kind, texts) inherited by the forked workers


def _scan(g):
    kind, texts = _JOB
    return [[m.start() for m in RES[kind].finditer(texts[i])] for i in g]


def _spans(kind, texts):
    """per text: the start of every finditer match of kind's regex. Workers are forked (they inherit the texts and run only
    the regex; they never touch CUDA or torch), so nothing is imported or pickled on the way in."""
    if SCAN == "nb":  # [prep speed] numba candidate scan + rx.match confirm: the same starts (ilogs/archive/fields_scan.py)
        from ilogs.archive import fields_scan
        return fields_scan.spans(kind, RES[kind], texts)
    global _JOB
    n = sum(len(t) for t in texts)
    groups, cur, sz = [], [], 0  # about 4 groups per worker, consecutive texts
    for i, t in enumerate(texts):
        cur.append(i); sz += len(t)
        if sz >= n / (4 * max(PROCS, 1)):
            groups.append(cur); cur, sz = [], 0
    if cur:
        groups.append(cur)
    _JOB = (kind, texts)
    try:
        from ilogs.procs import can_fork
        if PROCS <= 1 or n < (8 << 20) or not can_fork():  # not can_fork: daemonic process (Pool worker), serial
            res = [_scan(g) for g in groups]
        else:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(PROCS) as pool:
                res = pool.map(_scan, groups, chunksize=1)
    finally:
        _JOB = None
    out = [None] * len(texts)
    for g, r in zip(groups, res):
        for i, x in zip(g, r):
            out[i] = x
    return out


PAR = os.environ.get("ILOGS_FIELDS_PAR", "1") == "1"  # default on since v19.7  # [prep speed] per-text work in forked workers (ilogs/archive/fields_par.py; same output)


def extract(texts, kinds=KINDS, _serial=False):
    """(texts with fields replaced by placeholders, side blob). kinds: a tuple of KINDS, or ("auto",)."""
    post = [k for k in kinds if k in ("wcol", "wcolc", "b64")]
    if post:  # [last round] table integer columns (gb_wcol), then base64 runs (gb_b64), after every other kind (so restored
        # first); the rest exactly as without them
        from ilogs.archive import b64 as gb_b64
        from ilogs.archive import wcol as gb_wcol
        from ilogs.archive import xforms as gb_xforms
        texts, side = extract(texts, tuple(k for k in kinds if k not in post), _serial)
        n, p = _ruv(side, 0)
        add = []
        for k in sorted(post, key=lambda k: k == "b64"):
            if k == "b64":
                texts, raw = gb_b64.extract(texts)
            else:
                texts, raw = gb_wcol.extract(texts, ("\t", " ", ",") if k == "wcolc" else ("\t", " "))
            if raw:
                add.append((gb_xforms.CODE0 + gb_xforms.KINDS.index("b64" if k == "b64" else "wcol"), lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)))
        if not add:
            return texts, side
        head = bytearray(); _uv(n + len(add), head)
        head += side[p:]
        for kb, pay in add:
            head.append(kb); _uv(0, head); _uv(len(pay), head); head += pay
        return texts, bytes(head)
    if PAR and not _serial:
        from ilogs.archive import fields_par
        return fields_par.extract(texts, kinds)
    texts = list(texts)
    # [gb_xforms hook, header round 2] kinds of ilogs/archive/xforms.py (e.g. "lnum") run after the field kinds; "auto" may be combined
    from ilogs.archive import xforms as gb_xforms
    dec10 = "dec10" in kinds  # [round 4] pseudo-kind: decimal-only hex literals as base-10 integers (the decoder reads shape bit 2)
    kinds = tuple(k for k in kinds if k != "dec10")
    xk = [k for k in kinds if k in gb_xforms.KINDS]
    kinds = tuple(k for k in kinds if k not in gb_xforms.KINDS)
    auto = tuple(kinds) == ("auto",)
    kinds = KINDS if auto else kinds
    nchar = sum(len(t) for t in texts)
    nfield = sum(len(t) for t in texts) // 16 + 16  # a hex field has at least 16 characters
    head, used = bytearray(), set()
    pieces = []
    for kind in kinds:
        ph = _pick_ph(texts, kind, used)
        if ph is None:
            continue
        used.add(ph)
        enc = ENC[kind](nfield)
        if dec10 and kind == "hex":
            enc.dec10 = True
        out = []
        rx = RES[kind]
        for t, sp in zip(texts, _spans(kind, texts)):
            enc.reset()
            parts, a = [], 0
            for b in sp:  # the matches finditer gives, found in worker processes; re-matched here at their starts
                m = rx.match(t, b)
                if enc.take(m):
                    parts.append(t[a:m.start()]); parts.append(ph); a = m.end()
            parts.append(t[a:])
            out.append("".join(parts))
        if auto and nchar and sum(len(t) - len(u) for t, u in zip(texts, out)) < AUTO_MIN_FRAC[kind] * nchar:
            used.discard(ph)
            continue
        texts = out
        pay = lzma.compress(enc.payload(), preset=9 | lzma.PRESET_EXTREME)
        pieces.append((kind, ph, pay))
    for kind in xk:  # [gb_xforms hook] no placeholder; kind byte gb_xforms.CODE0 + index
        texts, pay = gb_xforms.extract(kind, texts)
        if pay is not None:
            pieces.append((kind, "", pay))
    _uv(len(pieces), head)
    for kind, ph, pay in pieces:
        head.append(KINDS.index(kind) if kind in KINDS else gb_xforms.CODE0 + gb_xforms.KINDS.index(kind))
        e = ph.encode(); _uv(len(e), head); head += e; _uv(len(pay), head); head += pay
    return texts, bytes(head)


def restore(texts, side):
    n, p = _ruv(side, 0)
    pieces = []
    from ilogs.archive import xforms as gb_xforms  # [gb_xforms hook]
    for _ in range(n):
        kb = side[p]; p += 1
        kind = KINDS[kb] if kb < gb_xforms.CODE0 else gb_xforms.KINDS[kb - gb_xforms.CODE0]
        L, p = _ruv(side, p); ph = side[p:p + L].decode(); p += L
        L, p = _ruv(side, p); raw = side[p:p + L] if kind in gb_xforms.KINDS else _unxz(side[p:p + L]); p += L
        pieces.append((kind, ph, raw))
    texts = list(texts)
    for kind, ph, raw in reversed(pieces):  # undo in reverse order of extraction
        if kind in gb_xforms.KINDS:  # [gb_xforms hook]
            texts = gb_xforms.restore(kind, texts, raw); continue
        dec = DEC[kind](raw, sum(t.count(ph) for t in texts) + 16)
        out = []
        for t in texts:
            dec.reset()
            sp = t.split(ph)
            out.append(sp[0] + "".join(dec.next() + s for s in sp[1:]))
        texts = out
    return texts



class Restorer:
    """restore() one text at a time, in archive order (the streaming unzip, gb_archive ILOGS_UNZIP_STREAM): r.one(text) ==
    restore(texts, side)[k] for the k-th call. The hex / id LRU capacity is the kind's field count (one control varint per
    field) instead of the placeholder count over all texts: the Fenwick descent gives the same ranks for any capacity at
    least the clock. Raises NotImplementedError for an xform kind without a streaming restorer."""
    def __init__(self, side):
        from ilogs.archive import xforms as gb_xforms
        n, p = _ruv(side, 0)
        self.steps = []
        for _ in range(n):
            kb = side[p]; p += 1
            kind = KINDS[kb] if kb < gb_xforms.CODE0 else gb_xforms.KINDS[kb - gb_xforms.CODE0]
            L, p = _ruv(side, p); ph = side[p:p + L].decode(); p += L
            L, p = _ruv(side, p); raw = side[p:p + L] if kind in gb_xforms.KINDS else _unxz(side[p:p + L]); p += L
            if kind in gb_xforms.KINDS:
                if kind not in gb_xforms.STREAM:
                    raise NotImplementedError(kind)
                self.steps.append((None, gb_xforms.STREAM[kind](_unxz(raw))))
            else:
                cap = 16
                if kind != "ts":
                    L2, q = _ruv(raw, 0)
                    cap += sum(1 for b in raw[q:q + L2] if b < 0x80)
                self.steps.append((ph, DEC[kind](raw, cap)))
        self.steps.reverse()  # undo in reverse order of extraction

    def one(self, t):
        for ph, dec in self.steps:
            if ph is None:
                t = dec.one(t); continue
            dec.reset()
            sp = t.split(ph)
            t = sp[0] + "".join(dec.next() + s for s in sp[1:])
        return t
