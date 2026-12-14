"""Numeric-column side stream (preprocessing round 4, 2026-12-12; kind "ncol" of ilogs/archive/xforms.py): high-precision decimal
numbers leave the (hoisted, field-extracted) texts for a side stream, so the LLM no longer decodes their digits one event each.

Why: Qwen tokenizes every digit as its own token, and the trailing digits of a printed double ("858.7259224878162") are close to
uniform, so the model spends about log2(10) bits and one speculation miss on each of them. On held-out system logs such floats
are 25% of the residual tokens and 37% of the simulated unzip steps (data/benchmarks/results/pre/profile_heldout_syslog.json);
a side coder matches the model's bits on them (both near 3.3 bits per digit) without any model step.

Which numbers (auto-detected, any text): every decimal literal -?[0-9]+.[0-9]{6,} (find(): not inside a word, version
string or IP address) with at least MIN_SIG significant digits (default 14; ILOGS_NCOL_MIN_SIG). Short numbers,
integers (counters, ports, epochs) and everything the model predicts well stay in the text. No-op (no payload) when an archive
has fewer than MIN_COUNT such numbers.

Coding (per number, in text order; the column key is the up to 6 characters before the number with digit runs folded to '#'
plus how many numbers this line has given to the stream so far, so the decoder rebuilds it from the restored left context):
  op byte  : 0 = the key's last value again, 4 = a recent value of any key (recency rank among distinct values, as the hex
             field LRU; repeated lines), 1 = literal with the key's last shape, 2 = literal with a new shape (sign, integer
             digit count, fraction digit count follow in the shape stream), 3 = delta from the key's last value with its shape
             (zigzag varint in the delta stream; taken when it is shorter than the digits and reformats exactly)
  digits   : literal digits as ASCII (LZMA codes uniform digits at about 3.4 bits and catches repeating decimals)
Streams are LZMA-coded one by one; the payload starts with the placeholder character (absent from the archive) and MIN_SIG.
    texts2, raw = extract(texts); restore(texts2, raw) == texts
"""
import lzma
import os
import re

from ilogs.archive.fields import _LRU

FOLD_RE = re.compile(r"\d+")
MIN_SIG = int(os.environ.get("ILOGS_NCOL_MIN_SIG", "14"))
MIN_FRAC = int(os.environ.get("ILOGS_NCOL_MIN_FRAC", "6"))
FRAC_RE = re.compile(r"\.[0-9]{%d,}" % MIN_FRAC)  # literal prefix: Python's re finds these fast (0.06 s per 64 MB of enwik8)
BAD = re.compile(r"[\w.\-+]")
MIN_COUNT = int(os.environ.get("ILOGS_NCOL_MIN_COUNT", "256"))
PH_CAND = ["\x18", "\x19", "\x1a", "\x1b", "\x0e", "\x0b"]
CTX = 6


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


def _sig(s):
    return len(s.lstrip("-").replace(".", "").lstrip("0"))


def _shape(s):
    neg = s[0] == "-"
    b = s[1:] if neg else s
    ip, _, fp = b.partition(".")
    return (int(neg), len(ip), len(fp)), ip + fp


def _fmt(sh, digits):
    neg, il, fl = sh
    return ("-" if neg else "") + digits[:il] + ("." + digits[il:] if fl else "")


def find(t, min_sig):
    """[(start, end)] of the numbers to take: -?[0-9]+.[0-9]{MIN_FRAC,} with at least min_sig significant digits, not preceded
    by a word character, '.', '-' or '+' (before the sign, if any) and not followed by a word character or '.'."""
    out = []
    for m in FRAC_RE.finditer(t):
        j, e = m.start(), m.end()
        i = j
        while i > 0 and "0" <= t[i - 1] <= "9":
            i -= 1
        if i == j or (e < len(t) and BAD.match(t, e)):
            continue
        if i > 0 and t[i - 1] == "-":
            i -= 1
        if i > 0 and BAD.match(t, i - 1):
            continue
        if out and out[-1][1] > i:
            continue
        if _sig(t[i:e]) >= min_sig:
            out.append((i, e))
    return out


def _key(left, k):
    return FOLD_RE.sub("#", left[-2 * CTX:])[-CTX:] + chr(48 + min(k, 63))


def _value(sh, digits):
    return -int(digits) if sh[0] else int(digits)


def _from_value(sh, v):
    """digits string of v under shape sh, or None when v does not fit the shape exactly."""
    neg, il, fl = sh
    if (v < 0) != bool(neg) or (v == 0 and neg):
        return None
    d = str(abs(v)).zfill(il + fl)
    return d if len(d) == il + fl else None


class _State:
    def __init__(self):
        self.last = {}  # key -> (shape, digits)


def extract(texts, min_sig=None):
    """(texts with the chosen numbers replaced by the placeholder, raw payload); payload None-equivalent (b"") when unused."""
    min_sig = MIN_SIG if min_sig is None else min_sig
    texts = list(texts)
    ph = next((c for c in PH_CAND if not any(c in t for t in texts)), None)
    if ph is None:
        return texts, b""
    found = [find(t, min_sig) for t in texts]
    n_take = sum(map(len, found))
    if n_take < MIN_COUNT:
        return texts, b""
    out = [replace(t, ms, ph) for t, ms in zip(texts, found)]
    return out, encode([items(t, ms) for t, ms in zip(texts, found)], ph, n_take, min_sig)


def items(t, ms):
    """[(number, column key)] of text t's numbers ms (find's spans), in order: the per-text part of the coding."""
    res, line_start, k = [], 0, 0
    for ms_, me_ in ms:
        ls = t.rfind("\n", 0, ms_) + 1
        if ls != line_start:
            line_start, k = ls, 0
        res.append((t[ms_:me_], _key(t[max(ls, ms_ - 2 * CTX):ms_], k)))
        k += 1
    return res


def replace(t, ms, ph):
    parts, a = [], 0
    for ms_, me_ in ms:
        parts.append(t[a:ms_]); parts.append(ph); a = me_
    parts.append(t[a:])
    return "".join(parts)


def encode(its, ph, n_take, min_sig):
    """raw payload from every text's items (in text order); its state runs across texts."""
    st = _State()
    lru, clock, f = {}, 0, _LRU(n_take)
    s_op, s_sh, s_dig, s_del, s_rk = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    for it in its:
        for s, key in it:
            sh, dg = _shape(s)
            prev = st.last.get(key)
            seen = lru.get(s)
            if prev is not None and prev == (sh, dg):
                s_op.append(0)
            elif seen is not None:  # a recent value of any column: its recency rank among distinct values
                s_op.append(4); _uv(f.pre(clock + 1) - f.pre(seen + 1), s_rk)
            else:
                done = False
                if prev is not None and prev[0] == sh:
                    d = _value(sh, dg) - _value(sh, prev[1])
                    z = 2 * d if d >= 0 else -2 * d - 1
                    if z.bit_length() <= 3.3 * len(dg) - 8 and _from_value(sh, _value(sh, prev[1]) + d) == dg:
                        s_op.append(3); _uv(z, s_del); done = True
                if not done:
                    if prev is not None and prev[0] == sh:
                        s_op.append(1)
                    else:
                        s_op.append(2); s_sh.append(sh[0] * 128 + min(sh[1], 127)); _uv(sh[2], s_sh)
                        if sh[1] >= 127:
                            _uv(sh[1] - 127, s_sh)
                    s_dig += dg.encode()
            if seen is not None:
                f.add(seen, -1)
            clock += 1; lru[s] = clock; f.add(clock, 1)
            st.last[key] = (sh, dg)
    hb = bytearray()
    e = ph.encode(); _uv(len(e), hb); hb += e; _uv(min_sig, hb)
    for b in (s_op, s_sh, s_dig, s_del, s_rk):
        z = lzma.compress(bytes(b), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
        _uv(len(z), hb); hb += z
    return bytes(hb)


def _unraw(z):
    return lzma.decompress(z, format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])


class Restorer:
    """restore one text at a time, in archive order (also the streaming unzip's restorer)."""
    def __init__(self, raw):
        p = 0
        L, p = _ruv(raw, p); self.ph = raw[p:p + L].decode(); p += L
        self.min_sig, p = _ruv(raw, p)
        st = []
        for _ in range(5):
            L, p = _ruv(raw, p); st.append(_unraw(raw[p:p + L])); p += L
        self.op, self.sh, self.dig, self.dl, self.rk = st
        self.po = self.ps = self.pd = self.pl = self.pr = 0
        self.last = {}
        self.clock, self.f, self.by_t, self.t_of = 0, _LRU(len(self.op)), {}, {}

    def one(self, t):
        ph = self.ph
        if ph not in t:
            return t
        sp = t.split(ph)
        res = [sp[0]]
        k = 0
        line = sp[0][sp[0].rfind("\n") + 1:]
        for seg in sp[1:]:
            key = _key(line[-2 * CTX:], k)
            o = self.op[self.po]; self.po += 1
            prev = self.last.get(key)
            if o == 0:
                sh, dg = prev
            elif o == 4:
                r, self.pr = _ruv(self.rk, self.pr)
                sh, dg = _shape(self.by_t[self._kth_recent(r + 1)])
            elif o == 3:
                z, self.pl = _ruv(self.dl, self.pl)
                d = z // 2 if z % 2 == 0 else -(z + 1) // 2
                sh = prev[0]
                dg = _from_value(sh, _value(sh, prev[1]) + d)
            else:
                if o == 1:
                    sh = prev[0]
                else:
                    b = self.sh[self.ps]; self.ps += 1
                    fl, self.ps = _ruv(self.sh, self.ps)
                    il = b & 127
                    if il >= 127:
                        x, self.ps = _ruv(self.sh, self.ps); il += x
                    sh = (b >> 7, il, fl)
                n = sh[1] + sh[2]
                dg = self.dig[self.pd:self.pd + n].decode(); self.pd += n
            self.last[key] = (sh, dg)
            s = _fmt(sh, dg)
            t0 = self.t_of.get(s)
            if t0 is not None:
                self.f.add(t0, -1); del self.by_t[t0]
            self.clock += 1; self.by_t[self.clock] = s; self.t_of[s] = self.clock; self.f.add(self.clock, 1)
            res.append(s); res.append(seg)
            nl = seg.rfind("\n")
            if nl >= 0:
                line, k = seg[nl + 1:], 0
            else:
                line, k = line + s + seg, k + 1
            if len(line) > 4 * CTX:
                line = line[-2 * CTX:]
        return "".join(res)


    def _kth_recent(self, r):
        """the live use time with exactly r - 1 live times after it (gb_fields._HexDec's Fenwick descent)."""
        rem = self.f.pre(self.clock + 1) - r + 1
        pos, step = 0, 1 << self.f.n.bit_length()
        while step:
            nx = pos + step
            if nx <= self.f.n and self.f.t[nx] < rem:
                pos = nx; rem -= self.f.t[nx]
            step >>= 1
        return pos


def restore(texts, raw):
    r = Restorer(raw)
    return [r.one(t) for t in texts]
