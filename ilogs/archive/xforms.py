"""GB text transforms, round 2 of the header levers (report 01b Table 0b row 15; data/benchmarks/gb_header2_*.py): reversible
rewrites of the (hoisted, field-extracted) texts that remove content a simple rule predicts exactly, so the model codes fewer
events. They ride in the gb_fields side blob (header flag 128) as kind bytes 16 + index, after the field kinds, and are undone
first on restore (reverse order of extraction).

Kinds:
  lnum : line-number prefixes of tool outputs ("     12→" Claude Code Read, "12\t" / "    12\t" cat -n / nl): runs of >= MIN_RUN
         consecutive lines whose prefix is f"{n:>W}{sep}" with n counting up by 1 lose the prefix; the side stream lists the
         runs (line gap from the previous run, first number, length, format index), LZMA-coded.
  lnum2: lnum with grep -n output too: separators ":" and "-" (one class: grep -n -C marks matches "N:" and context "N-";
         each line's choice is a side byte), on top of "→" and tab.
  jkeys: object keys of compact JSON lines (a line starting with "{" whose keys sit right after "{" or "," and are followed
         by ":"): the line's key sequence becomes a template from a per-archive list (move-to-front rank + 1 per line starting
         with "{", 0 = untouched), and every '"key":' is removed; the decoder finds the key slots by scanning the stripped line.
  dline: whole lines of >= DLINE_MIN bytes that repeat an earlier line of the archive (any text, in order) become one
         placeholder character absent from the archive; the side stream holds each one's recency rank among the distinct
         eligible lines (the gb_fields LRU / Fenwick tree), LZMA-coded. Catches repeats below the GB copy threshold.

  wdict: recurring long strings (round 3, data/benchmarks/gb_header3_*.py): maximal runs of non-delimiter characters
         (no whitespace, quotes, brackets, ",;=|" or control characters) of >= WD_MINLEN characters that occur >= WD_MINCNT
         times in the archive are all (first occurrence included, so repeated regions stay repeated and GB copies hold)
         replaced by one placeholder absent from the archive. Per occurrence the side stream codes which string it is,
         predicted from the preceding text: 0/1/2 = the string last seen after the same 32/12/4 preceding characters,
         3 = the next new string of the dictionary, 4 + r = move-to-front rank r; the dictionary (strings in order of first
         use) follows. LZMA-coded. Data agnostic; no-op when no string recurs enough. Falsified (round 3,
         results/gb_header3/summary.json): the removed tokens are mostly model hits while each placeholder is a miss, so
         simulated steps drop <= 0.4% on PairLogs at 1.3-12% ratio loss; syslog gains (wd16.8: -11% steps, +4.6% ratio)
         but clp_logs loses (+16-29% steps: shortened repeats fall below the GB copy threshold).
  ncol : high-precision decimal numbers (>= 14 significant digits, >= 6 fraction digits) to a numeric-column side stream
         (round 4, ilogs/archive/numcol.py): per number a column key from the left context, repeat / recent-value / delta /
         literal ops and LZMA-coded ASCII digits. Its payload is already LZMA-coded per stream.
  wcol : integer columns of a tab / space (/ comma) delimited table to an LZMA side stream (last round, ilogs/archive/wcol.py);
         run last, by gb_fields.extract, for the field options "wcol" (tab, space) and "wcolc" (also comma).
  b64  : long runs of incompressible base64 to a byte side stream (last round, ilogs/archive/b64.py); run last, by gb_fields.extract.
  wline: wdict on whole lines (>= WL_MINLEN characters, >= WL_MINCNT occurrences; ILOGS_WLINE="MINLEN,MINCNT").
         Falsified the same way (<= 1% fewer steps for 2.5-4.5% ratio loss on PairLogs / agent).

    texts2, pay = extract("lnum", texts); restore("lnum", texts2, pay) == texts
"""
import lzma
import os
import re

KINDS = ("lnum", "dline", "lnum2", "jkeys", "wdict", "wline", "ncol", "wcol", "b64")  # ncol: ilogs/archive/numcol.py (round 4); wcol: gb_wcol.py, b64: gb_b64.py
CODE0 = 16  # kind byte in the gb_fields side blob = CODE0 + KINDS.index(kind)

MIN_RUN = int(os.environ.get("ILOGS_LNUM_MIN_RUN", "3"))
LNUM_RE = re.compile(r"( *)(\d{1,9})(→|\t)")
SEPS = ("→", "\t")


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


def _pfx(n, W, s):
    return f"{n:>{W}}{SEPS[s]}"


def _lnum_runs(lines):
    """[(first line, first number, length, W, sep index)] of maximal runs, length >= MIN_RUN."""
    runs, i, N = [], 0, len(lines)
    while i < N:
        m = LNUM_RE.match(lines[i])
        if m is None or (m.group(2)[0] == "0" and len(m.group(2)) > 1):
            i += 1; continue
        n0, s = int(m.group(2)), SEPS.index(m.group(3))
        W = len(m.group(1)) + len(m.group(2)) if m.group(1) else 0
        if _pfx(n0, W, s) != m.group():
            i += 1; continue
        j = i + 1
        while j < N and lines[j].startswith(_pfx(n0 + j - i, W, s)):
            j += 1
        if j - i >= MIN_RUN:
            runs.append((i, n0, j - i, W, s)); i = j
        else:
            i += 1
    return runs


def _lnum_extract(texts):
    fmts, fid = [], {}
    s_n, s_gap, s_k, s_f = bytearray(), bytearray(), bytearray(), bytearray()
    out = []
    for t in texts:
        lines = t.split("\n")
        runs = _lnum_runs(lines)
        _uv(len(runs), s_n)
        prev = 0
        for i, n0, k, W, s in runs:
            f = fid.setdefault((W, s), len(fid))
            if f == len(fmts):
                fmts.append((W, s))
            _uv(i - prev, s_gap); _uv(n0, s_gap); _uv(k, s_k); _uv(f, s_f)
            for q in range(k):
                lines[i + q] = lines[i + q][len(_pfx(n0 + q, W, s)):]
            prev = i + k
        out.append("\n".join(lines) if runs else t)
    hb = bytearray(); _uv(len(fmts), hb)
    for W, s in fmts:
        _uv(W, hb); hb.append(s)
    for b in (s_n, s_gap, s_k):
        _uv(len(b), hb)
    return out, bytes(hb + s_n + s_gap + s_k + s_f)


def _lnum_restore(texts, raw):
    p = 0
    nf, p = _ruv(raw, p)
    fmts = []
    for _ in range(nf):
        W, p = _ruv(raw, p); fmts.append((W, raw[p])); p += 1
    L = []
    for _ in range(3):
        x, p = _ruv(raw, p); L.append(x)
    sn, sg, sk, sf = p, p + L[0], p + L[0] + L[1], p + L[0] + L[1] + L[2]
    out = []
    for t in texts:
        r, sn = _ruv(raw, sn)
        if not r:
            out.append(t); continue
        lines = t.split("\n")
        prev = 0
        for _ in range(r):
            g, sg = _ruv(raw, sg); n0, sg = _ruv(raw, sg); k, sk = _ruv(raw, sk); f, sf = _ruv(raw, sf)
            W, s = fmts[f]
            i = prev + g
            for q in range(k):
                lines[i + q] = _pfx(n0 + q, W, s) + lines[i + q]
            prev = i + k
        out.append("\n".join(lines))
    return out


DLINE_MIN = int(os.environ.get("ILOGS_DLINE_MIN", "16"))
DLINE_PH = ("\x0e", "\x01", "\x02", "\x03")


def _dline_extract(texts):
    from ilogs.archive.fields import _LRU
    ph = next((c for c in DLINE_PH if not any(c in t for t in texts)), None)
    if ph is None:
        return texts, b""
    nl = sum(t.count("\n") + 1 for t in texts)
    lru, f, clock, ctl, out, hits = {}, _LRU(nl + 2), 0, bytearray(), [], 0
    for t in texts:
        lines = t.split("\n")
        for q, ln in enumerate(lines):
            if len(ln) < DLINE_MIN:
                continue
            last = lru.get(ln)
            if last is not None:
                _uv(f.pre(clock + 1) - f.pre(last + 1), ctl)
                f.add(last, -1); lines[q] = ph; hits += 1
            clock += 1; lru[ln] = clock; f.add(clock, 1)
        out.append("\n".join(lines))
    if not hits:
        return texts, b""
    e = ph.encode()
    return out, bytes([len(e)]) + e + bytes(ctl)


def _dline_restore(texts, raw):
    from ilogs.archive.fields import _LRU
    L = raw[0]; ph = raw[1:1 + L].decode(); p = 1 + L
    nl = sum(t.count("\n") + 1 for t in texts)
    f, clock, by_t, out = _LRU(nl + 2), 0, {}, []
    for t in texts:
        lines = t.split("\n")
        for q, ln in enumerate(lines):
            if ln == ph:
                r, p = _ruv(raw, p)
                rem = f.pre(clock + 1) - r  # the live time with exactly r live times after it
                pos, step = 0, 1 << f.n.bit_length()
                while step:
                    nx = pos + step
                    if nx <= f.n and f.t[nx] < rem:
                        pos = nx; rem -= f.t[nx]
                    step >>= 1
                ln = by_t.pop(pos); f.add(pos, -1); lines[q] = ln
            elif len(ln) < DLINE_MIN:
                continue
            else:
                pass
            clock += 1; by_t[clock] = ln; f.add(clock, 1)
        out.append("\n".join(lines))
    return out


SEPS2 = ("\u2192", "\t", ":", "-")
CLS2 = (0, 1, 2, 2)
LNUM2_RE = re.compile(r"( *)(\d{1,9})(\u2192|\t|:|-)")


def _lnum2_runs(lines):
    """[(first line, first number, length, W, class, [sep index per line])] of maximal runs, length >= MIN_RUN."""
    runs, i, N = [], 0, len(lines)
    while i < N:
        m = LNUM2_RE.match(lines[i])
        if m is None or (m.group(2)[0] == "0" and len(m.group(2)) > 1):
            i += 1; continue
        n0, s0 = int(m.group(2)), SEPS2.index(m.group(3))
        W = len(m.group(1)) + len(m.group(2)) if m.group(1) else 0
        if f"{n0:>{W}}" + SEPS2[s0] != m.group():
            i += 1; continue
        c = CLS2[s0]
        seps, j = [s0], i + 1
        while j < N:
            h = f"{n0 + j - i:>{W}}"
            ln = lines[j]
            if not ln.startswith(h) or len(ln) <= len(h):
                break
            sj = SEPS2.index(ln[len(h)]) if ln[len(h)] in SEPS2 else -1
            if sj < 0 or CLS2[sj] != c:
                break
            seps.append(sj); j += 1
        if j - i >= MIN_RUN:
            runs.append((i, n0, j - i, W, c, seps)); i = j
        else:
            i += 1
    return runs


def _lnum2_extract(texts):
    runs, out = zip(*[_lnum2_one(t) for t in texts]) if texts else ((), ())
    return list(out), _lnum2_raw(runs)


def _lnum2_one(t):
    """(runs, text without the run line numbers): the per-text part of _lnum2_extract."""
    lines = t.split("\n")
    runs = _lnum2_runs(lines)
    for i, n0, k, W, c, seps in runs:
        for q in range(k):
            lines[i + q] = lines[i + q][len(f"{n0 + q:>{W}}") + 1:]
    return runs, ("\n".join(lines) if runs else t)


def _lnum2_raw(runs_per_text):
    """the side stream from every text's runs, in text order (the format table grows across texts)."""
    fmts, fid = [], {}
    s_n, s_gap, s_k, s_f, s_sep = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    for runs in runs_per_text:
        _uv(len(runs), s_n)
        prev = 0
        for i, n0, k, W, c, seps in runs:
            f = fid.setdefault((W, c), len(fid))
            if f == len(fmts):
                fmts.append((W, c))
            _uv(i - prev, s_gap); _uv(n0, s_gap); _uv(k, s_k); _uv(f, s_f)
            if c == 2:
                s_sep.extend(x - 2 for x in seps)
            prev = i + k
    hb = bytearray(); _uv(len(fmts), hb)
    for W, c in fmts:
        _uv(W, hb); hb.append(c)
    for b in (s_n, s_gap, s_k, s_f):
        _uv(len(b), hb)
    return bytes(hb + s_n + s_gap + s_k + s_f + s_sep)


def _lnum2_restore(texts, raw):
    r = Lnum2Restorer(raw)
    return [r.one(t) for t in texts]


class Lnum2Restorer:
    """_lnum2_restore one text at a time, in order (the streaming unzip, gb_archive ILOGS_UNZIP_STREAM)."""
    def __init__(self, raw):
        p = 0
        nf, p = _ruv(raw, p)
        self.fmts = []
        for _ in range(nf):
            W, p = _ruv(raw, p); self.fmts.append((W, raw[p])); p += 1
        L = []
        for _ in range(4):
            x, p = _ruv(raw, p); L.append(x)
        self.sn, self.sg, self.sk, self.sf = p, p + L[0], p + L[0] + L[1], p + L[0] + L[1] + L[2]
        self.ss = self.sf + L[3]
        self.raw = raw

    def one(self, t):
        raw, fmts = self.raw, self.fmts
        r, self.sn = _ruv(raw, self.sn)
        if not r:
            return t
        sg, sk, sf, ss = self.sg, self.sk, self.sf, self.ss
        lines = t.split("\n")
        prev = 0
        for _ in range(r):
            g, sg = _ruv(raw, sg); n0, sg = _ruv(raw, sg); k, sk = _ruv(raw, sk); f, sf = _ruv(raw, sf)
            W, c = fmts[f]
            i = prev + g
            for q in range(k):
                if c == 2:
                    sep = SEPS2[2 + raw[ss]]; ss += 1
                else:
                    sep = SEPS2[c]
                lines[i + q] = f"{n0 + q:>{W}}" + sep + lines[i + q]
            prev = i + k
        self.sg, self.sk, self.sf, self.ss = sg, sk, sf, ss
        return "\n".join(lines)


def _jk_split(line):
    """(stripped line, tuple of key literals without quotes) or None when the line is not a compact JSON object line."""
    if not line.endswith("}"):
        return None
    out, keys, st, i, n, a = [], [], [], 0, len(line), 0
    expect = False  # at a key slot
    while i < n:
        c = line[i]
        if expect:
            expect = False
            if c == "}":
                continue
            if c != '"':
                return None
            j = i + 1
            while True:
                k = line.find('"', j)
                if k < 0:
                    return None
                b = k - 1
                while line[b] == "\\":
                    b -= 1
                if (k - 1 - b) % 2 == 0:
                    break
                j = k + 1
            if k + 1 >= n or line[k + 1] != ":":
                return None
            keys.append(line[i + 1:k]); out.append(line[a:i]); i = a = k + 2
            continue
        if c == '"':
            j = i + 1
            while True:
                k = line.find('"', j)
                if k < 0:
                    return None
                b = k - 1
                while line[b] == "\\":
                    b -= 1
                if (k - 1 - b) % 2 == 0:
                    break
                j = k + 1
            i = k + 1; continue
        if c == "{":
            st.append(1); expect = True
        elif c == "[":
            st.append(0)
        elif c in "}]":
            if not st or st.pop() != (c == "}"):
                return None
        elif c == "," and st and st[-1] == 1:
            expect = True
        i += 1
        if not st and i < n:
            return None
    if st or not keys:
        return None
    out.append(line[a:])
    return "".join(out), tuple(keys)


def _jk_join(line, keys):
    out, st, i, n, a, q = [], [], 0, len(line), 0, 0
    while i < n:
        c = line[i]
        if c == '"':
            j = i + 1
            while True:
                k = line.find('"', j)
                b = k - 1
                while line[b] == "\\":
                    b -= 1
                if (k - 1 - b) % 2 == 0:
                    break
                j = k + 1
            i = k + 1; continue
        slot = False
        if c == "{":
            st.append(1); slot = i + 1 < n and line[i + 1] != "}"
        elif c == "[":
            st.append(0)
        elif c in "}]":
            st.pop()
        elif c == "," and st and st[-1] == 1:
            slot = True
        i += 1
        if slot:
            out.append(line[a:i]); out.append('"' + keys[q] + '":'); q += 1; a = i
    out.append(line[a:])
    if q != len(keys):
        raise ValueError("jkeys: key count mismatch")
    return "".join(out)


def _jkeys_extract(texts):
    mtf, ctl, tpl, out, hits = [], bytearray(), bytearray(), [], 0
    for t in texts:
        lines = t.split("\n")
        for q, ln in enumerate(lines):
            if not ln.startswith("{"):
                continue
            r = _jk_split(ln)
            if r is None or _jk_join(r[0], r[1]) != ln:
                _uv(0, ctl); continue
            s2, keys = r
            if keys in mtf:
                k = mtf.index(keys); mtf.pop(k); _uv(k + 2, ctl)
            else:
                _uv(1, ctl)
                _uv(len(keys), tpl)
                for x in keys:
                    e = x.encode("utf-8", "surrogatepass"); _uv(len(e), tpl); tpl += e
            mtf.insert(0, keys); lines[q] = s2; hits += 1
        out.append("\n".join(lines))
    if not hits:
        return texts, b""
    hb = bytearray(); _uv(len(ctl), hb)
    return out, bytes(hb + ctl + tpl)


def _jkeys_restore(texts, raw):
    L, p = _ruv(raw, 0)
    cp, tp, end = p, p + L, p + L
    mtf, out = [], []
    for t in texts:
        lines = t.split("\n")
        for q, ln in enumerate(lines):
            if not ln.startswith("{"):
                continue
            r, cp = _ruv(raw, cp)
            if r == 0:
                continue
            if r == 1:
                nk, tp = _ruv(raw, tp)
                keys = []
                for _ in range(nk):
                    m, tp = _ruv(raw, tp); keys.append(raw[tp:tp + m].decode("utf-8", "surrogatepass")); tp += m
                keys = tuple(keys)
            else:
                keys = mtf.pop(r - 2)
            mtf.insert(0, keys)
            lines[q] = _jk_join(ln, keys)
        out.append("\n".join(lines))
    return out


WD_DEFAULT = "16,8"  # ILOGS_WDICT="MINLEN,MINCNT" (read at extract time; the decoder does not need them)
WD_DELIM = "\\s\"'`<>()\\[\\]{},;=|\x00-\x1f"
WD_ORD = (32, 12, 4)
WD_PH = ("\x1a", "\x19", "\x18", "\x0e", "\x01", "\x02")


def _wd_re(minlen):
    return re.compile(f"(?<![^{WD_DELIM}])[^{WD_DELIM}]{{{minlen},}}")


class _WdModel:
    def __init__(self):
        self.ctx = [{} for _ in WD_ORD]
        self.mtf = []

    def keys(self, pre):
        return [pre[-o:] if len(pre) >= o else None for o in WD_ORD]

    def update(self, keys, w):
        for q, k in enumerate(keys):
            if k is not None:
                self.ctx[q][k] = w
        self.mtf.insert(0, w)


WL_DEFAULT = "24,4"


def _wdict_extract(texts, line=False):
    import collections
    WD_MINLEN, WD_MINCNT = (int(x) for x in os.environ.get("ILOGS_WLINE" if line else "ILOGS_WDICT", WL_DEFAULT if line else WD_DEFAULT).split(","))
    rx = re.compile(f"(?m)^[^\n]{{{WD_MINLEN},}}$") if line else _wd_re(WD_MINLEN)
    cnt = collections.Counter(w for t in texts for w in rx.findall(t))
    D = {w for w, c in cnt.items() if c >= WD_MINCNT}
    ph = next((c for c in WD_PH if not any(c in t for t in texts)), None)
    if not D or ph is None:
        return texts, b""
    M, codes, dic, seen, out = _WdModel(), bytearray(), [], set(), []
    for t in texts:
        parts, a = [], 0
        for m in rx.finditer(t):
            w = m.group()
            if w not in D:
                continue
            s = m.start(); keys = M.keys(t[max(0, s - WD_ORD[0]):s])
            code = next((q for q, k in enumerate(keys) if k is not None and M.ctx[q].get(k) == w), None)
            if w not in seen:  # the context model only predicts strings seen before
                seen.add(w); dic.append(w); code = 3
            else:
                r = M.mtf.index(w); M.mtf.pop(r)
                if code is None:
                    code = 4 + r
            _uv(code, codes); M.update(keys, w)
            parts.append(t[a:s]); parts.append(ph); a = m.end()
        parts.append(t[a:])
        out.append("".join(parts))
    e = ph.encode(); hb = bytearray([len(e)]) + e; _uv(len(codes), hb)
    return out, bytes(hb + codes) + "\x00".join(dic).encode("utf-8", "surrogatepass")


def _wdict_restore(texts, raw):
    L = raw[0]; ph = raw[1:1 + L].decode(); p = 1 + L
    n, p = _ruv(raw, p)
    cp, end = p, p + n
    dic = raw[end:].decode("utf-8", "surrogatepass").split("\x00")
    M, nd, out = _WdModel(), 0, []
    for t in texts:
        if ph not in t:
            out.append(t); continue
        segs = t.split(ph)
        res, tail = [segs[0]], segs[0][-WD_ORD[0]:]
        for seg in segs[1:]:
            code, cp = _ruv(raw, cp)
            keys = M.keys(tail)
            if code == 3:
                w = dic[nd]; nd += 1
            else:
                w = M.ctx[code][keys[code]] if code < 3 else M.mtf[code - 4]
                M.mtf.remove(w) if code < 3 else M.mtf.pop(code - 4)
            M.update(keys, w)
            res.append(w); res.append(seg)
            tail = (tail + w + seg)[-WD_ORD[0]:]
        out.append("".join(res))
    return out


_X = {"lnum": (_lnum_extract, _lnum_restore), "dline": (_dline_extract, _dline_restore), "lnum2": (_lnum2_extract, _lnum2_restore),
      "jkeys": (_jkeys_extract, _jkeys_restore), "wdict": (_wdict_extract, _wdict_restore),
      "wline": (lambda t: _wdict_extract(t, True), _wdict_restore)}
from ilogs.archive import numcol as gb_numcol  # noqa: E402  [round 4 hook] numeric-column side stream
_X["ncol"] = (gb_numcol.extract, gb_numcol.restore)
from ilogs.archive import wcol as gb_wcol  # noqa: E402  [last round] table integer columns (field options "wcol" / "wcolc", applied by gb_fields.extract)
_X["wcol"] = (gb_wcol.extract, gb_wcol.restore)
from ilogs.archive import b64 as gb_b64  # noqa: E402  [last round] base64 runs to a byte side stream (field option "b64", applied by gb_fields.extract)
_X["b64"] = (gb_b64.extract, gb_b64.restore)


def extract(kind, texts):
    """(texts, LZMA payload or None when the kind found nothing)."""
    out, raw = _X[kind][0](list(texts))
    if out == list(texts):
        return list(texts), None
    return out, lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)


def restore(kind, texts, pay):
    from ilogs.archive.fields import _unxz  # xz (version 2) or b"\x00" + raw (compact archives)
    return _X[kind][1](list(texts), _unxz(pay))


STREAM = {"lnum2": Lnum2Restorer, "ncol": gb_numcol.Restorer, "wcol": gb_wcol.Restorer, "b64": gb_b64.Restorer}  # kinds with a one-text-at-a-time restorer (raw = the LZMA-decoded payload)
