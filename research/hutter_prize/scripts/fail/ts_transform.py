"""Report 02: exact lossless recoding of the timestamps of "modern" revisions (revision id >= R0) in the header block.

Text layout (.ready4cmix, the cleaned text before the WRT dictionary; see 01_stream.py and upstream
src/readalike_prepr/phda9_preprocess.h encode_txt_wit):
  line 0 (21 chars + \\n): tail size, body, "<header bytes>\\n<interlanguage bytes>\\n", header block, interlanguage
  block, .intro, .coda.  tail size = len of the two size lines + header + interlanguage blocks.
Header block = one record per page, in the reordered article order:
  >PAGE_ID_DELTA / [restrictions>...] / revision> / id>REV / timestamp>YYd:s / contributor> / ... / /contributor>
  with YY = year - 2001 (2 digits), d = (month - 1) * 31 + day - 1, s = second of the day.

Which timestamps move (the rule, used by forward and inverse alike):
  a record is MOVED iff REV >= R0 (17,000,000; ids below 16,193,329 were reassigned in page id order at the 2005
  migration and carry old, unordered times) and its timestamp line is canonical: it matches timestamp>\\d\\d\\d+:\\d+,
  is a real calendar date with s < 86400, and printing the parsed value gives back the same bytes.
  A record with REV >= R0 whose line is not canonical keeps its line (none in enwik9). Inversions in time order need no
  escape: the residual is signed.
Edited header block (--mode):
  del    the timestamp line of a moved record is deleted (the intended format). The inverse inserts a line after id>REV
         when REV >= R0 and the next line is not a timestamp line.
  const  the line is replaced by the fixed line timestamp>0155:56591 (a legacy time, so never a canonical modern value
         in enwik9; if a moved record's true time printed to that line the forward pass asserts). Only for measuring
         with frozen weights, which have never seen a record without a timestamp line.
Side column (bytes stored raw next to the cmix output, never seen by cmix or the transformer):
  moved records sorted by (REV, record index); T = seconds since 2001-01-01. T[0] and T[n-1] are coded as 32 raw bits.
  The rest are coded by binary subdivision (stack of (lo, hi), mid = (lo + hi) >> 1, right half pushed first):
  pred = T[lo] + (T[hi] - T[lo]) * (REV[mid] - REV[lo]) // (REV[hi] - REV[lo])   (floor; pred = T[lo] if REVs are equal)
  r = T[mid] - pred, context w = min(bit_length(T[hi] - T[lo]), 24), or 25 if T[hi] < T[lo].
  r is binarised as: e = bit_length(|r|) in unary (contexts w, i), sign (context min(e, 15)), the two mantissa bits under the top
  bit (contexts e, bits so far), remaining mantissa bits at p = 1/2. Bits go through a 32-bit binary arithmetic
  coder (lpaq1 style, 12-bit probabilities); every context is a 16-bit probability with a hit count, updated by
  p += (target - p) * 2 / (2 n + 3) with n capped at 255 (integers, truncating division). No tables, no floats.

Run:  PY scripts/fail/ts_transform.py test                 round trip of the whole text for both modes, column bytes
      PY scripts/fail/ts_transform.py build --mode M --out DIR   writes DIR/in.bin (WRT stream of the edited text, for
          cmix -n --ppmd-only), DIR/side.bin, DIR/meta.json (tail offsets); --mode none = the unedited control;
          --history N starts the stream at the last article boundary at least N symbols before the tail's article
"""
import argparse, hashlib, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
R0 = 17_000_000
CONST = b'timestamp>0155:56591'
TS = re.compile(rb'timestamp>(\d\d)(\d+):(\d+)')
PID = re.compile(rb'>-?\d+')
MDAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def ydays(y): return 366 if (2001 + y) % 4 == 0 else 365


def ts_to_sec(line):
    """canonical timestamp line -> seconds since 2001-01-01, or None"""
    m = TS.fullmatch(line)
    if not m: return None
    y, d, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    mo, day = d // 31, d % 31
    if mo > 11 or s >= 86400: return None
    if day >= MDAYS[mo] + (1 if mo == 1 and ydays(y) == 366 else 0): return None
    days = sum(ydays(k) for k in range(y)) + sum(MDAYS[:mo]) + (1 if mo > 1 and ydays(y) == 366 else 0) + day
    t = days * 86400 + s
    return t if sec_to_ts(t) == line else None


def sec_to_ts(t):
    days, s = divmod(t, 86400); y = 0
    while days >= ydays(y): days -= ydays(y); y += 1
    mo = 0
    while True:
        n = MDAYS[mo] + (1 if mo == 1 and ydays(y) == 366 else 0)
        if days < n: break
        days -= n; mo += 1
    return b'timestamp>%02d%d:%d' % (y, mo * 31 + days, s)


# ---- binary arithmetic coder (lpaq1 style) with adaptive contexts
class Ctx:
    def __init__(self): self.p = {}; self.n = {}

    def get(self, c): return min(max(self.p.get(c, 32768) >> 4, 1), 4095)

    def upd(self, c, bit):
        p = self.p.get(c, 32768); n = self.n.get(c, 0); d = (65535 if bit else 0) - p
        a = abs(d) * 2 // (2 * n + 3); self.p[c] = p + a if d > 0 else p - a
        if n < 255: self.n[c] = n + 1


class Enc:
    def __init__(self): self.x1 = 0; self.x2 = 0xffffffff; self.out = bytearray(); self.cx = Ctx()

    def bit(self, b, c=None):
        p = 2048 if c is None else self.cx.get(c)
        xm = self.x1 + ((self.x2 - self.x1) >> 12) * p
        if b: self.x2 = xm
        else: self.x1 = xm + 1
        if c is not None: self.cx.upd(c, b)
        while (self.x1 ^ self.x2) & 0xff000000 == 0:
            self.out.append(self.x2 >> 24); self.x1 = (self.x1 << 8) & 0xffffffff; self.x2 = ((self.x2 << 8) & 0xffffffff) | 255

    def done(self):
        # shortest tail that keeps the decoder (which reads zeros past the end) inside [x1, x2]
        if self.x1 == 0: return bytes(self.out)
        for k in (1, 2, 3):
            v = ((self.x1 >> (32 - 8 * k)) + 1) << (32 - 8 * k)
            if v <= self.x2: return bytes(self.out) + (v >> (32 - 8 * k)).to_bytes(k, 'big')
        return bytes(self.out) + self.x1.to_bytes(4, 'big')


class Dec:
    def __init__(self, data):
        self.d = data; self.i = 0; self.x1 = 0; self.x2 = 0xffffffff; self.x = 0; self.cx = Ctx()
        for _ in range(4): self.x = (self.x << 8) | self.byte()

    def byte(self):
        b = self.d[self.i] if self.i < len(self.d) else 0; self.i += 1; return b

    def bit(self, c=None):
        p = 2048 if c is None else self.cx.get(c)
        xm = self.x1 + ((self.x2 - self.x1) >> 12) * p
        b = 1 if self.x <= xm else 0
        if b: self.x2 = xm
        else: self.x1 = xm + 1
        if c is not None: self.cx.upd(c, b)
        while (self.x1 ^ self.x2) & 0xff000000 == 0:
            self.x1 = (self.x1 << 8) & 0xffffffff; self.x2 = ((self.x2 << 8) & 0xffffffff) | 255
            self.x = ((self.x << 8) & 0xffffffff) | self.byte()
        return b


def put_res(E, r, w):
    a = abs(r); e = a.bit_length()
    for i in range(33):
        E.bit(1 if e > i else 0, (0, w, i))
        if e <= i: break
    if e == 0: return
    E.bit(1 if r < 0 else 0, (1, min(e, 15)))
    pre = 1
    for k in range(e - 2, -1, -1):
        b = (a >> k) & 1
        if e - 2 - k < 2: E.bit(b, (2, e, pre)); pre = pre * 2 + b
        else: E.bit(b)


def get_res(D, w):
    e = 0
    while e < 33 and D.bit((0, w, e)): e += 1
    if e == 0: return 0
    neg = D.bit((1, min(e, 15))); a = 1; pre = 1
    for k in range(e - 2, -1, -1):
        if e - 2 - k < 2: b = D.bit((2, e, pre)); pre = pre * 2 + b
        else: b = D.bit()
        a = a * 2 + b
    return -a if neg else a


def order(n):
    st = [(0, n - 1)]
    while st:
        lo, hi = st.pop()
        if hi - lo < 2: continue
        mid = (lo + hi) >> 1; yield lo, mid, hi
        st.append((mid, hi)); st.append((lo, mid))


def predict(rev, T, lo, mid, hi):
    dr = rev[hi] - rev[lo]; dt = T[hi] - T[lo]
    pred = T[lo] + (dt * (rev[mid] - rev[lo]) // dr if dr else 0)
    return pred, (25 if dt < 0 else min(dt.bit_length(), 24))


def column_encode(rev, T):
    """rev, T sorted by (rev, record index)"""
    E = Enc(); n = len(T)
    for i in ([0, n - 1] if n > 1 else [0] if n else []):
        for k in range(31, -1, -1): E.bit((T[i] >> k) & 1)
    for lo, mid, hi in order(n):
        pred, w = predict(rev, T, lo, mid, hi); put_res(E, T[mid] - pred, w)
    return E.done()


def column_decode(rev, data):
    n = len(rev); T = [0] * n; D = Dec(data)
    for i in ([0, n - 1] if n > 1 else [0] if n else []):
        v = 0
        for k in range(32): v = v * 2 + D.bit()
        T[i] = v
    for lo, mid, hi in order(n):
        pred, w = predict(rev, T, lo, mid, hi); T[mid] = pred + get_res(D, w)
    return T


# ---- header block
def forward_header(hdr, mode):
    """-> (edited header block, side column bytes, number of moved records)"""
    lines = hdr.split(b'\n'); assert lines[-1] == b''
    moved = []; st = 0; rev = 0
    for i, l in enumerate(lines):
        if PID.fullmatch(l): st = 1
        elif st == 1 and l.startswith(b'id>'): rev = int(l[3:]); st = 2; assert b'id>%d' % rev == l
        elif st == 2:
            st = 0
            if rev >= R0 and l.startswith(b'timestamp>'):
                t = ts_to_sec(l)
                if t is not None:
                    assert l != CONST and 0 <= t < 2 ** 32
                    moved.append((rev, len(moved), t, i))
    moved.sort()
    side = column_encode([m[0] for m in moved], [m[2] for m in moved])
    drop = {m[3] for m in moved}
    if mode == 'del': out = [l for i, l in enumerate(lines) if i not in drop]
    else: out = [CONST if i in drop else l for i, l in enumerate(lines)]
    return b'\n'.join(out), side, len(moved)


def inverse_header(hdr, side, mode):
    lines = hdr.split(b'\n'); assert lines[-1] == b''
    out = []; slots = []; st = 0; rev = 0
    for l in lines:
        if st == 2:
            st = 0
            if rev >= R0 and (mode == 'del' and not l.startswith(b'timestamp>') or mode == 'const' and l == CONST):
                slots.append((rev, len(slots), len(out))); out.append(None)
                if mode == 'const': continue
        if PID.fullmatch(l): st = 1
        elif st == 1 and l.startswith(b'id>'): rev = int(l[3:]); st = 2
        out.append(l)
    slots.sort()
    T = column_decode([s[0] for s in slots], side)
    for s, t in zip(slots, T): out[s[2]] = sec_to_ts(t)
    return b'\n'.join(out)


# ---- whole text
def split_text(text):
    tsize = int(text[:21]); main = len(text[:text.index(b'<mediawiki', len(text) - 20000)]) - tsize  # tail starts tsize bytes before .intro
    i1 = text.index(b'\n', main) + 1; i2 = text.index(b'\n', i1) + 1; hs = int(text[main:i1]); ls = int(text[i1:i2])
    assert tsize == i2 - main + hs + ls
    return main, i2, hs, ls


def forward(text, mode):
    main, i2, hs, ls = split_text(text)
    hdr, side, n = forward_header(text[i2:i2 + hs], mode)
    sizes = b'%d\n%d\n' % (len(hdr), ls); tsize = len(sizes) + len(hdr) + ls
    return (b'%-21d\n' % tsize)[:22] + text[22:main] + sizes + hdr + text[i2 + hs:], side, n


def inverse(text, side, mode):
    main, i2, hs, ls = split_text(text)
    hdr = inverse_header(text[i2:i2 + hs], side, mode)
    sizes = b'%d\n%d\n' % (len(hdr), ls); tsize = len(sizes) + len(hdr) + ls
    return (b'%-21d\n' % tsize)[:22] + text[22:main] + sizes + hdr + text[i2 + hs:]


if __name__ == '__main__':
    import make_lbpe_data as L
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['test', 'build'])
    p.add_argument('--mode', default='del', choices=['del', 'const', 'none']); p.add_argument('--out', default='')
    p.add_argument('--history', type=int, default=0, help='build: keep only about this many symbols of body before the tail (cheap PPMd run)')
    a = p.parse_args()
    text = open(L.SRC, 'rb').read(); assert text[21:22] == b'\n'
    if a.cmd == 'test':
        print('text bytes', len(text), 'md5', hashlib.md5(text).hexdigest())
        for mode in ('del', 'const'):
            new, side, n = forward(text, mode); back = inverse(new, side, mode)
            print(f'mode {mode}: moved {n} timestamps, text {len(text)} -> {len(new)} bytes, side column {len(side)} bytes '
                  f'({len(side) * 8 / n:.3f} bits each), round trip byte-identical: {back == text}, md5 {hashlib.md5(back).hexdigest()}')
            assert back == text
    else:
        os.makedirs(a.out, exist_ok=True)
        new, side, n = (text, b'', 0) if a.mode == 'none' else forward(text, a.mode)
        main = split_text(new)[0]; assert main == L.MAIN and new[22:main] == text[22:main]
        C = L.Codec(L.english(), 'wrt')
        old_stream = open('/data20/chandan.singh/hutter/fail/wrt_full.bin', 'rb').read()
        c1 = text.index(L.SEP, 22) + len(L.SEP)  # the first article boundary: the encoding can be cut there
        e_old1 = C.encode(text[:c1]); e_oldtail = C.encode(text[main:])
        assert old_stream.startswith(e_old1) and old_stream.endswith(e_oldtail)
        e_new1 = C.encode(new[:c1]); e_newtail = C.encode(new[main:])
        assert C.decode(e_newtail) == new[main:] and C.decode(e_new1) == new[:c1]
        stream = e_new1 + old_stream[len(e_old1):len(old_stream) - len(e_oldtail)] + e_newtail
        if a.mode == 'none': assert stream == old_stream
        # the last "article" of cmix's boundaries: from the last page separator of the body to the end of the
        # interlanguage block; .intro + .coda follow (they hold one more separator)
        cl = new.rindex(L.SEP, 0, main) + len(L.SEP); cuts = [cl] + [m.end() for m in re.finditer(re.escape(L.SEP), new[main:])]
        cuts = [cl] + [main + c for c in cuts[1:]] + [len(new)]; pieces = [len(C.encode(new[s:e])) for s, e in zip(cuts, cuts[1:])]
        assert stream.endswith(C.encode(new[cl:])) and sum(pieces) == len(C.encode(new[cl:]))
        art = len(stream) - sum(pieces); tail0 = len(stream) - len(e_newtail); cut = 0
        if a.history:  # start the PPMd run at an article boundary of the body; every byte value must still occur (same symbol indices)
            import numpy as np
            b = np.fromfile('/data20/chandan.singh/hutter/train_data/article-boundaries.int32', dtype=np.int32).astype(np.int64)[1:] - 6
            cut = int(b[b <= art - a.history].max()); assert set(stream[cut:]) == set(stream)
            stream = stream[cut:]
        open(f'{a.out}/in.bin', 'wb').write(stream); open(f'{a.out}/side.bin', 'wb').write(side)
        meta = dict(mode=a.mode, moved=n, side_bytes=len(side), text_bytes=len(new), stream_symbols=len(stream),
                    tail_start_symbol=tail0 - cut, tail_symbols=len(e_newtail),
                    art_start_symbol=art - cut, piece_symbols=pieces, history_cut=cut,
                    first_piece_changed=e_new1 != e_old1, stream_md5=hashlib.md5(stream).hexdigest())
        json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1); print(json.dumps(meta))
