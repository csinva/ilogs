"""dedup (ilogs v4, report 01b): remove long repeats from a token stream before the LLM, so zip and unzip code fewer tokens.

The LLM codes a repeat whose source is in its own segment for a few bits, but a repeat whose source is in another
segment costs nearly as much as new text (PairLogsLong at 2,048-token segments: 37% of tokens, 36% of the output). dedup
replaces every repeat of at least m_far tokens (m_near when the source sits in the residual segment the copy would start
in, where the LLM already sees it) by a copy (target i, source j < i, length L) in original token coordinates; the residual
tokens are segmented and coded as before. Design and measurements: report 01b (Fable, round 2).

Only zip parses (ilogs/native/dedup.c, the greedy parse of `dedup_py`); the format stores the copies (gap since the last
copy, distance i - j, length; varints, then raw LZMA2), so unzip decodes the residual segments in one batch as before and
then expands on the CPU in one pass: no new dependency between segments.

    res, copies = dedup(ids, S, m_far, m_near)     # res: int32 residual tokens; copies: int64 [k, 3]
    blob = encode_copies(copies); copies = decode_copies(blob)
    ids == expand(res, copies)
"""
import lzma

import numpy as np

from ilogs import _native

_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def dedup(ids, S, m_far=24, m_near=None, window=0):
    """(residual int32 tokens, copies int64 [k, 3] of (i, j, L)). m_near (default m_far): the minimum length of a copy
    whose source is near (inside the residual segment of S tokens that the copy would start in and, when window > 0,
    within the last `window` residual tokens before it: what a sliding-window model still sees)."""
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    m_near = m_far if m_near is None else m_near
    if not 1 <= m_far <= m_near:
        raise ValueError("dedup needs 1 <= m_far <= m_near")
    keep = np.zeros(len(ids), dtype=np.uint8)
    cp = np.zeros(3 * (len(ids) // m_far + 1), dtype=np.int64)
    k = _native.dedup_parse(ids, int(S), int(m_far), int(m_near), keep, cp, int(window))
    return ids[keep.astype(bool)], cp[:3 * k].reshape(k, 3)


def dedup_py(ids, S, m_far=24, m_near=None, window=0):
    """The same parse in Python (reference for tests; Fable's prototype)."""
    ids = list(map(int, ids)); n, M = len(ids), m_far
    m_near = m_far if m_near is None else m_near
    MASK, B = (1 << 64) - 1, 1000003
    P = [0] * (n + 1)
    for i, x in enumerate(ids):
        P[i + 1] = (P[i] * B + x + 1) & MASK
    BM = pow(B, M, 1 << 64)
    h = lambda i: (P[i + M] - P[i] * BM) & MASK  # noqa: E731
    last, copies, res = {}, [], []
    ridx = [-1] * n
    i = 0
    while i < n:
        took = False
        if i + M <= n:
            k = h(i); j = last.get(k)
            if j is not None and ids[j:j + M] == ids[i:i + M]:
                L = M
                while i + L < n and ids[j + L] == ids[i + L]:
                    L += 1
                seg0 = (len(res) // S) * S
                if window > 0:
                    seg0 = max(seg0, len(res) - window)
                near = all(ridx[q] >= seg0 for q in range(j, j + M))
                if L >= (m_near if near else m_far):
                    copies.append((i, j, L))
                    for p in range(i, min(i + L, n - M + 1)):
                        last[h(p)] = p
                    i += L; took = True
            if not took:
                last[k] = i
        if not took:
            ridx[i] = len(res); res.append(ids[i]); i += 1
    return np.array(res, dtype=np.int32), np.array(copies, dtype=np.int64).reshape(-1, 3)


def check_copies(copies, total):
    """Raise ValueError unless the copies fit an input of total tokens: targets in order and disjoint, 0 <= j < i, and
    i + L <= total."""
    c = np.asarray(copies, dtype=np.int64).reshape(-1, 3)
    if len(c) == 0:
        return
    i, j, L = c[:, 0], c[:, 1], c[:, 2]
    if (j < 0).any() or (j >= i).any() or (L < 1).any() or (i[1:] < i[:-1] + L[:-1]).any() or i[-1] + L[-1] > total:
        raise ValueError("bad dedup copies")


def expand(res, copies, total=None):
    """The original tokens (a list) from the residual tokens and the copies; total: the expected token count (a bound,
    so damaged copies cannot grow the output without limit)."""
    res = list(map(int, res)); out, p = [], 0
    for i, j, L in np.asarray(copies, dtype=np.int64).reshape(-1, 3).tolist():
        need = i - len(out)
        if need < 0 or p + need > len(res) or not 0 <= j < i or (total is not None and i + L > total):
            raise ValueError("bad dedup copy")
        out += res[p:p + need]; p += need
        if j + L <= len(out):
            out += out[j:j + L]
        else:  # the source overlaps the target: token by token
            for q in range(L):
                out.append(out[j + q])
    return out + res[p:]


def _put(v, out):
    while v >= 128:
        out.append((v & 127) | 128); v >>= 7
    out.append(v)


def encode_copies(copies):
    """Copies as varints (gap since the previous copy's end, distance i - j, length), compressed with raw LZMA2."""
    out, prev = bytearray(), 0
    for i, j, L in np.asarray(copies, dtype=np.int64).reshape(-1, 3).tolist():
        _put(i - prev, out); _put(i - j, out); _put(L, out); prev = i + L
    return _lz(out)


def _lz(b):
    """Raw LZMA2 at preset 9e. v17: the dictionary is the smallest power of two >= the input (at least 4 KiB) instead of
    preset 9's 64 MiB: the same bytes (the match finder never looks further back than the input), but no 64 MiB setup per
    call (28 ms; zip of 64 MB of AgentTrove spent 90 of 227 s here). The decoder keeps the 64 MiB setting, which reads both."""
    if not b:
        return b""
    f = dict(_FILTERS[0], dict_size=max(4096, 1 << (len(b) - 1).bit_length()))
    return lzma.compress(bytes(b), format=lzma.FORMAT_RAW, filters=[f])


def _unlz(blob):
    if not blob:
        return b""
    d = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=_FILTERS)
    try:
        data = d.decompress(blob)
    except lzma.LZMAError as e:
        raise ValueError(f"bad dedup copy stream: {e}") from None
    if not d.eof or d.unused_data:
        raise ValueError("bad dedup copy stream (truncated or trailing bytes)")
    return data


def _varints(data):
    vals, v, sh = [], 0, 0
    for b in data:
        v |= (b & 127) << sh
        if b < 128:
            vals.append(v); v, sh = 0, 0
        else:
            sh += 7
    if v or sh:
        raise ValueError("bad dedup copy stream")
    return vals


def encode_copies_cols(copies):
    """v5 (dedup_cols): the gaps, distances and lengths as three varint streams, each compressed with raw LZMA2 and
    prefixed by its byte length (about 8% smaller than encode_copies on PairLogsLong, report 01b)."""
    c = np.asarray(copies, dtype=np.int64).reshape(-1, 3)
    if not len(c):
        return b""
    i, j, L = c[:, 0], c[:, 1], c[:, 2]
    gap = i - np.concatenate([[0], i[:-1] + L[:-1]])
    out = bytearray()
    for col in (gap, i - j, L):
        b = bytearray()
        for v in col.tolist():
            _put(v, b)
        z = _lz(b)
        _put(len(z), out)
        out += z
    return bytes(out)


def decode_copies_cols(blob):
    if not blob:
        return np.zeros((0, 3), dtype=np.int64)
    cols, pos = [], 0
    for _ in range(3):
        n, sh = 0, 0
        while True:
            if pos >= len(blob):
                raise ValueError("bad dedup copy stream")
            b = blob[pos]; pos += 1; n |= (b & 127) << sh; sh += 7
            if b < 128:
                break
        if pos + n > len(blob):
            raise ValueError("bad dedup copy stream")
        cols.append(_varints(_unlz(blob[pos:pos + n]))); pos += n
    if pos != len(blob) or not len(cols[0]) == len(cols[1]) == len(cols[2]):
        raise ValueError("bad dedup copy stream")
    out, prev = [], 0
    for g, d, L in zip(*cols):
        i = prev + g; out.append((i, i - d, L)); prev = i + L
    return np.array(out, dtype=np.int64).reshape(-1, 3)


def decode_copies(blob):
    if not blob:
        return np.zeros((0, 3), dtype=np.int64)
    d = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=_FILTERS)
    try:
        data = d.decompress(blob)
    except lzma.LZMAError as e:
        raise ValueError(f"bad dedup copy stream: {e}") from None
    if not d.eof or d.unused_data:
        raise ValueError("bad dedup copy stream (truncated or trailing bytes)")
    vals, v, sh = [], 0, 0
    for b in data:
        v |= (b & 127) << sh
        if b < 128:
            vals.append(v); v, sh = 0, 0
        else:
            sh += 7
    if v or sh or len(vals) % 3:
        raise ValueError("bad dedup copy stream")
    out, prev = [], 0
    for g, d, L in zip(vals[0::3], vals[1::3], vals[2::3]):
        i = prev + g; out.append((i, i - d, L)); prev = i + L
    return np.array(out, dtype=np.int64)
