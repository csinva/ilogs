"""Compact GB archive (archive version byte 5; small-archive header work, 2026-12-12): the same content as a version-2 archive
(ilogs/archive/gb.py) with less framing. The coder's range-coded segment bits are not touched, so decoding is unchanged.

Cuts against version 2 (all exact; data/benchmarks/small_hdr_probe.py measures each):
  1. one raw LZMA2 block for every side stream (vocabulary record, pair marker counts, field payloads, the three copy columns,
     per-input counts and per-segment bit lengths) instead of one LZMA stream each (fields: an xz container of ~60 B per kind);
     the encoder tries a few LZMA literal settings (lc/lp/pb travel in the LZMA2 chunk headers) and vocabulary codings
     (bitmap, kept-id gaps, removed-id gaps) and keeps the smallest block;
  2. per segment: no event count when the decoder can derive the cuts (EngineCoder._mk_cuts over the input's event count and
     splice markers, which it knows from the copy list before decoding); no per-input body length;
  3. per input: the coder container's frame byte is implied.
Layout: b"ILGB" | 5 | fingerprint (8) | flags (version 2's bits) | [varint marker] | [pair record head: mode, seg, rule bytes,
  mode 1: sha8 + varint n] | varint m_far | varint m_near | varint n inputs | varint len(block) | block | segment payloads.
block (raw LZMA2) = [varint len + vocabulary record (raw)] [pairs: (mode 2: varint len + pair list) varint len + marker pair
  counts] [fields: varint n kinds, per kind: kind byte, varint len + placeholder, varint len + raw payload] | copy columns
  (3 x varint len + varints) | per input: varint token count, varint event count, [hoist byte], mode byte | then per input in
  order: mode 0: a varint bit length per segment (cuts derived); mode 1: varint len of an explicit version-2 body, stored whole
  in the payloads. Measured (data/benchmarks/small_hdr_table.py): -833 B at 1 MB PairLogs (ratio +1.25%), -452 B enwik8
  (+0.35%), 10 MB +0.36% / +0.11%, 64 MB +0.19% / +0.08%; zip +0.04 s at 1 MB, +0.4-0.6 s at 64 MB (re-coding the side streams).
    blob5 = to_compact(coder, blob2); H = read(coder, blob5) (the parsed header decompress_archive needs)
"""
import lzma

import numpy as np

from ilogs.archive import dedup as dedup_mod

# no torch / triton imports (the Mac decoder imports this module): the coder object read() needs is anything with .fp,
# .segment, .hoist and .frame2 (EngineCoder, or a stub)
MAGIC = b"LPV1"  # vllm_coder.MAGIC: the coder's single-input container
VERSION = 5


def _varint(v):
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _read_varint(data, pos):
    v = shift = 0
    while True:
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << shift; shift += 7
        if not b & 0x80:
            return v, pos


def mk_cuts(n, m, segment):
    """EngineCoder._mk_cuts: segment bounds [0, .., n] of an input of n events with markers before events m; each segment holds
    at most `segment` positions (events plus markers)."""
    cuts, a = [0], 0
    while a < n:
        b = min(n, a + segment)
        while True:
            ex = (b - a) + int(np.count_nonzero((m >= a) & (m < b))) - segment
            if ex <= 0:
                break
            b -= ex
        cuts.append(b); a = b
    return cuts


def _keep_from(copies, total):
    """gb_archive._keep_from"""
    d = np.zeros(total + 1, dtype=np.int64)
    if len(copies):
        np.add.at(d, copies[:, 0], 1); np.add.at(d, copies[:, 0] + copies[:, 2], -1)
    return np.cumsum(d[:-1]) == 0


def _markers(keep, offs):
    """gb_archive.markers"""
    out = []
    for k in range(len(offs) - 1):
        kp = keep[offs[k]:offs[k + 1]]
        if not len(kp):
            out.append(np.zeros(0, dtype=np.int64)); continue
        after = np.zeros(len(kp), dtype=bool); after[1:] = kp[1:] & ~kp[:-1]
        out.append((np.cumsum(kp) - 1)[after].astype(np.int64))
    return out
_DICT_MAX = 1 << 26  # the decoder's LZMA2 dictionary (dedup._FILTERS, preset 9): 64 MiB
PROPS = ((1, 0, 0), (0, 0, 0), (1, 0, 2))  # (lc, lp, pb) tried on the block (LZMA's default 3, 0, 2 never won on the probe sets)
TRY_MAX = 256 << 10  # raw blocks above this size: one try (lc 1, pb 2: best or near-best on every 1-64 MB probe set), the vocabulary
# coding chosen by its own LZ size


def _lzp(b, lc, lp, pb):
    if not b:
        return b""
    f = dict(id=lzma.FILTER_LZMA2, preset=9 | lzma.PRESET_EXTREME, dict_size=min(_DICT_MAX, max(4096, 1 << (len(b) - 1).bit_length())),
             lc=lc, lp=lp, pb=pb)
    return lzma.compress(bytes(b), format=lzma.FORMAT_RAW, filters=[f])


def _vb(b):
    return _varint(len(b)) + bytes(b)


def _rv(b, p):
    L, p = _read_varint(b, p)
    return bytes(b[p:p + L]), p + L


def _vocab_raws(present):
    """{flag bits: raw record} for gb_archive._vocab_enc's codings (before LZ): the bitmap and the shorter id list (kept ids
    when at most half the ids are present, else removed ids)."""
    out = {0: np.packbits(present).tobytes()}
    for rm in ((True,) if 2 * int(present.sum()) > len(present) else (False,)):
        ids = np.nonzero(~present if rm else present)[0]
        gaps = np.diff(np.concatenate([[-1], ids])) - 1
        out[16 | 32 * int(rm)] = b"".join(_varint(int(g)) for g in gaps)
    return out


def vocab_from_raw(raw, fl, V):
    if not fl & 16:
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:V].astype(bool)
    ids, pos, prev = [], 0, -1
    while pos < len(raw):
        g, pos = _read_varint(raw, pos)
        prev += g + 1; ids.append(prev)
    m = np.zeros(V, dtype=bool); m[np.asarray(ids, dtype=np.int64)] = True
    return ~m if fl & 32 else m


def _event_markers(copies, counts, marker, mkp):
    """per input: the splice markers in event coordinates, as decompress_archive derives them (None without a marker)."""
    if marker is None:
        return None
    total = int(sum(counts))
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    mk = _markers(_keep_from(copies, total), offs)
    if mkp is not None:
        from ilogs.archive import pairs as P
        mk = P.unzip_mk(mk, mkp)
    return mk


def _cuts(coder, n, m):
    """the coder's segment bounds for an input of n events with markers m (EngineCoder.compress_tokens_many, no pair token cuts)"""
    if m is not None:
        return mk_cuts(n, np.asarray(m, dtype=np.int64), coder.segment)
    return list(range(0, n, coder.segment)) + [n]


def _parse_v2(blob):
    """version-2 archive (no gains / scales) -> its parts (side streams still LZ-coded as written)."""
    if blob[:4] != b"ILGB" or blob[4] != 2:
        raise ValueError("compact: only version-2 archives (no gains or scales)")
    H = dict(fp=bytes(blob[5:13]), fl=blob[13])
    pos, fl = 14, blob[13]
    if fl & 1:
        H["mblob"], pos = _rv(blob, pos)
    if fl & 2:
        H["marker"], pos = _read_varint(blob, pos)
    if fl & 4:
        raise ValueError("compact: gains")
    if fl & 64:
        H["prec"], pos = _rv(blob, pos)
    if fl & 128:
        H["fside"], pos = _rv(blob, pos)
    H["m_far"], pos = _read_varint(blob, pos)
    H["m_near"], pos = _read_varint(blob, pos)
    n, pos = _read_varint(blob, pos)
    H["cb"], pos = _rv(blob, pos)
    counts, bodies = [], []
    for _ in range(n):
        c, pos = _read_varint(blob, pos)
        b, pos = _rv(blob, pos)
        counts.append(c); bodies.append(b)
    if pos != len(blob):
        raise ValueError("trailing data in GB archive")
    H["counts"], H["bodies"] = counts, bodies
    return H


def _cols_raw(cb):
    """encode_copies_cols blob -> its three raw varint columns"""
    if not cb:
        return [b"", b"", b""]
    out, pos = [], 0
    for _ in range(3):
        z, pos = _rv(cb, pos)
        out.append(dedup_mod._unlz(z))
    return out


def _fields_raw(side):
    """side blob -> [(kind byte, placeholder bytes, raw payload)] (every payload is an xz stream in version 2)"""
    n, p = _read_varint(side, 0)
    out = []
    for _ in range(n):
        kb = side[p]; p += 1
        ph, p = _rv(side, p)
        pay, p = _rv(side, p)
        out.append((kb, ph, unxz(pay)))
    return out


def unxz(pay):
    """a field payload: version 2 writes xz streams (first byte 0xFD); compact archives hand gb_fields b"\\x00" + raw bytes"""
    return bytes(pay[1:]) if pay[:1] == b"\x00" else lzma.decompress(pay)


def to_compact(coder, blob):
    """version-2 archive bytes -> version-5 bytes (same decode). Raises ValueError for archives it does not cover."""
    from ilogs.archive import pairs as P
    H = _parse_v2(blob)
    fl, hoist = H["fl"], bool(coder.hoist)
    head = bytearray()
    blk = bytearray()
    vr = None
    if fl & 1:
        raw = dedup_mod._unlz(H["mblob"])
        if fl & 64:  # the decoder's vocabulary size: P.set_engine's (base ids + the pair dictionary)
            rec = H["prec"]
            n_ = _read_varint(rec, 11)[0] if rec[0] == 1 else _read_varint(rec, 3)[0]
            V = P.BASE + n_
        else:
            V = coder.eng.V
        vr = _vocab_raws(vocab_from_raw(raw, fl, V))
    mkp = None
    if fl & 64:
        rec = H["prec"]
        mode = rec[0]
        q = 3
        if mode == 1:
            head += rec[:3 + 8]; q = 11
            n_, q2 = _read_varint(rec, q); head += rec[q:q2]; q = q2
        elif mode == 2:
            head += rec[:3]
            n_, q = _read_varint(rec, q); head += _varint(n_)
            L, q = _read_varint(rec, q); blk += _vb(dedup_mod._unlz(rec[q:q + L])); q += L
        else:
            raise ValueError("compact: pair mode")
        L, q = _read_varint(rec, q)
        mkr = dedup_mod._unlz(rec[q:q + L]) if L else b""
        q += L
        if q != len(rec):
            raise ValueError("bad pair record")
        blk += _vb(mkr)
        mkp = P._read_varints(mkr) if mkr else np.zeros(0, dtype=np.int64)
    if fl & 128:
        fr = _fields_raw(H["fside"])
        blk += _varint(len(fr))
        for kb, ph, raw in fr:
            blk += bytes([kb]) + _vb(ph) + _vb(raw)
    cols = _cols_raw(H["cb"])
    for c in cols:
        blk += _vb(c)
    copies = dedup_mod.decode_copies_cols(H["cb"]) if H["cb"] else np.zeros((0, 3), dtype=np.int64)
    mk = _event_markers(copies, H["counts"], H.get("marker"), mkp)
    pay, tail = bytearray(), bytearray()  # tail: per-segment bit lengths (all inputs' heads first: the decoder needs every count for the markers)
    for k, (c, b) in enumerate(zip(H["counts"], H["bodies"])):
        blk += _varint(c)
        nev, p = _read_varint(b, 0)
        hb = b[p] if hoist else None
        p += int(hoist)
        segs, ok = [], coder.frame2 and b[p] == 0
        if ok:
            p += 1
            cu = _cuts(coder, nev, mk[k] if mk is not None else None)
            for a_, b_ in zip(cu[:-1], cu[1:]):
                if p >= len(b):
                    ok = False; break
                L, p = _read_varint(b, p)
                bits, p = _read_varint(b, p)
                if L != b_ - a_:
                    ok = False; break
                nb = bits >> 3
                segs.append((bits, b[p:p + nb])); p += nb
            ok = ok and p == len(b)
        blk += _varint(nev) + (bytes([hb]) if hoist else b"")
        if ok:
            blk += b"\x00"
            for bits, d in segs:
                tail += _varint(bits); pay += d
        else:  # explicit: the version-2 body as it is
            blk += b"\x01"; tail += _varint(len(b)); pay += b
    blk += tail
    # vocabulary coding x LZMA settings: the smallest block
    best = None
    if vr and len(blk) > TRY_MAX and len(vr) > 1:
        k = min(vr, key=lambda f: len(_lzp(vr[f], 1, 0, 2)))
        vr = {k: vr[k]}
    for vf, raw in (vr or {None: None}).items():
        full = (_vb(raw) if raw is not None else b"") + bytes(blk)
        for props in (PROPS if len(full) <= TRY_MAX else ((1, 0, 2),)):
            z = _lzp(full, *props)
            if best is None or len(z) < len(best[0]):
                best = (z, vf)
    z, vf = best
    fl2 = (fl & ~48) | vf if fl & 1 else fl
    out = bytearray(blob[:4] + bytes([VERSION]) + H["fp"] + bytes([fl2]))
    if fl & 2:
        out += _varint(H["marker"])
    out += head + _varint(H["m_far"]) + _varint(H["m_near"]) + _varint(len(H["counts"])) + _vb(z) + pay
    return bytes(out)


def read(coder, blob):
    """version-5 archive -> dict(fl, vraw, marker, pr, pseg, prule, mkp, fside, m_far, m_near, counts, copies, bodies): what
    gb_archive.decompress_archive reads from a version-2 header. vraw: the raw vocabulary record (decoded once the pair
    record has set the vocabulary size); fside: a gb_fields side blob whose payloads are b"\\x00" + raw (gb_compact.unxz);
    bodies: the coder's single-input containers (MAGIC + fingerprint + version-2 body)."""
    from ilogs.archive import pairs as P
    if blob[5:13] != coder.fp:
        raise ValueError("not a GB archive of this coder")
    fl, pos = blob[13], 14
    R = dict(fl=fl, marker=None, pr=None, mkp=None, fside=None, vraw=None)
    if fl & 2:
        R["marker"], pos = _read_varint(blob, pos)
    mode = None
    if fl & 64:
        mode, seg, rule = blob[pos], P.SEGS[blob[pos + 1]], P.RULES[blob[pos + 2]]; pos += 3
        R["pseg"], R["prule"] = seg, rule
        if mode == 1:
            sha = bytes(blob[pos:pos + 8]); pos += 8
            n_, pos = _read_varint(blob, pos)
            R["pr"] = P.find_shared(sha, n_)
        elif mode == 2:
            n_, pos = _read_varint(blob, pos)
        else:
            raise ValueError(f"unknown pair dictionary mode {mode}")
    R["m_far"], pos = _read_varint(blob, pos)
    R["m_near"], pos = _read_varint(blob, pos)
    n, pos = _read_varint(blob, pos)
    z, pos = _rv(blob, pos)
    blk = dedup_mod._unlz(z)
    q = 0
    if fl & 1:
        R["vraw"], q = _rv(blk, q)
    if fl & 64:
        if mode == 2:
            pl, q = _rv(blk, q)
            R["pr"] = P._read_varints(pl).reshape(n_, 2).astype(np.int32)
        mkr, q = _rv(blk, q)
        R["mkp"] = P._read_varints(mkr) if mkr else np.zeros(0, dtype=np.int64)
    if fl & 128:
        nk, q = _read_varint(blk, q)
        side = bytearray(_varint(nk))
        for _ in range(nk):
            kb = blk[q]; q += 1
            ph, q = _rv(blk, q)
            raw, q = _rv(blk, q)
            side += bytes([kb]) + _vb(ph) + _vb(b"\x00" + raw)
        R["fside"] = bytes(side)
    cols = []
    for _ in range(3):
        c, q = _rv(blk, q); cols.append(c)
    if cols[0] or cols[1] or cols[2]:
        g, d, L = (np.asarray(dedup_mod._varints(c), dtype=np.int64) for c in cols)
        if not len(g) == len(d) == len(L):
            raise ValueError("bad copy columns")
        i = np.cumsum(g + np.concatenate([[0], L[:-1]]))
        R["copies"] = np.stack([i, i - d, L], axis=1) if len(g) else np.zeros((0, 3), dtype=np.int64)
    else:
        R["copies"] = np.zeros((0, 3), dtype=np.int64)
    counts, heads = [], []
    for _ in range(n):
        c, q = _read_varint(blk, q); counts.append(c)
        nev, q = _read_varint(blk, q)
        hb = None
        if coder.hoist:
            hb = blk[q]; q += 1
        md = blk[q]; q += 1
        heads.append((nev, hb, md))
    mk = _event_markers(R["copies"], counts, R["marker"], R["mkp"])
    bodies, pp = [], pos
    head = MAGIC + coder.fp
    for k, (nev, hb, md) in enumerate(heads):
        if md == 1:
            L, q = _read_varint(blk, q)
            bodies.append(head + bytes(blob[pp:pp + L])); pp += L
            continue
        if md != 0:
            raise ValueError("bad compact body mode")
        cu = _cuts(coder, nev, mk[k] if mk is not None else None)
        b = bytearray(head + _varint(nev) + (bytes([hb]) if hb is not None else b"") + b"\x00")
        for a_, b_ in zip(cu[:-1], cu[1:]):
            bits, q = _read_varint(blk, q)
            nb = bits >> 3
            b += _varint(b_ - a_) + _varint(bits) + blob[pp:pp + nb]; pp += nb
        bodies.append(bytes(b))
    if q != len(blk) or pp != len(blob):
        raise ValueError("bad compact archive (trailing data)")
    R["counts"], R["bodies"] = counts, bodies
    return R
