"""FX2TFWC2 plus two lossless encodings (python side; C++ side: cpp_infer/src/weights_io_compressed.cpp in this dir).

ENC_BF16_DELTA (6): a bf16 tensor coded as deltas of the uint16 bit patterns. d = v[i] - v[i-1] (v[-1] = 0);
    0 <= d < 15 -> 4-bit tree symbol d; otherwise symbol 15 followed by the value through the stock bf16 hi/lo models.
    Meant for row scales of units sorted by scale. The decoded tensor is remembered as the "tie source".
ENC_INT4_TIED (7): a 2-D int4 tensor whose rows are the units of the tie source (the entry written just before it).
    Row i with scale[i] == scale[i-1]: columns are coded as the delta to the row above (0..14, the encoder sorts ties
    lexicographically so it is >= 0) while all earlier columns of the row were equal; the rest of the row is stock int4.
Everything else is byte-for-byte the stock v2 stream."""
import struct, sys
import numpy as np
sys.path.insert(0, '/data20/chandan.singh/hutter/train/fx2-cmix-T')
from pysrc import weights_compress as wc
from pysrc.export_weights import DTYPE_BF16_BITS, DTYPE_FLOAT32, DTYPE_INT8, _DTYPE_TO_NUMPY

ENC_BF16_DELTA, ENC_INT4_TIED = 6, 7
TIE_DEPTHS = 4  # separate tie trees for column 0, 1, 2, >=3


def write(filename, entries, delta_names=(), tied_names=()):
    """entries: [(name, dtype_code, array)]; a tied tensor must directly follow its delta-coded scale tensor"""
    enc = wc.BinEncoder(); m = wc._Models()
    delta_tree = [1024] * 16; tie_trees = [[1024] * 16 for _ in range(TIE_DEPTHS)]
    def put_meta(b):
        enc.encode_tree(m.meta_tree(), 8, b); m.meta_prev = b
    seen = {}; tie_src = None
    for name, code, array in entries:
        assert array.dtype == _DTYPE_TO_NUMPY[code], name
        data = np.ascontiguousarray(array); e = name.encode()
        put_meta(len(e)); c2 = c1 = 0
        for ch in e:
            enc.encode_tree(m.name_tree(c2, c1), 8, ch); c2, c1 = c1, ch
        put_meta(code); put_meta(data.ndim)
        for d in data.shape:
            for k in range(4): put_meta((d >> (8 * k)) & 0xFF)
        if name in delta_names: encoding = ENC_BF16_DELTA
        elif name in tied_names: encoding = ENC_INT4_TIED
        else: encoding = wc._pick_encoding(name, code, data, seen)
        put_meta(encoding)
        new_src = None
        if encoding == ENC_BF16_DELTA:
            assert code == DTYPE_BF16_BITS
            prev = 0
            for v in data.reshape(-1).tolist():
                d = v - prev
                if 0 <= d < 15: enc.encode_tree(delta_tree, 4, d)
                else:
                    enc.encode_tree(delta_tree, 4, 15); hi = v >> 8
                    enc.encode_tree(m.bf16_hi, 8, hi); enc.encode_tree(m.bf16_lo_tree(hi), 8, v & 0xFF)
                prev = v
            new_src = data.reshape(-1).tolist()
        elif encoding == ENC_INT4_TIED:
            assert code == DTYPE_INT8 and data.ndim == 2 and tie_src is not None and len(tie_src) == data.shape[0]
            rows = (data.astype(np.int32) + 7).tolist(); probs = m.int4
            for i, row in enumerate(rows):
                tied = i > 0 and tie_src[i] == tie_src[i - 1]
                for j, v in enumerate(row):
                    if tied:
                        d = v - rows[i - 1][j]; assert 0 <= d <= 14, (name, i, j)
                        enc.encode_tree(tie_trees[min(j, TIE_DEPTHS - 1)], 4, d); tied = d == 0
                    else: enc.encode_tree(probs, 4, v)
        elif encoding == wc.ENC_INT4:
            probs = m.int4
            for v in (data.astype(np.int32).ravel() + 7).tolist(): enc.encode_tree(probs, 4, v)
        elif encoding == wc.ENC_BF16:
            for v in data.reshape(-1).tolist():
                hi = v >> 8; enc.encode_tree(m.bf16_hi, 8, hi); enc.encode_tree(m.bf16_lo_tree(hi), 8, v & 0xFF)
        elif encoding == wc.ENC_PLANE4:
            for i, b in enumerate(data.tobytes()): enc.encode_tree(m.plane[i & 3], 8, b)
        elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS): pass
        else:
            assert encoding == wc.ENC_RAW
            for b in data.tobytes(): enc.encode_tree(m.raw, 8, b)
        tie_src = new_src
        if code == DTYPE_FLOAT32: seen[name] = data
    with open(filename, 'wb') as f:
        f.write(wc.MAGIC_V2); f.write(struct.pack('<I', len(entries))); f.write(enc.finish())


def read(filename):
    """python decoder for both stock v2 and the extended stream -> {name: (dtype_code, array)}"""
    buf = open(filename, 'rb').read(); assert buf[:8] == wc.MAGIC_V2
    (n,) = struct.unpack('<I', buf[8:12]); dec = wc.BinDecoder(buf[12:]); m = wc._Models()
    delta_tree = [1024] * 16; tie_trees = [[1024] * 16 for _ in range(TIE_DEPTHS)]
    def get_meta():
        b = dec.decode_tree(m.meta_tree(), 8); m.meta_prev = b; return b
    out = {}; tie_src = None
    for _ in range(n):
        ln = get_meta(); c2 = c1 = 0; chars = bytearray()
        for _k in range(ln):
            ch = dec.decode_tree(m.name_tree(c2, c1), 8); chars.append(ch); c2, c1 = c1, ch
        name = chars.decode(); code = get_meta(); ndim = get_meta()
        shape = tuple(sum(get_meta() << (8 * k) for k in range(4)) for _d in range(ndim))
        numel = int(np.prod(shape)) if ndim else 1; dtype = np.dtype(_DTYPE_TO_NUMPY[code]); encoding = get_meta()
        new_src = None
        if encoding == ENC_BF16_DELTA:
            vals = []; prev = 0
            for _k in range(numel):
                d = dec.decode_tree(delta_tree, 4)
                if d < 15: v = prev + d
                else:
                    hi = dec.decode_tree(m.bf16_hi, 8); v = (hi << 8) | dec.decode_tree(m.bf16_lo_tree(hi), 8)
                vals.append(v); prev = v
            arr = np.array(vals, dtype=np.uint16).reshape(shape); new_src = vals
        elif encoding == ENC_INT4_TIED:
            R, C = shape; rows = []
            for i in range(R):
                tied = i > 0 and tie_src[i] == tie_src[i - 1]; row = []
                for j in range(C):
                    if tied:
                        d = dec.decode_tree(tie_trees[min(j, TIE_DEPTHS - 1)], 4); row.append(rows[i - 1][j] + d); tied = d == 0
                    else: row.append(dec.decode_tree(m.int4, 4))
                rows.append(row)
            arr = (np.array(rows, dtype=np.int32) - 7).astype(np.int8).reshape(shape)
        elif encoding == wc.ENC_INT4:
            arr = (np.array([dec.decode_tree(m.int4, 4) for _k in range(numel)], dtype=np.int32) - 7).astype(np.int8).reshape(shape)
        elif encoding == wc.ENC_BF16:
            vals = []
            for _k in range(numel):
                hi = dec.decode_tree(m.bf16_hi, 8); vals.append((hi << 8) | dec.decode_tree(m.bf16_lo_tree(hi), 8))
            arr = np.array(vals, dtype=np.uint16).reshape(shape)
        elif encoding == wc.ENC_PLANE4:
            arr = np.frombuffer(bytes(dec.decode_tree(m.plane[k & 3], 8) for k in range(numel * 4)), dtype=dtype).reshape(shape)
        elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS):
            arr = wc.cuda_rope_table(out['rope.inv_freq'][1], shape[0], cos=encoding == wc.ENC_ROPE_COS)
        else:
            arr = np.frombuffer(bytes(dec.decode_tree(m.raw, 8) for _k in range(numel * dtype.itemsize)), dtype=dtype).reshape(shape)
        tie_src = new_src
        out[name] = (code, arr)
    return out
