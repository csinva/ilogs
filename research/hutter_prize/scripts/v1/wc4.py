"""v1 weight container: the extended FX2TFWC2 stream of ../weight_sym/rewrite/wc3.py (ENC_BF16_DELTA = 6, ENC_INT4_TIED = 7)
with two more changes (C++ side: /data20/chandan.singh/hutter/build/v1/cpp_infer/src/weights_io_compressed.cpp):

1. The int4 code model (the 4-bit tree shared by ENC_INT4 and the untied symbols of ENC_INT4_TIED) uses INT4_PBITS-bit
   probabilities updated with shift INT4_SHIFT (stock: 11 bits, shift 5). bound = (range >> INT4_PBITS) * p.
2. ENC_F32_BF16 (8): a float32 tensor whose values are all bf16-representable (low 16 bits zero) is coded as its upper
   16 bits with a byte-tree pair of its own (hi byte; lo byte contexted on hi), instead of 4 byte planes.
   Mode F32 = 'plane' keeps stock ENC_PLANE4 for them, 'shared' uses the bf16 scale models, 'own' separate models.
Everything else is byte-for-byte the wc3 stream. The magic stays FX2TFWC2 (the decoder is replaced, not extended)."""
import struct, sys
import numpy as np
sys.path.insert(0, '/data20/chandan.singh/hutter/train/fx2-cmix-T')
from pysrc import weights_compress as wc
from pysrc.export_weights import DTYPE_BF16_BITS, DTYPE_FLOAT32, DTYPE_INT8, _DTYPE_TO_NUMPY

ENC_BF16_DELTA, ENC_INT4_TIED, ENC_F32_BF16 = 6, 7, 8
TIE_DEPTHS = 4
INT4_PBITS, INT4_SHIFT, F32 = 16, 9, 'own'
_TOP, _MASK32 = 1 << 24, 0xFFFFFFFF


class Enc(wc.BinEncoder):
    def encode_tree_hp(self, probs, nbits, symbol, pb, sh):
        node = 1; one = 1 << pb
        for k in range(nbits - 1, -1, -1):
            bit = (symbol >> k) & 1
            p = probs[node]; bound = (self.range >> pb) * p
            if bit == 0:
                self.range = bound; probs[node] = p + ((one - p) >> sh)
            else:
                self.low += bound; self.range -= bound; probs[node] = p - (p >> sh)
            while self.range < _TOP:
                self.range <<= 8; self._shift_low()
            node = (node << 1) | bit


class Dec(wc.BinDecoder):
    def decode_tree_hp(self, probs, nbits, pb, sh):
        node = 1; one = 1 << pb
        for _ in range(nbits):
            p = probs[node]; bound = (self.range >> pb) * p
            if self.code < bound:
                self.range = bound; probs[node] = p + ((one - p) >> sh); bit = 0
            else:
                self.code -= bound; self.range -= bound; probs[node] = p - (p >> sh); bit = 1
            while self.range < _TOP:
                self.code = ((self.code << 8) | self._byte()) & _MASK32; self.range <<= 8
            node = (node << 1) | bit
        return node - (1 << nbits)


class _State:
    def __init__(self, pb, sh, f32):
        self.m = wc._Models(); self.pb, self.sh, self.f32 = pb, sh, f32
        self.m.int4 = [1 << (pb - 1)] * 16
        self.delta = [1024] * 16; self.tie = [[1024] * 16 for _ in range(TIE_DEPTHS)]
        self.f_hi = [1024] * 256; self.f_lo = {}

    def f32_trees(self, hi=None):
        if self.f32 == 'shared': return self.m.bf16_hi if hi is None else self.m.bf16_lo_tree(hi)
        if hi is None: return self.f_hi
        return self.f_lo.setdefault(hi, [1024] * 256)


def f32_is_bf16(data):
    return data.size > 0 and not (np.ascontiguousarray(data).view(np.uint32) & 0xFFFF).any()


def write(filename, entries, delta_names=(), tied_names=(), pb=None, sh=None, f32=None):
    """entries: [(name, dtype_code, array)]; a tied tensor must directly follow its delta-coded scale tensor"""
    pb = INT4_PBITS if pb is None else pb; sh = INT4_SHIFT if sh is None else sh; f32 = F32 if f32 is None else f32
    enc = Enc(); S = _State(pb, sh, f32); m = S.m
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
        else:
            encoding = wc._pick_encoding(name, code, data, seen)
            if encoding == wc.ENC_PLANE4 and code == DTYPE_FLOAT32 and f32 != 'plane' and f32_is_bf16(data): encoding = ENC_F32_BF16
        put_meta(encoding)
        new_src = None
        if encoding == ENC_BF16_DELTA:
            assert code == DTYPE_BF16_BITS
            prev = 0
            for v in data.reshape(-1).tolist():
                d = v - prev
                if 0 <= d < 15: enc.encode_tree(S.delta, 4, d)
                else:
                    enc.encode_tree(S.delta, 4, 15); hi = v >> 8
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
                        enc.encode_tree(S.tie[min(j, TIE_DEPTHS - 1)], 4, d); tied = d == 0
                    else: enc.encode_tree_hp(probs, 4, v, pb, sh)
        elif encoding == wc.ENC_INT4:
            probs = m.int4
            for v in (data.astype(np.int32).ravel() + 7).tolist(): enc.encode_tree_hp(probs, 4, v, pb, sh)
        elif encoding == wc.ENC_BF16:
            for v in data.reshape(-1).tolist():
                hi = v >> 8; enc.encode_tree(m.bf16_hi, 8, hi); enc.encode_tree(m.bf16_lo_tree(hi), 8, v & 0xFF)
        elif encoding == ENC_F32_BF16:
            for v in (data.view(np.uint32).reshape(-1) >> 16).tolist():
                hi = v >> 8; enc.encode_tree(S.f32_trees(), 8, hi); enc.encode_tree(S.f32_trees(hi), 8, v & 0xFF)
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


def read(filename, pb=None, sh=None, f32=None):
    """python decoder -> {name: (dtype_code, array)}"""
    pb = INT4_PBITS if pb is None else pb; sh = INT4_SHIFT if sh is None else sh; f32 = F32 if f32 is None else f32
    buf = open(filename, 'rb').read(); assert buf[:8] == wc.MAGIC_V2
    (n,) = struct.unpack('<I', buf[8:12]); dec = Dec(buf[12:]); S = _State(pb, sh, f32); m = S.m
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
                d = dec.decode_tree(S.delta, 4)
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
                        d = dec.decode_tree(S.tie[min(j, TIE_DEPTHS - 1)], 4); row.append(rows[i - 1][j] + d); tied = d == 0
                    else: row.append(dec.decode_tree_hp(m.int4, 4, pb, sh))
                rows.append(row)
            arr = (np.array(rows, dtype=np.int32) - 7).astype(np.int8).reshape(shape)
        elif encoding == wc.ENC_INT4:
            arr = (np.array([dec.decode_tree_hp(m.int4, 4, pb, sh) for _k in range(numel)], dtype=np.int32) - 7).astype(np.int8).reshape(shape)
        elif encoding == wc.ENC_BF16:
            vals = []
            for _k in range(numel):
                hi = dec.decode_tree(m.bf16_hi, 8); vals.append((hi << 8) | dec.decode_tree(m.bf16_lo_tree(hi), 8))
            arr = np.array(vals, dtype=np.uint16).reshape(shape)
        elif encoding == ENC_F32_BF16:
            vals = []
            for _k in range(numel):
                hi = dec.decode_tree(S.f32_trees(), 8); vals.append(((hi << 8) | dec.decode_tree(S.f32_trees(hi), 8)) << 16)
            arr = np.array(vals, dtype=np.uint32).view(np.float32).reshape(shape)
        elif encoding == wc.ENC_PLANE4:
            arr = np.frombuffer(bytes(dec.decode_tree(m.plane[k & 3], 8) for k in range(numel * 4)), dtype=dtype).reshape(shape)
        elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS):
            arr = wc.cuda_rope_table(out['rope.inv_freq'][1], shape[0], cos=encoding == wc.ENC_ROPE_COS)
        else:
            arr = np.frombuffer(bytes(dec.decode_tree(m.raw, 8) for _k in range(numel * dtype.itemsize)), dtype=dtype).reshape(shape)
        tie_src = new_src
        out[name] = (code, arr)
    return out
