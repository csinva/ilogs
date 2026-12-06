"""Report 02 step 1: re-encode the whole cleaned text (.ready4cmix, main body + header and interlanguage tails) with the
exact WRT port (make_lbpe_data.Codec 'wrt'), check that it equals the training stream (train_data/ppmd-bytes.uint8, after
cmix's rank map of the bytes present), and save the raw stream bytes + the rank map, so every symbol of the whole stream
(and the shipped model's per-symbol nats) can be read as text. Output: /data20/chandan.singh/hutter/fail/wrt_full.bin,
fail/rankmap.json. Run: PY scripts/fail/01_stream.py"""
import json, os, re, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L
O = '/data20/chandan.singh/hutter/fail'


def enc(a):
    s, e = a
    with open(L.SRC, 'rb') as f: f.seek(s); t = f.read(e - s)
    return L.Codec(L.english(), 'wrt').encode(t)


if __name__ == '__main__':
    n = os.path.getsize(L.SRC); cuts = [0]
    with open(L.SRC, 'rb') as f:
        while cuts[-1] < L.MAIN:
            p = min(cuts[-1] + (24 << 20), L.MAIN)
            if p < L.MAIN:
                f.seek(p); b = f.read(1 << 20); p += b.index(L.SEP) + len(L.SEP)
            cuts.append(p)
    cuts.append(n)
    with Pool(40) as pool: parts = pool.map(enc, list(zip(cuts, cuts[1:])))
    st = b''.join(parts); open(f'{O}/wrt_full.bin', 'wb').write(st)
    ref = np.fromfile('/data20/chandan.singh/hutter/train_data/ppmd-bytes.uint8', dtype=np.uint8)
    x = np.frombuffer(st, np.uint8); H = len(ref) - len(x)
    print('text bytes', n, 'stream', len(x), 'ref', len(ref), 'header', H)
    vals = np.unique(x); pair = np.unique(x.astype(np.int32) * 256 + ref[H:])
    ok = len(pair) == len(vals) and (np.diff(pair & 255) > 0).all()
    rm = {int(p >> 8): int(p & 255) for p in pair}
    print('monotone map ok', ok, 'distinct', len(vals))
    json.dump(dict(header=int(H), byte_to_index=rm), open(f'{O}/rankmap.json', 'w'))
