"""Report 02: tail-only data dir for score_model.py from a cmix --ppmd-only run of a whole stream (ts_transform.py build).
Reads cmix's --save-ppmd-probs rows from stdin (a FIFO), drops the rows before the last "article" (the piece that starts
at the last page separator of the body and holds the header + interlanguage blocks) and writes the rest, so only the
tail's 13 GB of priors are stored. Then writes ppmd-bytes.uint8 and article-boundaries.int32 for that slice.
usage: python ts_tail_data.py true DIR               (control: slice of train_data, full-history priors)
       python ts_tail_data.py probs DIR < fifo      (while cmix runs in DIR)
       python ts_tail_data.py finish DIR            (after cmix has written DIR/ppmd-bytes.uint8)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
V = 205  # reference vocabulary (train_data): 204 byte values of the stream + 1 byte that only its length header has
cmd, D = sys.argv[1], sys.argv[2]
if cmd == 'true':  # the control with the real full-history priors: the same slice of the training data (6 header symbols, same V)
    T = '/data20/chandan.singh/hutter/train_data'; b = 6 + 554867320; os.makedirs(f'{D}/data', exist_ok=True)
    tok = np.fromfile(f'{T}/ppmd-bytes.uint8', dtype=np.uint8); tok[b:].tofile(f'{D}/data/ppmd-bytes.uint8')
    bnd = np.fromfile(f'{T}/article-boundaries.int32', dtype=np.int32).astype(np.int64); assert b in bnd
    (bnd[bnd >= b] - b).astype(np.int32).tofile(f'{D}/data/article-boundaries.int32')
    with open(f'{T}/ppmd-probs.float16', 'rb') as f, open(f'{D}/data/ppmd-probs.float16', 'wb') as o:
        f.seek(b * V * 2)
        while True:
            x = f.read(1 << 26)
            if not x: break
            o.write(x)
    assert os.path.getsize(f'{D}/data/ppmd-probs.float16') == (len(tok) - b) * V * 2
    json.dump(dict(mode='true', data_tokens=int(len(tok) - b)), open(f'{D}/meta.json', 'w')); sys.exit(0)
meta = json.load(open(f'{D}/meta.json'))
REF = {int(k): v for k, v in json.load(open('/data20/chandan.singh/hutter/fail/rankmap.json'))['byte_to_index'].items()}


def index_map(D, wait=False):
    """cmix numbers the byte values present in (its length header + the stream) by rank, so the indices of a run depend
    on the header bytes. Returns (H, V, col): header symbols, vocabulary of this run, and for every reference index
    (train_data, V = 205) the column of this run that holds the same byte value (-1: a byte only in the reference header)."""
    import time
    n = meta['stream_symbols']; f = f'{D}/ppmd-bytes.uint8'; last = -1
    while wait:  # cmix writes the token file before the first row of probabilities
        sz = os.path.getsize(f) if os.path.exists(f) else 0
        if sz > n and sz == last: break
        last = sz; time.sleep(3)
    tok = np.fromfile(f, dtype=np.uint8); Hh = len(tok) - n; assert 0 < Hh < 16, Hh
    st = np.frombuffer(open(f'{D}/in.bin', 'rb').read(), np.uint8)
    pair = np.unique(st.astype(np.int32) * 256 + tok[Hh:]); assert len(pair) == len(np.unique(st)) and (np.diff(pair & 255) > 0).all()
    cur = {int(q >> 8): int(q & 255) for q in pair}; assert set(cur) == set(REF)
    col = np.full(V, -1, np.int64)
    for b, r in REF.items(): col[r] = cur[b]
    return Hh, int(tok.max()) + 1, col, tok


if cmd == 'probs':
    f = sys.stdin.buffer; Hh, Vc, col, _ = index_map(D, wait=True); row = Vc * 2
    skip = (Hh + meta['art_start_symbol']) * row; tot = 0; out = open(f'{D}/data/ppmd-probs.float16', 'wb'); rest = b''
    while True:
        b = f.read(1 << 26)
        if not b: break
        if tot + len(b) > skip:
            x = rest + b[max(0, skip - tot):]; k = len(x) // row * row; rest = x[k:]
            a = np.frombuffer(x[:k], np.float16).reshape(-1, Vc); o = a[:, np.maximum(col, 0)].copy(); o[:, col < 0] = 0; out.write(o.tobytes())
        tot += len(b)
    assert not rest; out.close(); json.dump(dict(total_prob_bytes=tot, H=Hh, V_run=Vc), open(f'{D}/probs_total.json', 'w'))
else:
    pt = json.load(open(f'{D}/probs_total.json')); Hh, Vc, col, tok = index_map(D); n = len(tok); tot = pt['total_prob_bytes']
    assert Hh == pt['H'] and Vc == pt['V_run'] and tot == n * Vc * 2, (n, tot)
    inv = np.full(256, 255, np.uint8); inv[col[col >= 0]] = np.flatnonzero(col >= 0)
    b = Hh + meta['art_start_symbol']; t = inv[tok[b:]]; assert t.max() < V; t.tofile(f'{D}/data/ppmd-bytes.uint8')
    ref = np.fromfile('/data20/chandan.singh/hutter/train_data/ppmd-bytes.uint8', dtype=np.uint8)[6 + 554867320:]
    if meta['mode'] == 'none': assert np.array_equal(t, ref), 'control tokens differ from train_data'
    bnd = np.r_[0, np.cumsum(meta['piece_symbols'])]; assert bnd[-1] == n - b
    bnd.astype(np.int32).tofile(f'{D}/data/article-boundaries.int32')
    assert os.path.getsize(f'{D}/data/ppmd-probs.float16') == (n - b) * V * 2
    P = np.memmap(f'{D}/data/ppmd-probs.float16', dtype=np.float16, mode='r').reshape(n - b, V); nats = 0.0
    for s in range(0, n - b - 1, 2_000_000):  # row i = distribution of symbol i+1
        e = min(s + 2_000_000, n - b - 1); nats += float(-np.log(np.maximum(P[np.arange(s, e), t[s + 1:e + 1]].astype(np.float64), 1e-9)).sum())
    meta.update(data_tokens=int(n - b), ppmd_tail_nats=nats, H=Hh, V_run=Vc); json.dump(meta, open(f'{D}/meta.json', 'w'), indent=1); print(json.dumps(meta))
    os.remove(f'{D}/ppmd-bytes.uint8'); os.remove(f'{D}/out.comp')
