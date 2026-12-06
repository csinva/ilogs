"""Build a K-merge BPE version of an fx2-cmix-T training data dir (ppmd-bytes.uint8, ppmd-probs.float16, article-boundaries.int32).
Merges never cross an article boundary and never include an article's first symbol, so both arms predict the same symbols.
Token ids: 0..204 = symbols, 205.. = merges (K <= 51 keeps uint8). Priors row j (distribution of token j+1) = PPMd row of
the first symbol of token j+1, zero in the K merge columns. Writes meta.json (n_symbols, n_tokens, merges).
usage: python make_tok_data.py --data /data20/chandan.singh/hutter/data-5 --out <dir> [--k 48] [--learn 30000000] [--limit N]"""
import argparse, json, os, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--out', required=True)
p.add_argument('--k', type=int, default=48); p.add_argument('--learn', type=int, default=30_000_000)
p.add_argument('--limit', type=int, default=0, help='only the first N symbols (test)')
a = p.parse_args(); V = 205; assert V + a.k <= 256
sym = np.fromfile(f'{a.data}/ppmd-bytes.uint8', dtype=np.uint8); bnd = np.fromfile(f'{a.data}/article-boundaries.int32', dtype=np.int32).astype(np.int64)
if a.limit: sym = sym[:a.limit]; bnd = np.r_[bnd[bnd < a.limit], a.limit]
n = len(sym)


def merge(tok, start, nomerge, A, B, new):
    """nomerge[i]: token i may not be the right element of a merge"""
    idx = np.flatnonzero((tok[:-1] == A) & (tok[1:] == B) & ~nomerge[1:])
    if A == B and len(idx):  # overlapping matches in a run: take every other one, left to right
        brk = np.r_[True, np.diff(idx) != 1]; first = np.flatnonzero(brk); idx = idx[(np.arange(len(idx)) - first[np.cumsum(brk) - 1]) % 2 == 0]
    tok[idx] = new; keep = np.ones(len(tok), bool); keep[idx + 1] = False
    return tok[keep], start[keep], nomerge[keep]


def init(m):
    tok = sym[:m].astype(np.int16); start = np.arange(m, dtype=np.int64); nm = np.zeros(m, bool)
    b = bnd[bnd < m]; nm[b] = True; nm[np.minimum(b + 1, m - 1)] = True  # an article's first symbol is neither left nor right
    return tok, start, nm


tok, start, nm = init(min(a.learn, n)); merges = []
for i in range(a.k):
    key = tok[:-1].astype(np.int64) * 1000 + tok[1:]; key = key[~nm[1:]]
    c = np.bincount(key, minlength=1000 * 1000); A, B = divmod(int(c.argmax()), 1000); merges.append((A, B))
    tok, start, nm = merge(tok, start, nm, A, B, V + i)
if min(a.learn, n) < n:
    tok, start, nm = init(n)
    for i, (A, B) in enumerate(merges): tok, start, nm = merge(tok, start, nm, A, B, V + i)
nt = len(tok); os.makedirs(a.out, exist_ok=True)
tok.astype(np.uint8).tofile(f'{a.out}/ppmd-bytes.uint8')
first = np.zeros(n + 1, bool); first[start] = True; first[n] = True
assert first[bnd].all()
np.r_[np.searchsorted(start, bnd[:-1]), nt].astype(np.int32).tofile(f'{a.out}/article-boundaries.int32')
P = np.memmap(f'{a.data}/ppmd-probs.float16', dtype=np.float16, mode='r').reshape(-1, V)
rows = np.r_[start[1:] - 1, n - 1]  # ppmd row s-1 is the distribution of symbol s
with open(f'{a.out}/ppmd-probs.float16', 'wb') as f:
    for s in range(0, nt, 1_000_000):
        r = rows[s:s + 1_000_000]; blk = np.zeros((len(r), V + a.k), np.float16); blk[:, :V] = P[r]; blk.tofile(f)
json.dump(dict(n_symbols=n, n_tokens=nt, n_articles=len(bnd) - 1, vocabulary_size=V + a.k, merges=merges, tokens_per_symbol=nt / n), open(f'{a.out}/meta.json', 'w'))
print(f'{n} symbols -> {nt} tokens ({nt / n:.4f}), vocab {V + a.k}')
