"""Space-stuffed version of an fx2-cmix-T training data dir (proxy; PPMd priors are reused, not recomputed).
A word start = capitalisation flag (0x40 / 0x07), else first byte of a dictionary code, else first letter of a spelled-out word.
Rule (invertible): let G = glue symbols (after them a word usually follows directly, chosen by majority on the data).
  word start after "x, space" with x not in G and x not a space -> the space is dropped (implied);
  word start directly after x with x not in G and x not a space  -> a NOSPACE symbol (id 205) is inserted;
  everything else is unchanged.  Decoder: before a word start whose previous symbol is not in G, not a space and not NOSPACE, insert a space.
Prior row for token j+1 = PPMd row of that token's own position in the old stream (for NOSPACE: the row of the word start), 0 in column 205.
usage: python make_spacestuff_data.py --data /data20/chandan.singh/hutter/data-5 --lex <dir with lex.u8 from annotate> --out <dir> [--limit N] [--stats-only]
Train with: train_scratch.py --data <dir> --set vocabulary_size=206 ; compare eval nats / original symbols (meta.json n_symbols)."""
import argparse, json, os, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--lex', required=True); p.add_argument('--out', default='')
p.add_argument('--limit', type=int, default=0); p.add_argument('--stats-only', action='store_true'); a = p.parse_args(); V = 205
sym = np.fromfile(f'{a.data}/ppmd-bytes.uint8', dtype=np.uint8); bnd = np.fromfile(f'{a.data}/article-boundaries.int32', dtype=np.int32).astype(np.int64)
if a.limit: sym = sym[:a.limit]; bnd = np.r_[bnd[bnd < a.limit], a.limit]
n = len(sym); lex = np.r_[np.full(6, 20, np.uint8), np.fromfile(f'{a.lex}/lex.u8', dtype=np.uint8, count=n - 6)]  # 6 stream-header symbols
flag = (lex == 6) | (lex == 7); first = (lex == 0) | (lex == 1) | (lex == 3) | (lex == 13)
start = flag | (first & ~np.r_[False, flag[:-1]])
isart = np.zeros(n, bool); isart[bnd[:-1]] = True; isart[np.minimum(bnd[:-1] + 1, n - 1)] = True  # never touch an article's first two symbols
start &= ~isart
SP = int(np.bincount(sym[lex == 16]).argmax()); idx = np.flatnonzero(start); idx = idx[idx >= 2]
p1 = sym[idx - 1]; p2 = sym[idx - 2]; sp = (p1 == SP) & ~isart[idx - 1]
n_sp = np.bincount(p2[sp], minlength=V); n_no = np.bincount(p1[~sp], minlength=V)
G = n_no >= n_sp; G[SP] = True  # glue set; a space before the space also blocks the rule
drop = idx[sp & ~G[p2]] - 1; ins = idx[~sp & ~G[p1] & (p1 != SP)]
print(f'symbols {n}, word starts {len(idx)}, spaces dropped {len(drop)}, NOSPACE inserted {len(ins)}, '
      f'new length {n - len(drop) + len(ins)} ({100 * (len(ins) - len(drop)) / n:+.2f}%), glue symbols {int(G.sum())}')
if a.stats_only or not a.out: raise SystemExit
keep = np.ones(n, bool); keep[drop] = False
cnt = keep.astype(np.int64); cnt[ins] += 1; newpos = np.cumsum(cnt) - 1  # new index of old symbol i (if kept)
m = int(cnt.sum()); out = np.empty(m, np.uint8); out[newpos[keep]] = sym[keep]; out[newpos[ins] - 1] = V
rowsrc = np.empty(m, np.int64); rowsrc[newpos[keep]] = np.flatnonzero(keep); rowsrc[newpos[ins] - 1] = ins  # old position whose incoming prior row is used
os.makedirs(a.out, exist_ok=True); out.tofile(f'{a.out}/ppmd-bytes.uint8')
nb = np.r_[newpos[bnd[:-1]], m].astype(np.int32); nb.tofile(f'{a.out}/article-boundaries.int32')
P = np.memmap(f'{a.data}/ppmd-probs.float16', dtype=np.float16, mode='r').reshape(-1, V)
Q = np.memmap(f'{a.out}/ppmd-probs.float16', dtype=np.float16, mode='w+', shape=(m, V + 1))
CH = 1_000_000
for s in range(0, m - 1, CH):
    e = min(s + CH, m - 1); src = np.maximum(rowsrc[s + 1:e + 1] - 1, 0)  # row j = distribution of token j+1 = old row (oldpos(token j+1) - 1)
    Q[s:e, :V] = P[src]; Q[s:e, V] = 0
Q.flush()
json.dump(dict(n_symbols=int(n), n_tokens=m, dropped=int(len(drop)), inserted=int(len(ins)), glue=[int(x) for x in np.flatnonzero(G)]), open(f'{a.out}/meta.json', 'w'))
# invertibility check: implied spaces recovered from the new stream alone (given which tokens are word starts, which the decoder knows)
isst = np.zeros(m, bool); isst[newpos[idx]] = True
prev = np.r_[V + 1, out[:-1]].astype(np.int64); Gx = np.r_[G, True, True]; imp = isst & ~Gx[prev]
assert imp.sum() == len(drop), (imp.sum(), len(drop)); print('inverse check ok: implied spaces', int(imp.sum()))
