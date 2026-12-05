"""Convert a --save-probs file written before 2026-12-05 (row k = the transformer's distribution FOR token k) to the
convention of cmix --load-transformer-probs and --save-ppmd-probs (row k = the distribution read after byte k, i.e. the
prediction of token k+1). Written to a new file; the old one is left untouched.

  new[k] = old[k+1]                       for k = 0 .. n-2   (transformer rows, shifted by one)
  new[s-1] = ppmd[s-1]                    for every article start s > 0 (the transformer cannot predict an article's
                                          first token; cmix's transformer path passes the ppmd row there)
  new[n-1] = ppmd[n-1]                    (predicts nothing; the ppmd row, as cmix would write it)

Checks printed at the end: mean -ln p(token k+1 | row k) over the first and a middle million rows (should be the
model's loss, ~0.46 at the start of the stream for 6mq4; the misaligned file gave 10.30 in cmix).
usage: python fix_probs_shift.py DATA_DIR OLD.f16 NEW.f16
"""
import os, sys, time
import numpy as np

data, old_path, new_path = sys.argv[1:4]
V = 205
tok = np.memmap(f'{data}/ppmd-bytes.uint8', np.uint8, 'r')
n = len(tok)
assert os.path.getsize(old_path) == n * V * 2, (os.path.getsize(old_path), n * V * 2)
old = np.memmap(old_path, np.float16, 'r', shape=(n, V))
pri = np.memmap(f'{data}/ppmd-probs.float16', np.float16, 'r', shape=(n, V))
new = np.memmap(new_path, np.float16, 'w+', shape=(n, V))

sys.path.insert(0, os.getcwd())  # run from the upstream training dir (pysrc/), like score_model.py
from pysrc.data import CollatedArticlesDataLoader  # noqa: E402
starts = np.asarray(CollatedArticlesDataLoader(
    tokens_filename=f'{data}/ppmd-bytes.uint8', priors_filename=f'{data}/ppmd-probs.float16',
    article_boundaries_filename=f'{data}/article-boundaries.int32', mmap=True, epochs=1, micro_batch_tokens=1 << 17,
    gradient_accumulation_steps=1, max_article_tokens=2**17, max_merge_tokens=None, device='cpu', rank=0,
    world_size=1).article_starts)
assert starts[0] == 0 and starts[-1] == n, (starts[:3], starts[-3:], n)

C, t0 = 1 << 20, time.time()
for c in range(0, n - 1, C):
    e = min(c + C, n - 1)
    new[c:e] = old[c + 1:e + 1]
    if (c // C) % 50 == 0:
        print(f'{e / n:.1%} {time.time() - t0:.0f}s', flush=True)
b = starts[1:-1] - 1
new[b] = pri[b]
new[n - 1] = pri[n - 1]
new.flush()


def loss(a, m=1_000_000):
    p = np.maximum(np.asarray(new[a:a + m]).astype(np.float64), 1e-6)
    p /= p.sum(1, keepdims=True)
    t = np.asarray(tok[a + 1:a + m + 1]).astype(np.int64)
    return float(-np.log(p[np.arange(m), t]).mean())


print(f'done in {time.time() - t0:.0f}s; boundary rows {len(b)}; '
      f'cmix-convention loss first 1M rows {loss(0):.4f}, middle 1M rows {loss(n // 2):.4f}', flush=True)
