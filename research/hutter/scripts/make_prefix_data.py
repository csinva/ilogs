"""Cut a benchmark prefix of the fx2-cmix-T training data at an article boundary: first <= N tokens of ppmd-bytes,
the matching ppmd-probs rows (205 fp16 per token) and the article boundaries up to the cut (ending at the cut)."""
import numpy as np, os, sys
src, dst, n_max = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
tok = np.fromfile(f'{src}/ppmd-bytes.uint8', dtype=np.uint8)
V = 205
avail = os.path.getsize(f'{src}/ppmd-probs.float16') // (2 * V)
b = np.fromfile(f'{src}/article-boundaries.int32', dtype=np.int32)
cut = int(b[b <= min(n_max, avail)].max())
np.concatenate([b[b < cut], [cut]]).astype(np.int32).tofile(f'{dst}/article-boundaries.int32')
tok[:cut].tofile(f'{dst}/ppmd-bytes.uint8')
with open(f'{src}/ppmd-probs.float16', 'rb') as f, open(f'{dst}/ppmd-probs.float16', 'wb') as g:
    left = cut * V * 2
    while left:
        chunk = f.read(min(left, 1 << 28)); g.write(chunk); left -= len(chunk)
print(f'total tokens {len(tok)}, articles {len(b)-1}, probs rows available {avail}, cut at {cut} tokens '
      f'({(b < cut).sum()} articles)')
