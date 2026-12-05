"""fastloader.ProcessLoader must yield exactly the upstream CollatedArticlesDataLoader batches (pack=1), and exactly
fastpath.pack_micro_batches of them (pack=2). Run from the upstream work dir with the prefix data dir as argv[1]."""
import os, sys, torch
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pysrc.data import CollatedArticlesDataLoader
import fastloader, fastpath
d = sys.argv[1]
kw = dict(tokens_filename=f'{d}/ppmd-bytes.uint8', priors_filename=f'{d}/ppmd-probs.float16',
          article_boundaries_filename=f'{d}/article-boundaries.int32', mmap=True, epochs=3, micro_batch_tokens=131072,
          gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None,
          device=torch.device('cuda'), rank=0, world_size=1)
ref = CollatedArticlesDataLoader(**kw)
N = 6
for pack in [1, 2]:
    a = iter(ref); b = iter(fastloader.ProcessLoader(kw, torch.device('cuda'), pack=pack, workers=2, slots=4))
    for i in range(N):
        x, y = next(a), next(b)
        xm = fastpath.pack_micro_batches(x.micro_batches, pack)
        assert (x.epoch, x.fraction_done, x.is_last) == (y.epoch, y.fraction_done, y.is_last), (i, x.epoch, y.epoch)
        assert len(xm) == len(y.micro_batches)
        for u, v in zip(xm, y.micro_batches):
            for f in ['input_tokens', 'output_tokens', 'loss_mask', 'priors', 'cumulative_sequence_lengths']:
                p, q = getattr(u, f), getattr(v, f)
                assert p.dtype == q.dtype and p.shape == q.shape and torch.equal(p, q), (pack, i, f, p.dtype, q.dtype, p.shape, q.shape)
    print(f'pack={pack}: first {N} batches identical')
