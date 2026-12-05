"""Export a cpp_infer test set (format of cpp_infer/src/testdata.h, as upstream pysrc/export_testdata.py writes it) for
K random articles of a data dir (e.g. data-5), with GPU reference probabilities from the shipped model.

The C++ test (cpp_infer bin/test_e2e_opt, the optimized inference cmix links) then streams each article token by token
and compares its loss and its next-token distributions with these GPU numbers, which come from one parallel forward
per packed micro batch. Agreement shows the GPU parallel scoring used for data-5 experiments measures what the
compressor's sequential CPU transformer computes.

Model: models/6m-q4-fp32.tch built by training_recipes.cooldown's own config (fxmodel.load_recipe_model; upstream's
export_weights.load_reference_model has a stale config). Packing: micro batches of 2^17 positions, the selected articles in the selected
order (pysrc.save_outputs._iter_micro_batch_probabilities); an article's rope offset is its start in its micro batch.
weights.bin is the 2,930,652-byte FX2TFWC2 file the compressor embeds (models/6m-q4-fp32.tfwc2), as a copy.
Run from the upstream work dir:  python export_cpp_check.py <data dir> <out dir> [K] [seed]
"""
import os, shutil, sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from pysrc.data import CollatedArticlesDataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import load_recipe_model
from pysrc.save_outputs import _iter_micro_batch_probabilities

d, out = sys.argv[1], sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 256
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)
dev = torch.device('cuda')
data = CollatedArticlesDataLoader(
    tokens_filename=f'{d}/ppmd-bytes.uint8', priors_filename=f'{d}/ppmd-probs.float16',
    article_boundaries_filename=f'{d}/article-boundaries.int32', mmap=True, epochs=1, micro_batch_tokens=2**17,
    gradient_accumulation_steps=1, max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1)
starts = data.article_starts
sel = np.random.default_rng(seed).permutation(data.n_articles)[:K]
sel = np.array([a for a in sel if starts[a + 1] - starts[a] >= 2])
lengths = (starts[sel + 1] - starts[sel]).astype(np.int64)
new_starts = np.concatenate([[0], np.cumsum(lengths)])
n = int(new_starts[-1]); V = data.vocabulary_size
tokens = np.concatenate([data.tokens[starts[a]:starts[a + 1]] for a in sel])
priors = np.concatenate([np.asarray(data.priors[starts[a]:starts[a + 1]]) for a in sel])
ref = priors.copy()  # last row of every article keeps the ppmd prior, as upstream
index = {int(a): i for i, a in enumerate(sel)}
rope = np.zeros(len(sel), dtype=np.int32)
model = load_recipe_model('training_recipes.cooldown', 'models/6m-q4-fp32.tch', dev).eval()
loss_sum, count = 0.0, 0
with torch.inference_mode():
    for arts, probs, ls, c in _iter_micro_batch_probabilities(model, data, sel.tolist(), 'gpu reference'):
        loss_sum += ls; count += c
        pos = 0
        for a in arts:
            i = index[a]; L = int(lengths[i])
            rope[i] = pos
            ref[new_starts[i]:new_starts[i] + L - 1] = probs[pos:pos + L - 1]
            pos += L - 1
tokens.astype(np.uint8).tofile(f'{out}/test_tokens.u8')
new_starts.astype(np.int32).tofile(f'{out}/test_bounds.i32')
rope.tofile(f'{out}/test_rope_offsets.i32')
priors.astype(np.float16).tofile(f'{out}/test_priors.f16')
ref.astype(np.float16).tofile(f'{out}/test_ref_probs.f16')
with open(f'{out}/ref_loss.txt', 'w') as f:
    f.write(f'fp32 {loss_sum:.6f} {count} {loss_sum / count:.10f}\n')
shutil.copy('models/6m-q4-fp32.tfwc2', f'{out}/weights.bin')
print(f'{len(sel)} articles, {n} tokens, {count} predicted, GPU mean loss {loss_sum / count:.10f} nats/token -> {out}')
