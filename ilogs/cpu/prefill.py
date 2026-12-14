"""Parallel-forward zip on CPU (ArithmeticCoder(..., parallel_zip=True)): zip scores the input with one forward per context
window; unzip is the ordinary sequential decode (codec.decode_batch with one stream), unchanged.

Lossless because the model is patched by ilogs.cpu.invariant.make_shape_invariant, after which a forward over N inputs gives,
row for row, the bitwise logits of N one-token steps with a KV cache, at any thread count (tests/test_invariant.py).

The zip replays exactly what the decoder's Context does. The decoder feeds [bos, t0, t1, ...] one token at a time and, before
a feed that would find `window` tokens in the cache, rebuilds the cache from the last keep - 1 fed tokens with one prefill
(or, with shift=True, drops the others from the cache and re-positions the kept keys; codec._slide).
So zip runs, per context window, one forward over the rebuilt history plus every token fed until the next rebuild (in
chunks of CHUNK rows to bound memory; the rows do not depend on the chunking either). Each row's probabilities are formed with
the same call as the decoder's (softmax of a [1, vocab] fp32 row) and pass through the match model in the same order.
"""

import torch

from ilogs.cpu._cache import PreallocCache
from ilogs.cpu._range import Encoder

CHUNK = 512


def encode(codec, tokens):
    from ilogs.cpu._batch import MatchModel
    encoder = Encoder()
    fed = [codec.bos] + list(tokens[:-1]) if tokens else []
    matcher = MatchModel() if codec.match else None
    window = codec.window
    history, cache, j = [], None, 0
    while j < len(fed):
        if window is not None and len(history) >= window:
            (history,), cache = codec._slide([history], cache)
        if cache is None:
            cache = PreallocCache()
        n = len(fed) - j if window is None else min(len(fed) - j, window - len(history))
        for s in range(j, j + n, CHUNK):
            e = min(j + n, s + CHUNK)
            with torch.inference_mode():
                out = codec.lm(input_ids=torch.tensor([fed[s:e]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            for r in range(e - s):
                pdf = out.logits[0, r:r + 1].float().softmax(-1).numpy()[0]
                if matcher is not None:
                    matcher.update(fed[s + r])
                    pdf = matcher.adjust(pdf)
                token = tokens[s + r]
                if not 0 <= token < pdf.size:
                    raise ValueError("Token outside model vocabulary")
                encoder.encode_pdf(pdf, token)
        history += fed[j:j + n]
        j += n
    return encoder.finish()
