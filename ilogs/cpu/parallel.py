"""Fast zip: fixed-shape chunked coding. The encoder needs one model forward per C tokens.

Protocol. Tokens are cut into chunks of C (the last chunk is shorter; both sides know its length from the token count
in the container). For a chunk starting at token s with length L, the model input is [prev] + L-1 further tokens
(prev = token s-1, or BOS), run with the KV cache of every earlier input. Row i gives the pdf of token s+i.

  - Encoder: knows the chunk, so one forward over [prev, t_s, ..., t_{s+L-2}] gives all L pdfs.
  - Decoder: fills the positions it has not decoded yet with guesses (prompt lookup over the decoded text, see
    Drafter), runs the same-shape forward over the same cache prefix, and decodes rows 0, 1, ... while each decoded
    token equals the guess that was fed after it. At the first wrong guess it writes the true token in, re-guesses
    the rest, crops the cache back to the chunk start and runs the chunk again. Each pass decodes at least one token.

Why decoding reproduces the encoder's pdfs. Row i of a causal model depends mathematically only on inputs 0..i. The
format additionally relies on it holding bitwise for a call of fixed shape: with the same input length, cache length
and threads, every kernel picks the same blocking and reduction order, and inputs after i reach row i only through
attention weights that are exactly 0 (masked) and through other rows of matrix products, which never enter row i's
dot products. So the decoder's row i equals the encoder's whenever inputs 0..i agree, whatever the later guesses
were. This is stronger than the premise of induction_lookup.py (identical calls give identical bits), so it is checked
empirically: tests/test_parallel.py randomizes every input after row r and requires rows 0..r to be bitwise equal
(GPT-2 and SmolLM2, sdpa attention, several cache lengths, 0 mismatches). It does not hold for models with
cross-position operations other than causal attention (e.g. MoE token capacity limits, chunked linear-attention
scans whose blocking depends on content), so check a new model with the same test before using it.

Cost. Zip: ceil(N / C) forwards of C tokens. Unzip: one forward of C tokens per wrong guess, so between ceil(N / C)
(every guess right) and N forwards; a C-token forward costs about 1.5x to 3x a one-token step on CPU (weights are
read once either way), so unzip is at worst a few times slower than sequential coding.

Context window: before a chunk would overflow `window` cached inputs, the cache is rebuilt from the last keep-1 inputs
with one prefill, identically on both sides (needs keep - 1 + C <= window).
"""

import copy
import random

import torch

from ilogs.cpu._range import Decoder, Encoder
from ilogs.cpu.induction_lookup import _crop


class Guesser:
    """Prompt lookup: continue the most recent earlier occurrence of the longest matching suffix (order 4 down to
    1) of the decoded tokens; repeat the last token when nothing matches. Used only by the decoder, so it can change
    without changing the format."""

    ORDERS = (4, 3, 2, 1)

    def __init__(self):
        self.tokens = []
        self.tables = {order: {} for order in self.ORDERS}

    def append(self, token):
        tokens = self.tokens
        tokens.append(token)
        n = len(tokens)
        for order in self.ORDERS:
            if n > order:
                self.tables[order][tuple(tokens[n - 1 - order:n - 1])] = n - 1

    def guess(self, length):
        """Up to `length` guesses for the tokens after the decoded ones, extended by chained lookups."""
        out, seq = [], self.tokens
        while len(out) < length:
            hist = seq + out
            start = None
            for order in self.ORDERS:
                if len(hist) >= order:
                    start = self.tables[order].get(tuple(hist[len(hist) - order:]))
                    if start is not None:
                        break
            if start is None:
                out += [hist[-1] if hist else 0] * (length - len(out))
                break
            out += seq[start:start + length - len(out)]
        return out


def _chunks(codec, count):
    """(start, length) of every chunk."""
    return [(s, min(codec.chunk, count - s)) for s in range(0, count, codec.chunk)]


def _forward(codec, inputs, cache):
    with torch.inference_mode():
        out = codec.lm(input_ids=torch.tensor([inputs]), past_key_values=cache, use_cache=True)
    return out.logits[0].float().softmax(-1).numpy(), out.past_key_values


class _Window:
    def __init__(self, codec):
        self.codec, self.fed, self.cache = codec, [], codec._new_cache()

    def before(self, length):
        window, keep = self.codec.window, self.codec.keep
        if window is not None and len(self.fed) + length > window:
            self.fed = self.fed[len(self.fed) - (keep - 1):]
            self.cache = self.codec._prefill([self.fed])


def encode(codec, tokens):
    encoder, w, prev = Encoder(), _Window(codec), codec.bos
    for s, length in _chunks(codec, len(tokens)):
        inputs = [prev] + tokens[s:s + length - 1]
        w.before(length)
        pdfs, w.cache = _forward(codec, inputs, w.cache)
        for row in range(length):
            token = tokens[s + row]
            if not 0 <= token < pdfs.shape[1]:
                raise ValueError("Token outside model vocabulary")
            encoder.encode_pdf(pdfs[row], token)
        w.fed += inputs
        prev = tokens[s + length - 1]
    return encoder.finish()


def decode(codec, data, padding, count, stats=None):
    decoder, w, prev, g = Decoder(data, padding), _Window(codec), codec.bos, Guesser()
    forwards = 0
    for s, length in _chunks(codec, count):
        w.before(length)
        # rollback point for wrong guesses: crop plain key/value caches, copy others (recurrent state cannot be cropped)
        snapshot = None if codec.plain_cache else copy.deepcopy(w.cache)
        done = 0  # tokens of this chunk decoded so far
        while done < length:
            inputs = [prev] + g.tokens[s:] + g.guess(length - 1 - done)
            inputs = inputs[:length]
            pdfs, w.cache = _forward(codec, inputs, w.cache)
            forwards += 1
            while done < length:
                try:
                    token = int(decoder.decode_pdf(pdfs[done]))
                except StopIteration as exc:
                    raise ValueError("Truncated code") from exc
                g.append(token)
                done += 1
                if done < length and inputs[done] != token:
                    break  # rows after this one were fed a wrong guess
            if done < length:
                if codec.plain_cache:
                    _crop(w.cache, length)
                else:
                    w.cache = copy.deepcopy(snapshot)
        w.fed += inputs
        prev = g.tokens[-1]
    if stats is not None:
        stats["forwards"] = forwards
    return g.tokens


def prepare(codec, trials=4, seed=0):
    """Make MoE experts row-invariant, then check the premise on this model through the codec's own calls: with a
    cached random prefix, rows 0..r of a chunk forward must be bitwise equal when inputs after r are randomized."""
    from ilogs.cpu._experts import make_row_invariant
    try:
        make_row_invariant(codec.lm)
    except (AttributeError, ValueError):
        pass  # not a transformers model with an experts interface
    rng = random.Random(seed)
    vocab = getattr(codec.lm.config, "vocab_size", None) or 256
    chunk = codec.chunk
    prefix_len = 37 if codec.window is None else max(0, min(37, codec.window - chunk))
    ids = [rng.randrange(vocab) for _ in range(prefix_len + chunk)]

    def run(inputs):
        w = _Window(codec)
        if prefix_len:
            _, w.cache = _forward(codec, ids[:prefix_len], w.cache)
        return _forward(codec, inputs, w.cache)[0]

    base = ids[prefix_len:]
    ref = run(base)
    for _ in range(trials):
        r = rng.randrange(chunk - 1)
        out = run(base[:r + 1] + [rng.randrange(vocab) for _ in range(chunk - r - 1)])
        if not (out[:r + 1] == ref[:r + 1]).all():
            raise ValueError(
                f"chunk={chunk}: this model's row {r} changes with later inputs, so fast zip would not decode; "
                "use chunk=0 (see ilogs/cpu/parallel.py)")
