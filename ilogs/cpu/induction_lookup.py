"""Induction lookup coding: fewer model forwards, provably lossless.

Protocol (identical on both sides). Let `coded` be the tokens coded so far,
`prev` the last of them (BOS at the start), and the KV cache hold every
committed input. Each round:

  1. draft = Drafter.draft(coded): up to K-1 guesses for the next tokens,
     computed only from `coded` and integer statistics of earlier rounds.
  2. One forward over inputs = [prev] + draft with the committed cache. Row i
     gives a pdf; it is the true next-token distribution whenever inputs[1..i]
     were correct guesses.
  3. For i = 0, 1, ...: code token t_i with row i's pdf (the encoder encodes
     the known token, the decoder decodes it). Continue to row i+1 only if
     t_i == draft[i]; otherwise (or after the last row) stop.
  4. Crop the cache back to the inputs that were accepted, update the
     drafter's statistics with the accepted tokens, and repeat.

Why this is lossless (by induction over rounds). Assume both sides start a
round with equal `coded`, equal drafter state, and bitwise-equal caches.
Then they compute the same draft (a function of that shared state), hence
issue the same forward call: same input ids, same shape, same cache. Given
the premise the original gptzip already relies on (a torch call repeated
with identical inputs on the same software and hardware returns identical
bits), row 0's pdf is bitwise equal on both sides, so arithmetic decoding
returns exactly the token the encoder coded. Both sides then make the same
continue/stop decision, because it compares that token with the shared
draft, and by repetition the same holds for every row used. After the round
they crop the same number of cache entries and append the same tokens, so
the invariant holds for the next round. No assumption is needed about
causality, about rows being independent of later (wrong) guesses, or about
results being invariant to batch shape: rows conditioned on a wrong guess
are never used, and even if a kernel's numerics depended on the guesses,
both sides use the very same guesses.

Compression is unchanged in expectation: every used pdf is the model's
conditional distribution given the true prefix (up to float noise of about
1e-5, from computing several positions in one call instead of one).
"""

import torch

from ilogs.cpu._cache import PreallocCache
from ilogs.cpu._range import Decoder, Encoder


class Drafter:
    """Prompt-lookup drafter: continue the most recent earlier occurrence of
    the longest matching suffix (order 4 down to 2) of the coded tokens.

    Drafting costs a larger forward (about 1.5x a single-token step for
    GPT-2 on CPU), so each order drafts only while its first guess is right
    often enough: an integer KT estimate (2 * hits + 1) / (2 * tries + 2)
    must exceed 2/5. A closed gate still drafts on every PROBE-th
    opportunity, so it can reopen when the data changes, and counts are
    halved every DECAY tries so the estimate follows recent data. All state
    is integer and derived from coded tokens, so both sides agree."""

    ORDERS = (4, 3, 2)
    PROBE, DECAY = 8, 64

    def __init__(self, max_draft):
        self.max_draft = max_draft
        self.tokens = []
        self.tables = {order: {} for order in self.ORDERS}
        self.hits = {order: 0 for order in self.ORDERS}
        self.tries = {order: 0 for order in self.ORDERS}
        self.skipped = {order: 0 for order in self.ORDERS}
        self.last_order = None

    def append(self, token):
        tokens = self.tokens
        tokens.append(token)
        n = len(tokens)
        for order in self.ORDERS:
            if n > order:  # key = tokens[n-1-order : n-1], followed by tokens[n-1]
                self.tables[order][tuple(tokens[n - 1 - order:n - 1])] = n - 1

    def draft(self, limit):
        self.last_order = None
        limit = min(limit, self.max_draft)
        if limit < 1:
            return []
        tokens = self.tokens
        for order in self.ORDERS:
            if len(tokens) < order:
                continue
            start = self.tables[order].get(tuple(tokens[len(tokens) - order:]))
            if start is None:
                continue
            hits, tries = self.hits[order], self.tries[order]
            if 5 * (2 * hits + 1) <= 2 * (2 * tries + 2):
                self.skipped[order] += 1
                if not self.PROBE or self.skipped[order] % self.PROBE:
                    return []
            self.last_order = order
            return tokens[start:start + limit]
        return []

    def record(self, first_guess_right):
        order = self.last_order
        if order is None:
            return
        self.tries[order] += 1
        self.hits[order] += int(first_guess_right)
        if self.DECAY and self.tries[order] >= self.DECAY:
            self.tries[order] //= 2
            self.hits[order] //= 2


def _crop(cache, remove):
    if remove <= 0:
        return
    try:
        cache.crop(-remove)  # transformers >= 5: negative = tokens to remove
    except ValueError:
        cache.crop(cache.get_seq_length() - remove)


def run(codec, count, code_symbol):
    """Drive the protocol for `count` tokens. code_symbol(pdf, index) codes
    token number `index` with `pdf` and returns it (encoder or decoder)."""
    drafter = Drafter(codec.induction_lookup - 1)
    window, keep = codec.window, codec.keep
    fed, cache, prev = [], PreallocCache(), codec.bos
    while len(drafter.tokens) < count:
        done = len(drafter.tokens)
        draft = drafter.draft(count - done - 1)
        inputs = [prev] + draft
        if window is not None and len(fed) + len(inputs) > window:
            fed = fed[len(fed) - (keep - 1):]
            cache = codec._prefill([fed])
        with torch.inference_mode():
            out = codec.lm(
                input_ids=torch.tensor([inputs]), past_key_values=cache, use_cache=True
            )
        cache = out.past_key_values
        pdfs = out.logits[0].float().softmax(-1).numpy()
        used = 0
        for row in range(len(inputs)):
            token = code_symbol(pdfs[row], done + row)
            drafter.append(token)
            used = row + 1
            if row == 0:
                drafter.record(bool(draft) and token == draft[0])
            if row >= len(draft) or token != draft[row] or len(drafter.tokens) == count:
                break
        _crop(cache, len(inputs) - used)
        fed += inputs[:used]
        prev = drafter.tokens[-1]
    return drafter.tokens


def encode(codec, tokens):
    encoder = Encoder()

    def code_symbol(pdf, index):
        token = tokens[index]
        if not 0 <= token < pdf.size:
            raise ValueError("Token outside model vocabulary")
        encoder.encode_pdf(pdf, token)
        return token

    run(codec, len(tokens), code_symbol)
    return encoder.finish()


def decode(codec, data, padding, count):
    decoder = Decoder(data, padding)

    def code_symbol(pdf, index):
        try:
            return int(decoder.decode_pdf(pdf))
        except StopIteration as exc:
            raise ValueError("Truncated code") from exc

    return run(codec, count, code_symbol)
