"""Deterministic cache compaction and context windowing for every coding path.

A finished row remains in the model batch for its first EOF-only step. This
makes the batch shapes reproducible when random decoding discovers lengths
that counted encoding subsequently uses. Each surviving row has the same
cache length. The model cache must implement batch_select_indices.

Context window: models have a maximum context (GPT-2: 1024 positions). When
the cache holds `window` tokens, it is rebuilt from the last `keep - 1` fed
tokens with one batched prefill, after which single-token steps resume.
Encoder and decoder issue identical forward calls with identical shapes, so
the rebuilt probabilities match on both sides. Sequences that never fill the
window are coded exactly as before (the format is unchanged for them).
"""

import numpy as np
import torch

from ._cache import PreallocCache


class MatchModel:
    """Token-level match model (as in lpaq/cmix) over the full, unwindowed
    history. If the last ORDER tokens occurred before, it predicts the token
    that followed them and boosts its probability by an adaptive weight
    learned from hit rates per match-length bucket. All state is integer and
    updated identically by encoder and decoder; the only float operation is a
    single float32 addition, so the format stays deterministic."""

    ORDER, BUCKETS, MAX_WEIGHT = 3, 16, 4096.0

    def __init__(self):
        self.history, self.table = [], {}
        self.pointer, self.length = None, 0
        self.hits = [0] * self.BUCKETS
        self.tries = [0] * self.BUCKETS

    def update(self, token):
        h = self.history
        if self.pointer is not None:
            bucket = min(self.length, self.BUCKETS - 1)
            self.tries[bucket] += 1
            if h[self.pointer] == token:
                self.hits[bucket] += 1
                self.pointer += 1
                self.length += 1
            else:
                self.pointer, self.length = None, 0
        h.append(token)
        if len(h) >= self.ORDER:
            key = tuple(h[-self.ORDER:])
            if self.pointer is None and key in self.table:
                self.pointer, self.length = self.table[key], 0
            self.table[key] = len(h)

    def adjust(self, pdf):
        if self.pointer is None or self.pointer >= len(self.history):
            return pdf
        bucket = min(self.length, self.BUCKETS - 1)
        hit, tries = self.hits[bucket], self.tries[bucket]
        # weight = odds of a hit (KT estimate); mass added on top of sum(pdf)~1.
        weight = min((2 * hit + 1) / (2 * (tries - hit) + 1), self.MAX_WEIGHT)
        pdf = pdf.copy()
        pdf[self.history[self.pointer]] += np.float32(weight)
        return pdf


class Context:
    """KV cache plus the fed-token history needed to rebuild it."""

    def __init__(self, codec, rows):
        self.codec = codec
        self.cache = None
        self.history = [[] for _ in range(rows)]
        self.matchers = [MatchModel() for _ in range(rows)] if codec.match else None

    def probs(self, tokens):
        window, keep = self.codec.window, self.codec.keep
        if window is not None and self.history and len(self.history[0]) >= window:
            s = self.codec.sink  # attention sink: the first s fed tokens stay in every rebuilt context
            self.history = [h[:s] + h[len(h) - (keep - 1 - s):] for h in self.history]
            self.cache = self.codec._prefill(self.history)
        if self.cache is None:
            self.cache = PreallocCache()
        pdfs, self.cache = self.codec._probs_batch(tokens, self.cache)
        for h, t in zip(self.history, tokens, strict=True):
            h.append(t)
        if self.matchers is None:
            return pdfs
        out = []
        for matcher, pdf, t in zip(self.matchers, pdfs, tokens, strict=True):
            matcher.update(t)
            out.append(matcher.adjust(pdf))
        return out

    def select(self, keep_rows):
        self.cache.batch_select_indices(torch.tensor(keep_rows))
        self.history = [self.history[row] for row in keep_rows]
        if self.matchers is not None:
            self.matchers = [self.matchers[row] for row in keep_rows]


def steps(codec, previous, finished, limit):
    active = list(range(len(previous)))
    context = Context(codec, len(active))
    for step in range(limit):
        if not active:
            return
        pdfs = context.probs([previous[i] for i in active])
        yield step, active, pdfs
        keep = [row for row, i in enumerate(active) if not finished[i]]
        if len(keep) != len(active):
            if not keep:
                return
            context.select(keep)
            active = [active[row] for row in keep]
