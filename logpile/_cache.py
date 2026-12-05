"""KV cache that writes into preallocated buffers instead of concatenating.

transformers' DynamicLayer runs torch.cat on every forward, copying the
whole cache each time: about 10% of SmolLM2 coding time at a 4000-token
context. This layer grows its buffers by doubling, writes new keys and
values in place, returns views of the filled prefix, and crops by moving a
length counter. Only speed changes. Encoder and decoder both use it, so
their model calls stay identical (the losslessness premise).
"""

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer


class PreallocLayer(DynamicLayer):
    def lazy_initialization(self, key_states, value_states):
        self.device = key_states.device
        self.length = 0
        self.keys = self.values = None
        self._k = self._v = None
        self.is_initialized = True

    def _reserve(self, needed, like_k, like_v):
        capacity = 0 if self._k is None else self._k.shape[-2]
        if needed <= capacity:
            return
        size = max(needed, 2 * capacity, 256)
        shape_k = (*like_k.shape[:-2], size, like_k.shape[-1])
        shape_v = (*like_v.shape[:-2], size, like_v.shape[-1])
        k = torch.empty(shape_k, dtype=like_k.dtype, device=like_k.device)
        v = torch.empty(shape_v, dtype=like_v.dtype, device=like_v.device)
        if self.length:
            k[..., : self.length, :] = self._k[..., : self.length, :]
            v[..., : self.length, :] = self._v[..., : self.length, :]
        self._k, self._v = k, v

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        start, end = self.length, self.length + key_states.shape[-2]
        self._reserve(end, key_states, value_states)
        self._k[..., start:end, :] = key_states
        self._v[..., start:end, :] = value_states
        self.length = end
        self.keys = self._k[..., :end, :]
        self.values = self._v[..., :end, :]
        return self.keys, self.values

    def get_seq_length(self):
        return self.length if self.is_initialized else 0

    def crop(self, tokens_to_remove):
        if tokens_to_remove > 0:
            raise ValueError("crop takes a negative count of tokens to remove")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        self.length = max(0, self.length + tokens_to_remove)
        self.keys = self._k[..., : self.length, :]
        self.values = self._v[..., : self.length, :]

    def shift(self, sink, start, cos, sin):
        """Keep entries [0, sink) and [start, length), the latter moved down to [sink, ...), their keys rotated back by
        start - sink positions: k cos - rotate_half(k) sin with the float64 cos / sin of that angle (RoPE, as HF applies it:
        k cos + rotate_half(k) sin). Separate elementwise ops in float64, cast back, so encoder and decoder get the same bits."""
        if not self.is_initialized or self.length == 0:
            return
        n = self.length - start
        k = self._k[..., start:self.length, :].double()
        half = k.shape[-1] // 2
        rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
        k = (k * cos - rot * sin).to(self._k.dtype)
        v = self._v[..., start:self.length, :].clone()
        self._k[..., sink:sink + n, :] = k
        self._v[..., sink:sink + n, :] = v
        self.length = sink + n
        self.keys = self._k[..., : self.length, :]
        self.values = self._v[..., : self.length, :]

    def batch_select_indices(self, indices):
        if self.get_seq_length() > 0:
            self._k = self._k[indices, ...]
            self._v = self._v[indices, ...]
            self.keys = self._k[..., : self.length, :]
            self.values = self._v[..., : self.length, :]


class PreallocCache(DynamicCache):
    def __init__(self):
        Cache.__init__(self, layer_class_to_replicate=PreallocLayer)

    def shift(self, sink, start, cos, sin):
        """Drop entries [sink, start) of every layer and re-position the rest (PreallocLayer.shift)."""
        for layer in self.layers:
            layer.shift(sink, start, cos, sin)
