"""Zip framing of the GB-archive coder, free of triton so non-CUDA backends (ilogs/mac/) share it: segment the residual
tokens (copies from dedup, hoist flags, n3 / marker / token-pair cuts), insert markers, get every segment's bounds from the
backend's _zip_bounds and range-code them. Moved unchanged from EngineCoder (ilogs/engine/coder.py), which inherits it, so
CUDA archives are the same bytes."""
import os
import time

import numpy as np

from ilogs.archive import dedup as dedup_mod
from ilogs.engine import vllm_coder as vc
from ilogs.engine.vllm_coder import MAGIC, _varint

ZIP_NP = os.environ.get("ILOGS_ZIP_NP", "1") == "1"  # GB archive zip: residual segments stay numpy arrays (no per-token lists)


class ZipFraming:
    """compress_tokens_many and its marker helpers; the backend provides _zip_bounds, _n3_cuts and _zip_nmix_choice"""

    def compress_tokens_many(self, token_lists):
        heads = [MAGIC + self.fp + _varint(len(t)) for t in token_lists]
        if self.hoist:
            flags = self._hflags or [False] * len(token_lists)
            heads = [h + bytes([int(f)]) for h, f in zip(heads, flags)]
            self._hflags = None
        if self.dedup:
            dd = [dedup_mod.dedup(t, self.segment, self.dedup, self.dedup_near, self.dedup_window) for t in token_lists]
            dd = [(r, c) if len(r) <= (1 - self.dedup_min) * len(t) else (np.asarray(t, dtype=np.int32), c[:0])
                  for (r, c), t in zip(dd, token_lists)]
            blobs = [(dedup_mod.encode_copies_cols if self.dedup_cols else dedup_mod.encode_copies)(c) for _, c in dd]
            heads = [h + _varint(len(b)) + b for h, b in zip(heads, blobs)]
            token_lists = [r.tolist() for r, _ in dd]
        cuts = self._n3_cuts(token_lists) if self.n3 else None
        if self._mk is not None:  # segments hold at most `segment` positions, markers included
            assert not self.n3
            cuts = [self._mk_cuts(len(t), np.asarray(m, dtype=np.int64)) for t, m in zip(token_lists, self._mk)]
        if getattr(self, "_cuts", None) is not None:  # token pairs, seg "tokens" (ilogs/archive/pairs.py): the archive's own event cuts
            cuts = self._cuts
        uniform = self.frame2 and cuts is None
        if self.frame2:
            heads = [h + (_varint(len(t) + 1) if uniform else b"\x00") for h, t in zip(heads, token_lists)]
        segs, owner, segm = [], [], []  # every segment's tokens, in text order; segm: its markers (segment indices)
        self.seg_counts = [0] * len(token_lists)
        for i, tokens in enumerate(token_lists):
            bounds = list(range(0, len(tokens), self.segment)) + [len(tokens)] if cuts is None else cuts[i]
            for a, b in zip(bounds[:-1], bounds[1:]):
                segs.append(tokens[a:b]); owner.append(i); self.seg_counts[i] += 1
                if self._mk is not None:
                    m = np.asarray(self._mk[i], dtype=np.int64)
                    segm.append(m[(m >= a) & (m < b)] - a)
        if getattr(self, "_nmix", None) is not None and getattr(self, "_nmix_probe", False):  # v20.3: mixture chosen per archive
            return self._zip_nmix_choice(heads, segs, segm, owner, uniform)
        t0 = time.time()
        if self._zip_stream:  # ILOGS_ZIP_STREAM: each segment range-coded in a worker thread as soon as its bounds are on the host
            encs = [None] * len(segs)

            def _enc(k, lo, hi):
                enc = vc.Encoder()
                vc._native.encode_bounds(enc._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
                encs[k] = enc.finish()
            self._zip_bounds(segs, sink=_enc) if self._mk is None else self._zip_bounds_mk(segs, segm, sink=_enc)
            self.stats["zip_gpu_s"] = time.time() - t0
            out = [bytearray(h) for h in heads]
            for k, (i, seg) in enumerate(zip(owner, segs)):
                data, padding = encs[k]
                out[i] += (b"" if uniform else _varint(len(seg))) + _varint(8 * len(data) + padding) + data
            self.stats["zip_tail_s"] = time.time() - t0 - self.stats["zip_gpu_s"]
            return [bytes(b) for b in out]
        lohi = self._zip_bounds(segs) if self._mk is None else self._zip_bounds_mk(segs, segm)
        self.stats["zip_gpu_s"] = time.time() - t0
        out = [bytearray(h) for h in heads]
        for k, (i, seg) in enumerate(zip(owner, segs)):
            enc = vc.Encoder()
            lo, hi = lohi[k]
            vc._native.encode_bounds(enc._state, np.ascontiguousarray(lo), np.ascontiguousarray(hi))
            data, padding = enc.finish()
            out[i] += (b"" if uniform else _varint(len(seg))) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    def _mk_cuts(self, n, m):
        """Segment bounds [0, .., n] of an input of n residual tokens with markers before tokens m: each segment holds at
        most `segment` positions (tokens plus markers)."""
        cuts, a = [0], 0
        while a < n:
            b = min(n, a + self.segment)
            while True:
                ex = (b - a) + int(np.count_nonzero((m >= a) & (m < b))) - self.segment
                if ex <= 0:
                    break
                b -= ex
            cuts.append(b); a = b
        return cuts

    def _zip_bounds_mk(self, segs, segm, sink=None):
        """_zip_bounds over the segments with MARKER inserted before tokens segm[k]; the markers' own bounds are dropped.
        sink (ILOGS_ZIP_STREAM): called as sink(k, lo, hi) per segment from a worker thread instead of returning the list."""
        if ZIP_NP and self._zip_up32 and sink is not None:  # int32 segments (the pass uploads int32 under ZIP_UP32)
            seqs = [np.insert(np.asarray(t, dtype=np.int32), m, self.marker) if len(m) else np.asarray(t, dtype=np.int32) for t, m in zip(segs, segm)]
        elif ZIP_NP:  # numpy segments end to end (same tokens, same rows)
            seqs = [np.insert(np.asarray(t, dtype=np.int64), m, self.marker) if len(m) else np.asarray(t, dtype=np.int64) for t, m in zip(segs, segm)]
        else:
            seqs = [np.insert(np.asarray(t, dtype=np.int64), m, self.marker).tolist() if len(m) else t for t, m in zip(segs, segm)]
        if sink is not None:
            mk_ = self.marker

            def _sk(k, lo, hi):
                keep = seqs[k] != mk_
                sink(k, lo[keep], hi[keep])
            return self._zip_bounds(seqs, sink=_sk)
        out = []
        for (lo, hi), q in zip(self._zip_bounds(seqs), seqs):
            keep = np.asarray(q, dtype=np.int64) != self.marker
            out.append((lo[keep], hi[keep]))
        return out
