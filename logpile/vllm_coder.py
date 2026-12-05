"""Parallel-forward zip on GPU with vLLM: zip scores each segment in one prefill, unzip is ordinary token-by-token decoding.

Lossless only if prefill and decode give bit-identical logits. vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1)
gives that for Qwen3 (report 01, Sec. 3.2), within one vLLM version, GPU type, model and engine config. So the engine
config is part of the format: `fingerprint()` hashes it into the header and unzip refuses a mismatch.

Format: text -> tokens (the model's tokenizer, no special tokens), cut into independent segments of at most `segment`
tokens. Segment k is coded under the model with prompt [start] + its own earlier tokens, so every segment can be zipped
and unzipped in parallel with the others (one vLLM batch).

  - Zip: one request per segment, prompt [start] + segment, max_tokens=1. A hook on the V2 model runner's
    prompt-logprob step (PromptLogprobsWorker.compute_prompt_logprobs, called every step) takes the hidden states of
    the request's rows, computes their logits with the model's own compute_logits, and arithmetic-codes row p with the
    weights exp(logit - max) for segment token p.
  - Unzip: one request per segment, prompt [start], max_tokens=len(segment), greedy. A V2 custom logits processor
    receives each step's raw logits row, forms the same weights, arithmetic-decodes the token and masks every other
    token to -inf, so greedy sampling emits it and the next step is conditioned on it.

CDF profile ("gpu-int", built on the GPU so only two bounds per token cross to the host): with V the logits width,
c = floor(exp(l - max l) * 2^24) as int64, P = cumsum(c) (integer, so exact in any order), C = P[V-1],
cdf[i + 1] = min(floor(double(P[i]) * B / double(C)), B) + 2 (i + 1), B = 2^30 - 2 V, cdf[0] = 0, cdf[V] = 2^30.
Every step is elementwise IEEE arithmetic or an exact integer sum, so each row's CDF depends only on its logits, not on
the batch shape. Zip passes [0, cdf[t], cdf[t+1], 2^30] to the range coder; unzip finds the symbol on the GPU with the
coder's own float64 scaling (scaled(b) = floor(b / 2^30 * width), range.c) against the decoder's (width, position).
Needs VLLM_ENABLE_V1_MULTIPROCESSING=0 and one GPU, so the engine and worker share this process and its registries.
"""

import collections
import hashlib
import itertools
import os
import struct
import time

import numpy as np
import torch

from ._range import Decoder, Encoder

MAGIC = b"LPV1"
_ZIP = {}       # key -> _ZipStream
_UNZIP = {}     # key -> _UnzipStream
_REQKEY = {}    # runner request id -> zip key
_ROWS = 256     # rows per compute_logits call in the zip hook (bounds GPU memory)
_keys = itertools.count()
PROFILE = os.environ.get("LOGPILE_PROFILE") == "1"  # time the coder's own steps (adds a GPU sync per step)
PROF = collections.defaultdict(float)
DEBUG = os.environ.get("LOGPILE_DEBUG") == "1"  # zip records each token's bounds; unzip reports the first mismatch
_REF = {}  # with DEBUG: segment token tuple -> [(lo, hi)] from zip


def _tick(name=None, t0=None):
    """With LOGPILE_PROFILE=1: sync the GPU, add the time since t0 to PROF[name], return the current time."""
    if not PROFILE:
        return 0.0
    torch.cuda.synchronize()
    t = time.perf_counter()
    if name is not None:
        PROF[name] += t - t0
    return t


TOTAL = 1 << 30


def cdf_rows(logits):
    """[rows, V] logits -> [rows, V + 1] int64 CDF (the gpu-int profile above), on the logits' device."""
    logits = logits.float()
    rows, V = logits.shape
    c = torch.floor(torch.exp(logits - logits.amax(-1, keepdim=True)) * float(1 << 24)).to(torch.int64)
    P = torch.cumsum(c, -1)
    B = TOTAL - 2 * V
    q = torch.floor(P.double() * float(B) / P[:, -1:].double()).clamp_(max=B).to(torch.int64)
    q += 2 * torch.arange(1, V + 1, device=logits.device)
    q[:, -1] = TOTAL
    return torch.cat([q.new_zeros(rows, 1), q], -1)


def _cumulative(logits):
    """[rows, V] logits -> P = cumsum(c) as int64 (the gpu-int profile's integer prefix sums)."""
    logits = logits.float()
    c = torch.floor(torch.exp(logits - logits.amax(-1, keepdim=True)) * float(1 << 24)).to(torch.int64)
    return torch.cumsum(c, -1)


def _cdf_at(P, j):
    """cdf[j] from P for j: [rows] or [rows, m] int64 in [0, V], with the same elementwise float64 steps as cdf_rows."""
    V = P.shape[1]
    B = TOTAL - 2 * V
    flat = j.dim() == 1
    j2 = j[:, None] if flat else j
    Pj = P.gather(1, (j2 - 1).clamp(0, V - 1))
    q = torch.floor(Pj.double() * float(B) / P[:, -1:].double()).clamp_(max=B).to(torch.int64) + 2 * j2
    q = torch.where(j2 == 0, torch.zeros_like(q), torch.where(j2 >= V, torch.full_like(q, TOTAL), q))
    return q[:, 0] if flat else q


def bounds_rows(logits, tokens):
    """(cdf[t], cdf[t + 1]) per row for tokens t ([rows] int64): the same values as cdf_rows without building the CDF."""
    P = _cumulative(logits)
    return _cdf_at(P, tokens), _cdf_at(P, tokens + 1)


def _scaled(b, width):
    return torch.floor(b.double() / float(TOTAL) * width)


_BLOCK = 512


def decode_rows(logits, width, position):
    """Symbol and its bounds per row, identical to search(cdf_rows(logits), width, position) = the last j with
    floor(cdf[j] / 2^30 * width) <= position. That test is monotone in j and holds at j = 0, so a two-level count finds
    it: over every _BLOCK-th j, then over the _BLOCK entries of the chosen block (about 20 GPU kernels, not 6 passes over
    the vocabulary)."""
    P = _cumulative(logits)
    rows, V = P.shape
    width, position = width.double()[:, None], position.double()[:, None]
    dev = P.device
    coarse = torch.arange(0, V, _BLOCK, device=dev).expand(rows, -1)
    k = (_scaled(_cdf_at(P, coarse), width) <= position).sum(-1, keepdim=True) - 1
    fine = coarse.gather(1, k) + torch.arange(_BLOCK, device=dev)
    ok = (fine < V) & (_scaled(_cdf_at(P, fine.clamp(max=V)), width) <= position)
    tok = coarse.gather(1, k)[:, 0] + ok.sum(-1) - 1
    return tok, _cdf_at(P, tok), _cdf_at(P, tok + 1)


def search(cdf, width, position):
    """Symbol per row as range.c's process() finds it: entries with floor(cdf / 2^30 * width) <= position, minus 1."""
    s = torch.floor(cdf.double() / float(TOTAL) * width.double()[:, None])
    return (s <= position.double()[:, None]).sum(-1) - 1


def _bounds(lo, hi):
    return np.array([0, lo, hi, TOTAL], dtype=np.uint32)


class _ZipStream:
    def __init__(self, tokens, offset=0):
        """offset: uncoded context tokens between the start token and the segment in the prompt (the primer)."""
        self.tokens, self.encoder, self.done, self.offset = tokens, Encoder(), 0, offset

    def rows(self, pos0, logits):
        """logits[j] is the row at prompt position pos0 + j, which predicts tokens[pos0 + j]."""
        if pos0 != self.done:
            raise RuntimeError(f"zip rows out of order: got position {pos0}, expected {self.done}")
        n = min(len(logits), len(self.tokens) - pos0)
        t = _tick()
        tok = torch.tensor(self.tokens[pos0:pos0 + n], device=logits.device)
        lo, hi = bounds_rows(logits[:n], tok)
        lo, hi = lo.tolist(), hi.tolist()
        t = _tick("zip_cdf", t)
        if DEBUG:
            self.bounds = getattr(self, "bounds", []) + list(zip(lo, hi))
        for a, b in zip(lo, hi):
            self.encoder.encode(_bounds(a, b), 1)
        _tick("zip_host", t)
        self.done += n


class _UnzipStream:
    def __init__(self, data, padding, count):
        self.decoder, self.count, self.tokens = Decoder(data, padding), count, []

    def step(self, token, lo, hi):
        ref = getattr(self, "ref", None)
        if ref is not None:
            j = len(self.tokens)
            if (token, lo, hi) != (ref[0][j], *ref[1][j]):
                raise RuntimeError(f"debug: first mismatch at step {j} of a segment with {self.ctx} context tokens: "
                                   f"unzip token {token} bounds {(lo, hi)}, zip token {ref[0][j]} bounds {ref[1][j]}")
        if self.decoder.decode(_bounds(lo, hi)) != 1:
            raise RuntimeError("GPU CDF search disagrees with the range decoder")
        self.tokens.append(token)


def _install_zip_hook():
    from vllm.v1.worker.gpu.sample import prompt_logprob as pl
    W = pl.PromptLogprobsWorker
    if getattr(W, "_logpile", False):
        return
    add, remove, compute = W.add_request, W.remove_request, W.compute_prompt_logprobs

    def add_request(self, req_id, req_idx, sampling_params):
        key = (sampling_params.extra_args or {}).get("logpile_zip")
        if key is not None:
            _REQKEY[req_id] = key
        return add(self, req_id, req_idx, sampling_params)

    def remove_request(self, req_id):
        _REQKEY.pop(req_id, None)
        return remove(self, req_id)

    def compute_prompt_logprobs(self, logits_fn, hidden_states, input_batch, *args, **kwargs):
        if _REQKEY:
            q = input_batch.query_start_loc_np
            start = input_batch.num_computed_prefill_tokens_np
            for i, req_id in enumerate(input_batch.req_ids):
                key = _REQKEY.get(req_id)
                if key is None:
                    continue
                stream, a, b = _ZIP[key], int(q[i]), int(q[i + 1])
                pos0 = int(start[i]) - stream.offset  # segment token predicted by row a (prompt row p predicts token p + 1)
                lo, hi = a + max(0, -pos0), min(b, a + len(stream.tokens) - pos0)
                for s in range(lo, hi, _ROWS):
                    e = min(hi, s + _ROWS)
                    t = _tick()
                    lg = logits_fn(hidden_states[s:e])
                    _tick("zip_logits", t)
                    stream.rows(pos0 + s - a, lg)
        return compute(self, logits_fn, hidden_states, input_batch, *args, **kwargs)

    W.add_request, W.remove_request, W.compute_prompt_logprobs = add_request, remove_request, compute_prompt_logprobs
    W._logpile = True


def _force_processor():
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

    class ArithmeticDecodeProcessor(LogitsProcessor):
        """Decodes each step's token from the arithmetic code and forces it (all other logits -inf)."""

        def __init__(self, vllm_config, req_states):
            self.slots = {}
            self.prefill_len = req_states.prefill_len.np  # host copy, per request slot

        def add_request(self, req_idx, sampling_params):
            key = (sampling_params.extra_args or {}).get("logpile_unzip")
            if key is None:
                self.slots.pop(req_idx, None)
                return False
            self.slots[req_idx] = _UNZIP[key]
            return True

        def apply(self, logits, ctx):
            # A request still in chunked prefill (prompt longer than this step's share of the token budget) gets a logits
            # row whose sample is discarded: skip it, or the decoder would advance on it (seq_len < prefill_len).
            seq = ctx.seq_lens_upper_bound_np
            rows = [(r, self.slots[int(s)]) for r, s in enumerate(ctx.idx_mapping_np)
                    if int(s) in self.slots and seq[r] >= self.prefill_len[int(s)]]
            if not rows:
                return logits
            if logits.shape[0] != len(ctx.idx_mapping_np):
                raise RuntimeError("speculative decoding is not supported")
            t0 = _tick()
            idx = torch.tensor([r for r, _ in rows], device=logits.device)
            win = torch.tensor([st.decoder.window() for _, st in rows], dtype=torch.float64).to(logits.device)
            t = _tick("unzip_window", t0)
            tokens, lo, hi = decode_rows(logits[idx], win[:, 0], win[:, 1])
            tl, ll, hl = tokens.tolist(), lo.tolist(), hi.tolist()
            t = _tick("unzip_search", t)
            for (_, st), tk, a, b in zip(rows, tl, ll, hl):
                st.step(tk, a, b)
            t = _tick("unzip_host", t)
            logits[idx] = float("-inf")
            logits[idx, tokens] = 0.0
            _tick("unzip_mask", t)
            if PROFILE:
                PROF["unzip_steps"] += 1; PROF["unzip_rows"] += len(rows)
            return logits

    return ArithmeticDecodeProcessor


def _varint(v):
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _read_varint(data, pos):
    v = shift = 0
    while True:
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << shift; shift += 7
        if not b & 0x80:
            return v, pos


class VllmCoder:
    """compress_many / decompress_many code a list of texts in one vLLM batch each (all segments of all texts)."""

    def __init__(self, model, segment=8192, budget=8192, gpu_memory_utilization=0.7, prime=0, **engine_kwargs):
        """prime=K: the first K tokens of each text are their own segment, and every later segment of that text has them
        as uncoded context in its prompt ([start] + primer + segment). Unzip then runs in two batches: every primer, then
        every other segment. K = 0: independent segments with only the start token as context."""
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams
        import vllm
        self.SamplingParams = SamplingParams
        _install_zip_hook()
        self.segment, self.budget, self.prime = segment, budget, prime
        self.llm = LLM(model=model, enable_prefix_caching=False, max_model_len=segment + prime + 2, max_num_batched_tokens=budget,
                       gpu_memory_utilization=gpu_memory_utilization, seed=0, logits_processors=[_force_processor()],
                       **engine_kwargs)
        self.tok = self.llm.get_tokenizer()
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(self.start, int) or self.start < 0:
            self.start = self.tok.eos_token_id
        self.config = dict(model=os.path.basename(os.path.normpath(model)), vllm=vllm.__version__,
                           gpu=torch.cuda.get_device_name(0), segment=segment, budget=budget,
                           batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"), start=self.start, **engine_kwargs)
        if prime:
            self.config["prime"] = prime  # absent when 0, so files written before the option keep their fingerprint
        self.fp = hashlib.sha256(repr(sorted(self.config.items())).encode()).digest()[:8]

    # tokens <-> text
    def encode_text(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.tok.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError("text does not survive tokenization")
        return ids

    def _segments(self, tokens):
        """[(context, segment)]: the primer (if any) with no context, then segments of the rest with the primer as context."""
        head, rest = tokens[:self.prime], tokens[self.prime:]
        out = [([], head)] if head else []
        return out + [(head, rest[s:s + self.segment]) for s in range(0, len(rest), self.segment)]

    def compress_tokens_many(self, token_lists):
        from vllm.inputs import TokensPrompt
        prompts, params, owners = [], [], []
        for i, tokens in enumerate(token_lists):
            for k, (ctx, seg) in enumerate(self._segments(tokens)):
                key = next(_keys)
                _ZIP[key] = _ZipStream(seg, len(ctx))
                _ZIP[key].compressed_key = (i, k)
                prompts.append(TokensPrompt(prompt_token_ids=[self.start] + ctx + seg))
                params.append(self.SamplingParams(max_tokens=1, temperature=0.0, detokenize=False,
                                                  extra_args={"logpile_zip": key}))
                owners.append((i, key))
        if prompts:
            self.llm.generate(prompts, params, use_tqdm=False)
        out = [bytearray(MAGIC + self.fp + _varint(len(t))) for t in token_lists]
        for i, key in owners:
            st = _ZIP.pop(key)
            if DEBUG:
                _REF[st.compressed_key] = (st.tokens, st.bounds)
            if st.done != len(st.tokens):
                raise RuntimeError(f"zip hook saw {st.done} of {len(st.tokens)} rows")
            data, padding = st.encoder.finish()
            out[i] += _varint(len(st.tokens)) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    def decompress_tokens_many(self, blobs):
        segs, counts = [], []  # segs[i] = [(n, data, padding)] per text
        for data in blobs:
            if data[:4] != MAGIC or data[4:12] != self.fp:
                raise ValueError("written by another model, vLLM version, GPU type or engine config")
            total, pos = _read_varint(data, 12)
            counts.append(total)
            segs.append([])
            while pos < len(data):
                n, pos = _read_varint(data, pos)
                bits, pos = _read_varint(data, pos)
                nbytes, padding = bits // 8, bits % 8
                segs[-1].append((n, bytes(data[pos:pos + nbytes]), padding))
                pos += nbytes
        result = [[] for _ in blobs]
        if self.prime:  # batch 1: every primer, decoded with only the start token as context
            heads = self._decode([(i, [], s[0], (i, 0)) for i, s in enumerate(segs) if s])
            for i, t in heads.items():
                result[i] += t[0]
            rest = [(i, list(result[i]), x, (i, k + 1)) for i, s in enumerate(segs) for k, x in enumerate(s[1:])]
        else:
            rest = [(i, [], x, (i, k)) for i, s in enumerate(segs) for k, x in enumerate(s)]
        for i, ts in self._decode(rest).items():
            for t in ts:
                result[i] += t
        for r, c in zip(result, counts):
            if len(r) != c:
                raise ValueError("token count mismatch")
        return result

    def _decode(self, jobs):
        """jobs: [(text index, context tokens, (n, data, padding))] -> {text index: [segment tokens, in job order]}, one batch."""
        from vllm.inputs import TokensPrompt
        prompts, params, owners = [], [], []
        for i, ctx, (n, data, padding), *dbg in jobs:
            key = next(_keys)
            _UNZIP[key] = _UnzipStream(data, padding, n)
            if DEBUG and dbg and dbg[0] in _REF:
                _UNZIP[key].ref, _UNZIP[key].ctx = _REF[dbg[0]], len(ctx)
            prompts.append(TokensPrompt(prompt_token_ids=[self.start] + list(ctx)))
            params.append(self.SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, detokenize=False,
                                              skip_special_tokens=False, extra_args={"logpile_unzip": key}))
            owners.append((i, key))
        outs = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
        out = {}
        for (i, key), o in zip(owners, outs):
            st = _UNZIP.pop(key)
            if list(o.outputs[0].token_ids) != st.tokens or len(st.tokens) != st.count:
                raise RuntimeError("vLLM did not emit the forced tokens")
            out.setdefault(i, []).append(st.tokens)
        return out

    def compress_many(self, texts):
        return self.compress_tokens_many([self.encode_text(t) for t in texts])

    def decompress_many(self, blobs):
        return [self.tok.decode(t, clean_up_tokenization_spaces=False) for t in self.decompress_tokens_many(blobs)]
