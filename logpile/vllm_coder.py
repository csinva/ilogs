"""Parallel-forward zip on GPU with vLLM: zip scores each segment in one prefill, unzip is ordinary token-by-token decoding.

Lossless only if prefill and decode give bit-identical logits. vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1)
gives that for Qwen3 (report 01, Sec. 4), within one vLLM version, GPU type, model and engine config. So the engine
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

import hashlib
import itertools
import os
import struct

import numpy as np
import torch

from ._range import Decoder, Encoder

MAGIC = b"LPV1"
_ZIP = {}       # key -> _ZipStream
_UNZIP = {}     # key -> _UnzipStream
_REQKEY = {}    # runner request id -> zip key
_ROWS = 256     # rows per compute_logits call in the zip hook (bounds GPU memory)
_keys = itertools.count()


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


def search(cdf, width, position):
    """Symbol per row as range.c's process() finds it: entries with floor(cdf / 2^30 * width) <= position, minus 1."""
    s = torch.floor(cdf.double() / float(TOTAL) * width.double()[:, None])
    return (s <= position.double()[:, None]).sum(-1) - 1


def _bounds(lo, hi):
    return np.array([0, lo, hi, TOTAL], dtype=np.uint32)


class _ZipStream:
    def __init__(self, tokens):
        self.tokens, self.encoder, self.done = tokens, Encoder(), 0

    def rows(self, pos0, logits):
        """logits[j] is the row at prompt position pos0 + j, which predicts tokens[pos0 + j]."""
        if pos0 != self.done:
            raise RuntimeError(f"zip rows out of order: got position {pos0}, expected {self.done}")
        n = min(len(logits), len(self.tokens) - pos0)
        cdf = cdf_rows(logits[:n])
        tok = torch.tensor(self.tokens[pos0:pos0 + n], device=cdf.device)[:, None]
        lo, hi = cdf.gather(1, tok)[:, 0].tolist(), cdf.gather(1, tok + 1)[:, 0].tolist()
        for a, b in zip(lo, hi):
            self.encoder.encode(_bounds(a, b), 1)
        self.done += n


class _UnzipStream:
    def __init__(self, data, padding, count):
        self.decoder, self.count, self.tokens = Decoder(data, padding), count, []

    def step(self, token, lo, hi):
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
                pos0 = int(start[i])
                for s in range(a, b, _ROWS):
                    if pos0 + s - a >= len(stream.tokens):
                        break
                    e = min(b, s + _ROWS)
                    stream.rows(pos0 + s - a, logits_fn(hidden_states[s:e]))
        return compute(self, logits_fn, hidden_states, input_batch, *args, **kwargs)

    W.add_request, W.remove_request, W.compute_prompt_logprobs = add_request, remove_request, compute_prompt_logprobs
    W._logpile = True


def _force_processor():
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

    class ArithmeticDecodeProcessor(LogitsProcessor):
        """Decodes each step's token from the arithmetic code and forces it (all other logits -inf)."""

        def __init__(self, vllm_config, req_states):
            self.slots = {}

        def add_request(self, req_idx, sampling_params):
            key = (sampling_params.extra_args or {}).get("logpile_unzip")
            if key is None:
                self.slots.pop(req_idx, None)
                return False
            self.slots[req_idx] = _UNZIP[key]
            return True

        def apply(self, logits, ctx):
            rows = [(r, self.slots[int(s)]) for r, s in enumerate(ctx.idx_mapping_np) if int(s) in self.slots]
            if not rows:
                return logits
            if logits.shape[0] != len(ctx.idx_mapping_np):
                raise RuntimeError("speculative decoding is not supported")
            idx = torch.tensor([r for r, _ in rows], device=logits.device)
            win = torch.tensor([st.decoder.window() for _, st in rows], dtype=torch.float64).to(logits.device)
            cdf = cdf_rows(logits[idx])
            tokens = search(cdf, win[:, 0], win[:, 1])
            lo, hi = cdf.gather(1, tokens[:, None])[:, 0], cdf.gather(1, tokens[:, None] + 1)[:, 0]
            for (_, st), t, a, b in zip(rows, tokens.tolist(), lo.tolist(), hi.tolist()):
                st.step(t, a, b)
            logits[idx] = float("-inf")
            logits[idx, tokens] = 0.0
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

    def __init__(self, model, segment=8192, budget=8192, gpu_memory_utilization=0.7, **engine_kwargs):
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams
        import vllm
        self.SamplingParams = SamplingParams
        _install_zip_hook()
        self.segment, self.budget = segment, budget
        self.llm = LLM(model=model, enable_prefix_caching=False, max_model_len=segment + 2, max_num_batched_tokens=budget,
                       gpu_memory_utilization=gpu_memory_utilization, seed=0, logits_processors=[_force_processor()],
                       **engine_kwargs)
        self.tok = self.llm.get_tokenizer()
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(self.start, int) or self.start < 0:
            self.start = self.tok.eos_token_id
        self.config = dict(model=os.path.basename(os.path.normpath(model)), vllm=vllm.__version__,
                           gpu=torch.cuda.get_device_name(0), segment=segment, budget=budget,
                           batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"), start=self.start, **engine_kwargs)
        self.fp = hashlib.sha256(repr(sorted(self.config.items())).encode()).digest()[:8]

    # tokens <-> text
    def encode_text(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.tok.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError("text does not survive tokenization")
        return ids

    def _segments(self, tokens):
        return [tokens[s:s + self.segment] for s in range(0, len(tokens), self.segment)]

    def compress_tokens_many(self, token_lists):
        from vllm.inputs import TokensPrompt
        prompts, params, owners = [], [], []
        for i, tokens in enumerate(token_lists):
            for seg in self._segments(tokens):
                key = next(_keys)
                _ZIP[key] = _ZipStream(seg)
                prompts.append(TokensPrompt(prompt_token_ids=[self.start] + seg))
                params.append(self.SamplingParams(max_tokens=1, temperature=0.0, detokenize=False,
                                                  extra_args={"logpile_zip": key}))
                owners.append((i, key))
        if prompts:
            self.llm.generate(prompts, params, use_tqdm=False)
        out = [bytearray(MAGIC + self.fp + _varint(len(t))) for t in token_lists]
        for i, key in owners:
            st = _ZIP.pop(key)
            if st.done != len(st.tokens):
                raise RuntimeError(f"zip hook saw {st.done} of {len(st.tokens)} rows")
            data, padding = st.encoder.finish()
            out[i] += _varint(len(st.tokens)) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    def decompress_tokens_many(self, blobs):
        from vllm.inputs import TokensPrompt
        prompts, params, owners, counts = [], [], [], []
        for i, data in enumerate(blobs):
            if data[:4] != MAGIC or data[4:12] != self.fp:
                raise ValueError("written by another model, vLLM version, GPU type or engine config")
            total, pos = _read_varint(data, 12)
            counts.append(total)
            while pos < len(data):
                n, pos = _read_varint(data, pos)
                bits, pos = _read_varint(data, pos)
                nbytes, padding = bits // 8, bits % 8
                key = next(_keys)
                _UNZIP[key] = _UnzipStream(bytes(data[pos:pos + nbytes]), padding, n)
                pos += nbytes
                prompts.append(TokensPrompt(prompt_token_ids=[self.start]))
                params.append(self.SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, detokenize=False,
                                                  skip_special_tokens=False, extra_args={"logpile_unzip": key}))
                owners.append((i, key))
        outs = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
        result = [[] for _ in blobs]
        for (i, key), o in zip(owners, outs):
            st = _UNZIP.pop(key)
            if list(o.outputs[0].token_ids) != st.tokens or len(st.tokens) != st.count:
                raise RuntimeError("vLLM did not emit the forced tokens")
            result[i] += st.tokens
        for r, c in zip(result, counts):
            if len(r) != c:
                raise ValueError("token count mismatch")
        return result

    def compress_many(self, texts):
        return self.compress_tokens_many([self.encode_text(t) for t in texts])

    def decompress_many(self, blobs):
        return [self.tok.decode(t, clean_up_tokenization_spaces=False) for t in self.decompress_tokens_many(blobs)]
