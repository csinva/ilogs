"""Cached CPU language-model arithmetic coding, with explicit inference profiles."""

from dataclasses import dataclass

import torch

from ilogs.cpu._batch import Context, steps
from ilogs.cpu._cache import PreallocCache
from ilogs.cpu._inference import inference_operation, prepare_model, select_quantized_engine
from ilogs.cpu import induction_lookup
from ilogs.cpu import parallel
from ilogs.cpu import prefill
from ilogs.cpu._range import Decoder, Encoder
from ilogs.cpu.probability import PROFILE


@dataclass(frozen=True)
class Code:
    data: bytes
    padding: int
    token_count: int
    inference: str = "singleton-fp32-v1"

    @property
    def bits(self):
        return 8 * len(self.data) - self.padding


@dataclass(frozen=True)
class BatchCode:
    codes: tuple[Code, ...]
    width: int = 1
    profile: str = PROFILE
    inference: str = "compact-fp32-v1"


class ArithmeticCoder:
    def __init__(self, lm, tokenizer=None, precision="fp32", window=None, keep=None, match=False, induction_lookup=0,
                 chunk=0, parallel_zip=False, sink=0, shift=False):
        """window: max cached tokens before the context is rebuilt (default: the
        model's position limit, if it declares one). keep: tokens retained when
        rebuilding (default: 3/4 of the window). match: mix in a token match
        model over the full history (helps repetitive data such as logs).
        induction_lookup: K >= 2 enables induction lookup coding for
        compress()/decompress() with one stream: up to K-1 guessed tokens are
        verified per model forward (see ilogs/cpu/induction_lookup.py for the
        losslessness argument). chunk: C >= 2 enables fast zip: the encoder
        codes C tokens per model forward and the decoder re-runs that forward
        with guessed inputs (see ilogs/cpu/parallel.py, including the premise it
        adds). parallel_zip: patch the model with ilogs.cpu.invariant (fixed-order
        CPU kernels, prefill == decode bitwise) so compress() scores each context
        window in one forward; decompress() is the ordinary sequential decode
        (see ilogs/cpu/prefill.py). sink: S >= 1 keeps the first S fed tokens (the
        start token and the beginning of the text) in every rebuilt context, as
        the attention sinks of StreamingLLM (arXiv 2309.17453): a rebuild keeps
        those S plus the last keep - 1 - S fed tokens. shift: instead of rebuilding the
        cache with a prefill of the kept tokens, drop the others from it and rotate the
        kept keys back to their new positions (rotary-position models only; see
        PreallocLayer.shift), so a full window costs no forward. All eight are part of
        the format."""
        if precision not in {"fp32", "int8"}:
            raise ValueError("precision must be fp32 or int8")
        self.precision = precision
        if precision == "int8":
            select_quantized_engine()
        profile = (
            precision
            if precision == "fp32"
            else f"int8-{torch.backends.quantized.engine}"
        )
        self.singleton_profile = f"singleton-{profile}-v1"
        self.batch_profile = f"compact-{profile}-v1"
        if next(lm.parameters()).device.type != "cpu":
            raise ValueError("This codec currently supports CPU models only")
        if lm.training:
            raise ValueError("Call model.eval() before constructing the codec")
        self.lm = prepare_model(lm, precision)
        self.tokenizer = tokenizer
        self.bos = lm.config.bos_token_id
        if self.bos is None:
            raise ValueError("The model must supply bos_token_id")
        if window is None:
            window = getattr(lm.config, "n_positions", None) or getattr(
                lm.config, "max_position_embeddings", None
            )
        if window is not None:
            keep = keep if keep is not None else (3 * window) // 4
            if not 2 <= keep < window:
                raise ValueError("Need 2 <= keep < window")
        self.window, self.keep, self.match = window, keep, bool(match)
        if sink and (window is None or not 1 <= sink < keep - 1 or induction_lookup or chunk):
            raise ValueError("sink needs a window, 1 <= sink < keep - 1, and no induction_lookup or chunk")
        self.sink = int(sink)
        self.shift = bool(shift)
        self._inv_freq = None
        if self.shift:
            if window is None or induction_lookup or chunk:
                raise ValueError("shift needs a window and no induction_lookup or chunk")
            self._inv_freq = _rope_inv_freq(lm)
        if induction_lookup and (induction_lookup < 2 or match):
            raise ValueError("induction_lookup must be 0 or >= 2, and is not combined with match")
        if induction_lookup and window is not None and keep - 1 + induction_lookup > window:
            raise ValueError("Need keep - 1 + induction_lookup <= window")
        self.induction_lookup = int(induction_lookup)
        if chunk and (chunk < 2 or match or induction_lookup):
            raise ValueError("chunk must be 0 or >= 2, and is not combined with match or induction_lookup")
        if chunk and window is not None and keep - 1 + chunk > window:
            raise ValueError("Need keep - 1 + chunk <= window")
        self.chunk = int(chunk)
        if parallel_zip and (induction_lookup or chunk or precision != "fp32"):
            raise ValueError("parallel_zip is fp32 only and not combined with induction_lookup or chunk")
        self.parallel_zip = bool(parallel_zip)
        if self.parallel_zip:
            from ilogs.cpu.invariant import make_shape_invariant
            make_shape_invariant(self.lm)
        self.plain_cache = _plain_cache(self.lm)
        if self.chunk:
            parallel.prepare(self)  # row-invariant MoE experts, then the premise check (raises if it fails)
        if self.match:
            self.singleton_profile += "+match"
            self.batch_profile += "+match"
        if self.induction_lookup:
            self.batch_profile += f"+induction{self.induction_lookup}"
        if self.chunk:
            self.batch_profile += f"+chunk{self.chunk}"
        if self.parallel_zip:
            self.batch_profile += "+invariant"
        if self.shift:
            if not self.plain_cache:
                raise ValueError("shift needs a plain key/value cache")
            self.batch_profile += "+shift"

    def _prefill(self, histories):
        """Build a fresh cache from equal-length token histories (one forward)."""
        with torch.inference_mode():
            out = self.lm(
                input_ids=torch.tensor(histories), past_key_values=self._new_cache(), use_cache=True
            )
        return out.past_key_values

    def _slide(self, histories, cache):
        """The window is full: keep the first `sink` and the last keep - 1 - sink fed tokens. Returns the new histories and
        cache: a prefill of them, or (shift) the same cache with the others dropped and the kept keys re-positioned."""
        s, n = self.sink, len(histories[0])
        start = n - (self.keep - 1 - s)
        histories = [h[:s] + h[start:] for h in histories]
        if not self.shift:
            return histories, self._prefill(histories)
        angle = (start - s) * self._inv_freq
        emb = torch.cat((angle, angle))
        cache.shift(s, start, emb.cos(), emb.sin())
        return histories, cache

    def _new_cache(self):
        """PreallocCache for models whose cache is plain key/value layers; otherwise None (the model builds its own
        cache, e.g. recurrent state for linear attention or Mamba layers)."""
        return PreallocCache() if self.plain_cache else None

    def _probs(self, token, cache):
        pdfs, cache = self._probs_batch([token], cache)
        return pdfs[0], cache

    def _probs_batch(self, tokens, cache):
        with torch.inference_mode():
            out = self.lm(
                input_ids=torch.tensor(tokens).reshape(-1, 1),
                past_key_values=cache,
                use_cache=True,
            )
            pdfs = out.logits[:, -1].float().softmax(-1).numpy()
        return pdfs, out.past_key_values

    @inference_operation
    def encode_tokens(self, tokens):
        encoder = Encoder()
        previous, context = self.bos, Context(self, 1)
        for token in tokens:
            pdf = context.probs([previous])[0]
            if not 0 <= token < pdf.size:
                raise ValueError("Token outside model vocabulary")
            encoder.encode_pdf(pdf, token)
            previous = token
        data, padding = encoder.finish()
        return Code(data, padding, len(tokens), self.singleton_profile)

    @inference_operation
    def decode_random(self, data, padding=0, max_tokens=4096):
        if not data or not 0 <= padding < 8 or max_tokens < 1:
            raise ValueError("Invalid bitstream, padding, or token limit")
        decoder = Decoder(data, padding)
        previous, context = self.bos, Context(self, 1)
        tokens = []
        for _ in range(max_tokens + 1):
            pdf = context.probs([previous])[0]
            try:
                token = int(decoder.decode_pdf(pdf))
            except StopIteration:
                return tokens
            if len(tokens) == max_tokens:
                raise ValueError("Token limit reached before bitstream exhaustion")
            tokens.append(token)
            previous = token
        raise AssertionError("unreachable")

    @inference_operation
    def decode_tokens(self, code):
        if code.inference != self.singleton_profile:
            raise ValueError("Code requires its original batch/inference profile")
        if code.token_count < 0 or not code.data or not 0 <= code.padding < 8:
            raise ValueError("Invalid code metadata")
        decoder = Decoder(code.data, code.padding)
        previous, context = self.bos, Context(self, 1)
        tokens = []
        for _ in range(code.token_count):
            pdf = context.probs([previous])[0]
            try:
                token = int(decoder.decode_pdf(pdf))
            except StopIteration as exc:
                raise ValueError("Truncated code") from exc
            tokens.append(token)
            previous = token
        return tokens

    @inference_operation
    def encode_batch(self, sequences):
        """Encode token sequences together; keep the entire returned frame."""
        encoders = [Encoder() for _ in sequences]
        previous = [self.bos] * len(sequences)
        finished = [False] * len(sequences)
        limit = max(map(len, sequences), default=0)
        for step, active, pdfs in steps(self, previous, finished, limit):
            for row, i in enumerate(active):
                if step == len(sequences[i]):
                    finished[i] = True
                    continue
                token = sequences[i][step]
                encoders[i].encode_pdf(pdfs[row], token)
                previous[i] = token
        codes = tuple(
            Code(*encoder.finish(), len(tokens), self.batch_profile)
            for encoder, tokens in zip(encoders, sequences, strict=True)
        )
        return BatchCode(codes, len(codes), PROFILE, self.batch_profile)

    @inference_operation
    def decode_batch(self, batch):
        """Decode a complete frame with the same model and inference profile."""
        if (
            batch.profile != PROFILE
            or batch.width != len(batch.codes)
            or batch.inference != self.batch_profile
        ):
            raise ValueError("Incompatible arithmetic or inference profile")
        for code in batch.codes:
            if code.inference != batch.inference or code.token_count < 0:
                raise ValueError("Invalid batch code metadata")
        decoders = [Decoder(code.data, code.padding) for code in batch.codes]
        previous = [self.bos] * len(decoders)
        finished = [False] * len(decoders)
        sequences = [[] for _ in decoders]
        limit = max((code.token_count for code in batch.codes), default=0)
        for step, active, pdfs in steps(self, previous, finished, limit):
            for row, i in enumerate(active):
                if step == batch.codes[i].token_count:
                    finished[i] = True
                    continue
                try:
                    token = decoders[i].decode_pdf(pdfs[row])
                except StopIteration as exc:
                    raise ValueError("Truncated batch code") from exc
                sequences[i].append(token)
                previous[i] = token
        return sequences

    @inference_operation
    def decode_random_batch(self, streams, max_tokens=4096):
        """Map independent bytes to tokens using reproducible batch compaction."""
        if max_tokens < 1:
            raise ValueError("Invalid token limit")
        decoders = [Decoder(data) for data in streams]
        previous = [self.bos] * len(decoders)
        finished = [False] * len(decoders)
        sequences = [[] for _ in decoders]
        for step, active, pdfs in steps(self, previous, finished, max_tokens + 1):
            for row, i in enumerate(active):
                try:
                    token = decoders[i].decode_pdf(pdfs[row])
                except StopIteration:
                    finished[i] = True
                    continue
                if step == max_tokens:
                    raise ValueError("Token limit reached before bitstream exhaustion")
                sequences[i].append(token)
                previous[i] = token
        return sequences

    def encode(self, text):
        return self.encode_tokens(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, code):
        return self.tokenizer.decode(
            self.decode_tokens(code), skip_special_tokens=False
        )

    # ---- whole-text API with a self-describing byte container -------------

    @inference_operation
    def compress_tokens(self, tokens, streams=1):
        """Split tokens into `streams` contiguous segments coded in lockstep.

        More streams = larger model batches = faster encode and decode, at the
        cost of one context restart per extra stream."""
        if streams < 1:
            raise ValueError("streams must be >= 1")
        streams = max(1, min(streams, len(tokens)))
        if self.induction_lookup or self.chunk:
            if streams != 1:
                raise ValueError("induction lookup and chunked coding use a single stream")
            mode = parallel if self.chunk else induction_lookup
            data, padding = mode.encode(self, tokens)
            code = Code(data, padding, len(tokens), self.batch_profile)
            return self.to_bytes(BatchCode((code,), 1, PROFILE, self.batch_profile))
        if self.parallel_zip:
            if streams != 1:
                raise ValueError("parallel_zip uses a single stream")
            data, padding = prefill.encode(self, tokens)
            code = Code(data, padding, len(tokens), self.batch_profile)
            return self.to_bytes(BatchCode((code,), 1, PROFILE, self.batch_profile))
        size = -(-len(tokens) // streams) if tokens else 0
        segments = [tokens[i * size:(i + 1) * size] for i in range(streams)]
        return self.to_bytes(self.encode_batch(segments))

    @inference_operation
    def decompress_tokens(self, data):
        batch = self.from_bytes(data)
        if self.induction_lookup or self.chunk:
            (code,) = batch.codes
            if code.token_count == 0:
                return []
            mode = parallel if self.chunk else induction_lookup
            return mode.decode(self, code.data, code.padding, code.token_count)
        return [t for seg in self.decode_batch(self.from_bytes(data)) for t in seg]

    def compress(self, text, streams=1):
        return self.compress_tokens(
            self.tokenizer.encode(text, add_special_tokens=False), streams
        )

    def decompress(self, data):
        return self.tokenizer.decode(
            self.decompress_tokens(data), skip_special_tokens=False
        )

    _MAGIC = b"LC\x03"

    def _flags(self):
        return ((self.precision != "fp32") | (self.match << 1) | (bool(self.chunk) << 2) | (self.parallel_zip << 3)
                | (bool(self.sink) << 4) | (self.shift << 5))

    def to_bytes(self, batch):
        """Container: magic, flags (int8, match, chunked, parallel_zip, sink, shift), window, keep,
        induction lookup K (the chunk size C when chunked), the sink size S (only when
        the sink flag is set), stream count, then per
        stream (tokens, 8 * bytes + padding) as varints, then the payloads."""
        if batch.inference != self.batch_profile or batch.profile != PROFILE:
            raise ValueError("Incompatible arithmetic or inference profile")
        out = bytearray(self._MAGIC)
        out.append(self._flags())
        for value in (self.window or 0, self.keep or 0, self.chunk or self.induction_lookup) + ((self.sink,) if self.sink else ()) + (len(batch.codes),):
            out += _varint(value)
        for code in batch.codes:
            out += _varint(code.token_count) + _varint(8 * len(code.data) + code.padding)
        for code in batch.codes:
            out += code.data
        return bytes(out)

    def from_bytes(self, data):
        if data[:3] != self._MAGIC:
            raise ValueError("Not a ilogs container")
        if data[3] != self._flags():
            raise ValueError("Container was written with another precision, match, chunk, parallel_zip, sink or shift setting")
        pos = 4
        window, pos = _read_varint(data, pos)
        keep, pos = _read_varint(data, pos)
        induction_lookup, pos = _read_varint(data, pos)
        if (window or None, keep or None, induction_lookup) != (self.window, self.keep, self.chunk or self.induction_lookup):
            raise ValueError("Container was written with another window or induction lookup setting")
        if self.sink:
            sink, pos = _read_varint(data, pos)
            if sink != self.sink:
                raise ValueError("Container was written with another sink size")
        count, pos = _read_varint(data, pos)
        meta = []
        for _ in range(count):
            tokens, pos = _read_varint(data, pos)
            bits, pos = _read_varint(data, pos)
            meta.append((tokens, bits >> 3, bits & 7))
        codes = []
        for tokens, length, padding in meta:
            codes.append(Code(data[pos:pos + length], padding, tokens, self.batch_profile))
            pos += length
        if pos != len(data):
            raise ValueError("Trailing or missing container bytes")
        return BatchCode(tuple(codes), count, PROFILE, self.batch_profile)


def _rope_inv_freq(lm):
    """float64 inverse frequencies of the model's plain rotary embedding (rope_type default, no attention scaling, full head
    dimension), for re-positioning cached keys; ValueError for other position schemes (e.g. GPT-2's learned positions)."""
    mods = [m for m in lm.modules() if hasattr(m, "inv_freq")]
    if len(mods) != 1:
        raise ValueError("shift needs exactly one rotary embedding (rotary-position models only)")
    m = mods[0]
    if getattr(m, "rope_type", "default") != "default" or getattr(m, "attention_scaling", 1.0) != 1.0:
        raise ValueError("shift supports plain rotary embeddings only")
    head_dim = getattr(lm.config, "head_dim", None) or lm.config.hidden_size // lm.config.num_attention_heads
    if 2 * m.inv_freq.numel() != head_dim:
        raise ValueError("shift needs rotary embeddings over the full head dimension")
    return m.inv_freq.detach().to(torch.float64).cpu()


def _plain_cache(lm):
    """True if every cache layer is key/value attention (full or sliding): PreallocCache keeps the full history
    (the model's mask applies any sliding window) and can be cropped. False for recurrent state (linear attention,
    Mamba), which the model's own cache holds."""
    try:
        from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer
        cache = DynamicCache(config=lm.config)
    except Exception:  # not a transformers config (test models)
        return True
    return all(type(layer) in (DynamicLayer, DynamicSlidingWindowLayer) for layer in cache.layers)


def _varint(value):
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _read_varint(data, pos):
    value = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("Truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, pos
