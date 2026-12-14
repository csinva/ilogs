"""Fast zip (chunk=C, ilogs/cpu/parallel.py): round trips, one encoder forward per chunk, and the bitwise row-invariance
premise on real models (rows 0..r of a fixed-shape forward must not depend on inputs after r)."""

from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch
from support import TinyLM

from ilogs import ArithmeticCoder
from ilogs.cpu.parallel import Guesser
from test_induction_lookup import repetitive


class PrefixLM(TinyLM):
    """Causal and context sensitive: row i also sees the running mean of inputs 0..i and the cache length."""

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        out = super().forward(input_ids, past_key_values, use_cache)
        rows = self.table[input_ids]
        steps = torch.arange(1, input_ids.shape[-1] + 1).reshape(1, -1, 1)
        prefix = rows.cumsum(dim=1) / steps
        bias = 0.01 * (out.past_key_values.length - input_ids.shape[-1])
        return SimpleNamespace(logits=out.logits + prefix + bias, past_key_values=out.past_key_values)


@pytest.mark.parametrize("model_cls", [TinyLM, PrefixLM])
@pytest.mark.parametrize("chunk", [2, 5, 16])
@pytest.mark.parametrize("seed", range(3))
def test_round_trip(model_cls, chunk, seed):
    codec = ArithmeticCoder(model_cls(), window=48, keep=24, chunk=chunk)
    for n in (0, 1, 2, 7, 300):
        tokens = repetitive(n, seed)
        assert codec.decompress_tokens(codec.compress_tokens(tokens)) == tokens
    noise = [random.Random(seed).randrange(256) for _ in range(120)]
    assert codec.decompress_tokens(codec.compress_tokens(noise)) == noise


def test_one_encoder_forward_per_chunk():
    lm = TinyLM()
    tokens = repetitive(1000, 5)
    codec = ArithmeticCoder(lm, chunk=64)  # construction runs the premise check
    lm.calls, lm.shapes = 0, []
    codec.compress_tokens(tokens)
    assert lm.calls == 16 and set(lm.shapes) == {(1, 64), (1, 1000 - 15 * 64)}


def test_settings_are_checked():
    data = ArithmeticCoder(TinyLM(), chunk=8).compress_tokens(repetitive(50, 1))
    for other in (dict(chunk=16), dict(), dict(induction_lookup=8)):
        with pytest.raises(ValueError):
            ArithmeticCoder(TinyLM(), **other).decompress_tokens(data)
    for bad in (dict(chunk=1), dict(chunk=8, induction_lookup=4), dict(chunk=8, match=True), dict(chunk=40, window=48, keep=24)):
        with pytest.raises(ValueError):
            ArithmeticCoder(TinyLM(), **bad)
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM(), chunk=8).compress_tokens([1, 2, 3], streams=2)


def test_guesser_chains_lookups():
    g = Guesser()
    for t in [1, 2, 3, 9, 1, 2, 3]:
        g.append(t)
    assert g.guess(6) == [9, 1, 2, 3, 9, 1]
    assert Guesser().guess(3) == [0, 0, 0]


def _load(repo):
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(repo, local_files_only=True, dtype=torch.float32).eval()
        return model, transformers.AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} weights not cached")


@pytest.mark.integration
@pytest.mark.parametrize("repo", ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M"])
@pytest.mark.parametrize("chunk", [16, 64])
def test_rows_ignore_later_inputs_bitwise(repo, chunk):
    """The premise of parallel.py: same shape and cache, inputs after row r randomized -> rows 0..r bitwise equal."""
    from ilogs.cpu._cache import PreallocCache
    model, tok = _load(repo)
    ids = tok.encode(open(str(Path(__file__).resolve().parent / "fixtures" / "Apache_2k.log")).read()[:6000])
    rng = random.Random(0)
    with torch.inference_mode():
        for prefix in (0, 37, 300, 700):
            def run(inputs):
                cache = PreallocCache()
                if prefix:
                    model(input_ids=torch.tensor([ids[:prefix]]), past_key_values=cache, use_cache=True)
                return model(input_ids=torch.tensor([inputs]), past_key_values=cache, use_cache=True).logits[0]
            base = ids[prefix:prefix + chunk]
            ref = run(base)
            for _ in range(6):
                r = rng.randrange(chunk)
                out = run(base[:r + 1] + [rng.randrange(model.config.vocab_size) for _ in range(chunk - r - 1)])
                assert torch.equal(out[:r + 1], ref[:r + 1]), (prefix, r)


@pytest.mark.integration
def test_gpt2_chunked_with_window():
    model, tok = _load("openai-community/gpt2")
    codec = ArithmeticCoder(model, tok, window=96, keep=48, chunk=16)
    text = "".join(f"[notice] worker {i * 37 % 101} started in slot {i % 7}\n" for i in range(25))
    assert codec.decompress(codec.compress(text)) == text


def test_model_breaking_the_premise_is_refused():
    """Rows that see later inputs (as eager MoE dispatch does through its shapes) fail the construction check."""
    from test_induction_lookup import NonCausalLM
    with pytest.raises(ValueError, match="changes with later inputs"):
        ArithmeticCoder(NonCausalLM(), chunk=8)


ARCHS = ["gpt2", "llama", "gemma2", "mixtral", "qwen3_moe", "gpt_oss", "deepseek_v3", "qwen3_next", "mamba", "mamba2",
         "falcon_h1", "bamba", "jamba", "lfm2", "granitemoehybrid"]


@pytest.mark.integration
@pytest.mark.parametrize("arch", ARCHS)
def test_round_trip_across_architectures(arch):
    """Small random-weight models built from each config (data/benchmarks/row_invariance.py): dense, sliding window,
    MoE (experts switched to ilogs_tiled), hybrid linear attention and Mamba (cache snapshots instead of crops)."""
    pytest.importorskip("transformers")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "compress_v1" / "data" / "benchmarks"))
    from row_invariance import build
    model = build(arch)
    codec = ArithmeticCoder(model, chunk=16)
    tokens = [t % 509 + 3 for t in repetitive(200, 1)]
    assert codec.decompress_tokens(codec.compress_tokens(tokens)) == tokens
