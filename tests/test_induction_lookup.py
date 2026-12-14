"""Induction lookup coding must round-trip exactly, including for models whose
rows depend on later (guessed) inputs: the proof does not assume causality."""

import random
from types import SimpleNamespace

import pytest
import torch
from support import ByteTokenizer, TinyCache, TinyLM

from ilogs import ArithmeticCoder
from ilogs.cpu.induction_lookup import Drafter


class NonCausalLM(TinyLM):
    """Every row sees every input of the call (and the cache length), so rows
    conditioned on wrong guesses differ wildly from the true conditional."""

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        out = super().forward(input_ids, past_key_values, use_cache)
        mix = self.table[input_ids].mean(dim=1, keepdim=True)
        bias = 0.01 * out.past_key_values.length
        return SimpleNamespace(logits=out.logits + mix + bias, past_key_values=out.past_key_values)


def repetitive(n, seed):
    rng = random.Random(seed)
    lines = [[rng.randrange(1, 256) for _ in range(rng.randrange(3, 12))] for _ in range(6)]
    out = []
    while len(out) < n:
        line = list(rng.choice(lines))
        line[rng.randrange(len(line))] = rng.randrange(1, 256)  # a varying field
        out += line
    return out[:n]


@pytest.mark.parametrize("model_cls", [TinyLM, NonCausalLM])
@pytest.mark.parametrize("k", [2, 5, 16])
@pytest.mark.parametrize("seed", range(4))
def test_round_trip(model_cls, k, seed):
    codec = ArithmeticCoder(model_cls(), window=48, keep=24, induction_lookup=k)
    for n in (0, 1, 2, 7, 300):
        tokens = repetitive(n, seed)
        assert codec.decompress_tokens(codec.compress_tokens(tokens)) == tokens


def test_random_tokens_and_fewer_forwards():
    tokens = repetitive(400, 9)
    plain, spec = TinyLM(), TinyLM()
    ArithmeticCoder(plain).compress_tokens(tokens)
    codec = ArithmeticCoder(spec, induction_lookup=8)
    data = codec.compress_tokens(tokens)
    assert spec.calls < 0.7 * plain.calls
    assert codec.decompress_tokens(data) == tokens
    noise = [random.Random(3).randrange(256) for _ in range(200)]
    assert codec.decompress_tokens(codec.compress_tokens(noise)) == noise


def test_settings_are_checked():
    data = ArithmeticCoder(TinyLM(), induction_lookup=4).compress_tokens([1, 2, 3])
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM(), induction_lookup=8).decompress_tokens(data)
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM()).decompress_tokens(data)
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM(), induction_lookup=4).compress_tokens([1, 2], streams=2)
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM(), induction_lookup=1)


def test_drafter_continues_latest_match():
    d = Drafter(max_draft=4)
    for t in [1, 2, 3, 9, 1, 2, 3, 7, 5, 1, 2, 3]:
        d.append(t)
    assert d.draft(10) == [7, 5, 1, 2]


@pytest.mark.integration
def test_gpt2_induction_lookup_with_window():
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "gpt2", local_files_only=True, dtype=torch.float32
        ).eval()
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 weights not cached")
    codec = ArithmeticCoder(model, tok, window=96, keep=48, induction_lookup=8)
    text = "".join(f"[notice] worker {i * 37 % 101} started in slot {i % 7}\n" for i in range(25))
    assert codec.decompress(codec.compress(text)) == text


def test_closed_gate_reopens():
    d = Drafter(max_draft=4)
    for t in [1, 2, 3, 4]:
        d.append(t)
    d.tries[2] = d.tries[3] = d.tries[4] = 20  # history of bad guesses: gates closed
    for t in [1, 2, 3]:
        d.append(t)
    drafted = []
    for _ in range(Drafter.PROBE):
        drafted.append(d.draft(4))
    assert drafted[:-1] == [[]] * (Drafter.PROBE - 1) and drafted[-1] == [4, 1, 2, 3]
    for _ in range(Drafter.DECAY):
        d.record(True)
    assert d.tries[d.last_order] < Drafter.DECAY


def test_prealloc_cache_semantics():
    from ilogs.cpu._cache import PreallocLayer

    layer = PreallocLayer()
    k = torch.arange(2 * 3 * 5 * 4, dtype=torch.float32).reshape(2, 3, 5, 4)
    keys, _ = layer.update(k, k + 1)
    assert torch.equal(keys, k) and layer.get_seq_length() == 5
    layer.crop(-2)
    keys, values = layer.update(k[..., :1, :] * 0, k[..., :1, :] * 0)
    assert layer.get_seq_length() == 4
    assert torch.equal(keys[..., :3, :], k[..., :3, :]) and keys[..., 3, :].abs().sum() == 0
    for _ in range(300):  # grow past the initial capacity
        layer.update(k[..., :1, :], k[..., :1, :])
    assert layer.get_seq_length() == 304 and torch.equal(layer.keys[..., :3, :], k[..., :3, :])
    layer.batch_select_indices(torch.tensor([1]))
    assert layer.keys.shape[0] == 1 and torch.equal(layer.keys[0, :, :3], k[1, :, :3])


@pytest.mark.integration
def test_prealloc_cache_matches_dynamic_bitwise():
    transformers = pytest.importorskip("transformers")
    from ilogs.cpu._cache import PreallocCache

    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "gpt2", local_files_only=True, dtype=torch.float32
        ).eval()
    except OSError:
        pytest.skip("gpt2 weights not cached")
    ids = list(range(100, 160))
    outs = []
    for cache in (transformers.DynamicCache(), PreallocCache()):
        with torch.inference_mode():
            model(torch.tensor([ids[:40]]), past_key_values=cache, use_cache=True)
            a = model(torch.tensor([ids[40:48]]), past_key_values=cache, use_cache=True).logits
            cache.crop(-5)
            b = model(torch.tensor([ids[43:50]]), past_key_values=cache, use_cache=True).logits
        outs.append((a, b))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])
