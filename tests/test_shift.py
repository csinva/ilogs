"""Cache shift (ArithmeticCoder(..., shift=True)): when the window fills, the kept keys are rotated back to their new positions
instead of re-prefilling the kept tokens. Checks the rotation against a fresh prefill (layer 0, whose keys depend only on token
and position), the losslessness of one-forward zip and of the sequential coder, and the format flag."""

from pathlib import Path
import pytest
import torch

from ilogs import ArithmeticCoder
from ilogs.cpu._cache import PreallocCache

TEXT = open(str(Path(__file__).resolve().parent / "fixtures" / "OpenSSH_2k.log"), encoding="utf-8", errors="ignore").read()[:2500]


def _load(repo):
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(repo, local_files_only=True, dtype=torch.float32).eval()
        return model, transformers.AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} weights not cached")


@pytest.mark.integration
@pytest.mark.parametrize("sink", [0, 4])
def test_shifted_layer0_keys_match_a_fresh_prefill(sink):
    model, tok = _load("HuggingFaceTB/SmolLM2-135M")
    coder = ArithmeticCoder(model, tok, window=160, keep=64, sink=sink, shift=True)
    ids = [coder.bos] + tok.encode(TEXT, add_special_tokens=False)[:159]
    with torch.inference_mode():
        cache = model(input_ids=torch.tensor([ids]), past_key_values=PreallocCache(), use_cache=True).past_key_values
        (kept,), cache = coder._slide([ids], cache)
        fresh = model(input_ids=torch.tensor([kept]), past_key_values=PreallocCache(), use_cache=True).past_key_values
    assert len(kept) == 63 and cache.get_seq_length() == 63
    k, f = cache.layers[0].keys, fresh.layers[0].keys
    assert torch.allclose(k, f, atol=1e-4, rtol=1e-4), (k - f).abs().max()
    assert torch.equal(cache.layers[0].values, fresh.layers[0].values) or torch.allclose(cache.layers[0].values, fresh.layers[0].values, atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("kw", [dict(), dict(sink=4), dict(sink=4, match=True), dict(parallel_zip=False)])
def test_shift_round_trips_and_one_forward_zip_matches_sequential(kw):
    model, tok = _load("HuggingFaceTB/SmolLM2-135M")
    kw = dict(dict(parallel_zip=True), **kw)
    coder = ArithmeticCoder(model, tok, window=160, keep=64, shift=True, **kw)
    tokens = tok.encode(TEXT, add_special_tokens=False)[:700]
    data = coder.compress_tokens(tokens)
    if coder.parallel_zip:
        assert data == coder.to_bytes(coder.encode_batch([tokens]))  # same bits as the sequential encoder
    assert coder.decompress_tokens(data) == tokens
    assert coder.decompress_tokens(coder.compress_tokens([])) == []


@pytest.mark.integration
def test_shift_needs_rotary_positions_and_is_in_the_format():
    gpt2, tok2 = _load("openai-community/gpt2")
    with pytest.raises(ValueError):
        ArithmeticCoder(gpt2, tok2, window=160, keep=64, shift=True)
    model, tok = _load("HuggingFaceTB/SmolLM2-135M")
    data = ArithmeticCoder(model, tok, window=160, keep=64, shift=True).compress(TEXT[:800])
    with pytest.raises(ValueError):
        ArithmeticCoder(model, tok, window=160, keep=64).decompress(data)
