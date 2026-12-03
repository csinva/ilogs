import random

import pytest
import torch
from support import ByteTokenizer, TinyLM

from logpile import ArithmeticCoder


def test_window_rebuilds_and_round_trips():
    torch.set_num_threads(1)
    model = TinyLM()
    codec = ArithmeticCoder(model, window=8, keep=4)
    tokens = [random.Random(1).randrange(256) for _ in range(30)]
    code = codec.encode_tokens(tokens)
    assert (1, 3) in model.shapes  # prefill of keep - 1 tokens
    assert codec.decode_tokens(code) == tokens
    seqs = [tokens, tokens[:20], tokens[:5]]
    assert codec.decode_batch(codec.encode_batch(seqs)) == seqs


def test_no_window_for_short_inputs_keeps_format():
    tokens = [3, 1, 4, 1, 5]
    plain = ArithmeticCoder(TinyLM()).encode_tokens(tokens)
    windowed = ArithmeticCoder(TinyLM(), window=8, keep=4).encode_tokens(tokens)
    assert plain == windowed


@pytest.mark.parametrize("streams", [1, 2, 7, 100])
def test_container_round_trip(streams):
    codec = ArithmeticCoder(TinyLM(), ByteTokenizer(), window=16, keep=8)
    text = "log line 1: ok\nlog line 2: error code=42\n" * 3
    data = codec.compress(text, streams=streams)
    assert codec.decompress(data) == text
    assert codec.decompress(codec.compress("", streams=streams)) == ""
    with pytest.raises(ValueError):
        ArithmeticCoder(TinyLM(), ByteTokenizer(), window=32, keep=8).decompress(data)
    with pytest.raises(ValueError):
        codec.decompress(data + b"x")


@pytest.mark.integration
def test_gpt2_beyond_context():
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            "gpt2", local_files_only=True, dtype=torch.float32
        ).eval()
        tok = transformers.AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        pytest.skip("gpt2 weights not cached")
    codec = ArithmeticCoder(model, tok, window=64, keep=32)
    text = "".join(f"[notice] worker {i} started in slot {i % 7}\n" for i in range(12))
    for streams in (1, 3):
        assert codec.decompress(codec.compress(text, streams)) == text


def test_match_model_round_trips_and_helps_repetition():
    rng = random.Random(7)
    block = [rng.randrange(1, 256) for _ in range(40)]
    tokens = block * 6
    plain = ArithmeticCoder(TinyLM(), window=32, keep=16)
    match = ArithmeticCoder(TinyLM(), window=32, keep=16, match=True)
    code = match.encode_tokens(tokens)
    assert match.decode_tokens(code) == tokens
    assert code.bits < plain.encode_tokens(tokens).bits / 2
    seqs = [tokens, tokens[:50], []]
    assert match.decode_batch(match.encode_batch(seqs)) == seqs
    with pytest.raises(ValueError):
        plain.decode_tokens(code)
