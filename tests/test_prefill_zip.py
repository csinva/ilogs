"""Parallel-forward zip on CPU (parallel_zip=True, ilogs/cpu/prefill.py): one forward per context window must give exactly the
bytes of the sequential encoder on the same patched model, and round-trip through the ordinary sequential decoder."""

from pathlib import Path
import pytest
import torch

from ilogs import ArithmeticCoder


def _load(repo):
    transformers = pytest.importorskip("transformers")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(repo, local_files_only=True, dtype=torch.float32).eval()
        return model, transformers.AutoTokenizer.from_pretrained(repo, local_files_only=True)
    except OSError:
        pytest.skip(f"{repo} weights not cached")


TEXT = open(str(Path(__file__).resolve().parent / "fixtures" / "OpenSSH_2k.log"), encoding="utf-8", errors="ignore").read()[:2500]


@pytest.mark.integration
@pytest.mark.parametrize("repo", ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M"])
@pytest.mark.parametrize("kw", [dict(window=160, keep=64), dict(window=160, keep=64, match=True), dict(window=160, keep=64, sink=4),
                                dict(window=160, keep=64, sink=4, match=True), dict()])
def test_parallel_zip_equals_sequential_and_round_trips(repo, kw):
    model, tok = _load(repo)
    coder = ArithmeticCoder(model, tok, parallel_zip=True, **kw)
    tokens = tok.encode(TEXT, add_special_tokens=False)[:700]
    data = coder.compress_tokens(tokens)
    assert data == coder.to_bytes(coder.encode_batch([tokens]))  # same bits as the sequential encoder
    assert coder.decompress_tokens(data) == tokens
    assert coder.decompress_tokens(coder.compress_tokens([])) == []


@pytest.mark.integration
def test_unpatched_decoder_refuses():
    model, tok = _load("openai-community/gpt2")
    data = ArithmeticCoder(model, tok, parallel_zip=True).compress("abc def")
    plain, _ = _load("openai-community/gpt2")
    with pytest.raises(ValueError):
        ArithmeticCoder(plain, tok).decompress(data)
