"""Shape-invariant forward (ilogs/cpu/invariant): full prefill logits == one-token decode logits, bitwise.

Kernel tests run anywhere with AVX-512. Model tests need the four models in the local Hugging Face cache (no downloads):
  env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 \
      .venv/bin/python -m pytest tests/test_invariant.py -v
ILOGS_INVARIANT_TOKENS sets the sequence length (default 256 tokens of data/sample_texts/Apache_2k.log).
"""
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ilogs.cpu.invariant import make_shape_invariant
from ilogs.cpu.invariant import ops

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]
THREADS = (1, 4)
N_TOKENS = int(os.environ.get("ILOGS_INVARIANT_TOKENS", "256"))


@pytest.fixture(autouse=True)
def _restore_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


# ---------------------------------------------------------------- kernels


@pytest.mark.parametrize("threads", (1, 4, 8))
@pytest.mark.parametrize("K,N", [(1024, 3072), (768, 2304), (576, 49152), (3584, 1024), (100, 250)])
def test_gemm_rows_match_any_m(threads, K, N):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    W, b, X = torch.randn(N, K), torch.randn(N), torch.randn(203, K)
    P, _, _ = ops.pack(W)
    full = ops.gemm(X, P, N, b)
    for m in (1, 2, 7, 8, 9, 16, 17, 100):
        assert torch.equal(ops.gemm(X[:m], P, N, b), full[:m])
    for i in (0, 5, 101, 202):
        assert torch.equal(ops.gemm(X[i : i + 1], P, N, b)[0], full[i])
    assert (full - F.linear(X, W, b)).abs().max() < 1e-3
    torch.set_num_threads(1)
    assert torch.equal(ops.gemm(X, P, N, b), full)
    assert torch.equal(ops.gemm(X[3:4], P, N, b)[0], full[3])


@pytest.mark.parametrize("threads", (1, 4, 8))
@pytest.mark.parametrize("H,Hkv,d", [(8, 2, 256), (16, 8, 128), (9, 3, 64), (12, 12, 64), (4, 2, 80)])
@pytest.mark.parametrize("window", (0, 700))
def test_attention_rows_match_decode(threads, H, Hkv, d, window):
    torch.manual_seed(0)
    L = 1300  # > 2 softmax segments of 512 keys
    q, k, v = torch.randn(1, H, L, d), torch.randn(1, Hkv, L, d), torch.randn(1, Hkv, L, d)
    torch.set_num_threads(1)
    ref = ops.attention(q, k, v, d**-0.5, window)
    torch.set_num_threads(threads)
    full = ops.attention(q, k, v, d**-0.5, window)
    assert torch.equal(full, ref)
    for i in (0, 1, 15, 16, 511, 512, 513, 1023, 1024, 1299):  # decode steps, and a 3-row chunk
        assert torch.equal(ops.attention(q[:, :, i : i + 1], k[:, :, : i + 1], v[:, :, : i + 1], d**-0.5, window)[0, 0],
                           full[0, i])
        if i >= 2:
            assert torch.equal(ops.attention(q[:, :, i - 2 : i + 1], k[:, :, : i + 1], v[:, :, : i + 1], d**-0.5,
                                             window)[0], full[0, i - 2 : i + 1])
    rep = H // Hkv
    mask = torch.ones(L, L, dtype=torch.bool).tril()
    if window:
        mask &= ~torch.ones(L, L, dtype=torch.bool).tril(-window)
    sdpa = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=mask,
                                          scale=d**-0.5)
    assert (sdpa.transpose(1, 2) - full).abs().max() < 1e-5


@pytest.mark.parametrize("kind,ref", [("silu", F.silu), ("sigmoid", torch.sigmoid), ("softplus", F.softplus),
                                      ("exp", torch.exp), ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh"))])
def test_activations_lanewise_and_close(kind, ref):
    torch.manual_seed(0)
    x = torch.randn(1000, 129) * 6
    full = ops.act(x, kind)
    for i in (0, 3, 999):
        assert torch.equal(ops.act(x[i : i + 1], kind)[0], full[i])
    assert torch.allclose(full, ref(x), rtol=1e-5, atol=1e-6)


def test_norms_close_to_torch():
    torch.manual_seed(0)
    x, w, b, g = torch.randn(300, 1024), torch.randn(1024), torch.randn(1024), torch.randn(300, 1024)
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(ops.norm(x, w, eps=1e-6), rms * w, rtol=1e-5, atol=1e-5)
    assert torch.allclose(ops.norm(x, w, eps=1e-6, add_one=True), rms * (1 + w), rtol=1e-5, atol=1e-5)
    assert torch.allclose(ops.norm(x, w, eps=1e-6, gate=g), rms * w * F.silu(g), rtol=1e-5, atol=1e-5)
    assert torch.allclose(ops.norm(x, w, b, 1e-5, layer=True), F.layer_norm(x, (1024,), w, b, 1e-5), rtol=1e-5, atol=1e-5)
    assert torch.equal(ops.norm(x[7:8], w, eps=1e-6), ops.norm(x, w, eps=1e-6)[7:8])


# ---------------------------------------------------------------- models


def _load(repo):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(repo, local_files_only=True, dtype=torch.float32).eval()
    except OSError:
        pytest.skip(f"{repo} is not in the local Hugging Face cache (set HF_HOME)")
    ids = tok(open(str(Path(__file__).resolve().parent / "fixtures" / "Apache_2k.log")).read())["input_ids"][:N_TOKENS]
    return model, ids


def _prefill(model, ids):
    return model(input_ids=torch.tensor([ids]), use_cache=True).logits[0]


def _decode(model, ids):
    cache, rows = None, []
    for t in ids:
        out = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
        cache = out.past_key_values
        rows.append(out.logits[0, -1])
    return torch.stack(rows)


@pytest.mark.integration
@pytest.mark.parametrize("repo", MODELS)
def test_prefill_equals_decode_bitwise(repo):
    model, ids = _load(repo)
    with torch.inference_mode():
        torch.set_num_threads(4)
        stock = _prefill(model, ids)
        make_shape_invariant(model)
        runs = {}
        for th in THREADS:
            torch.set_num_threads(th)
            runs[f"prefill@{th}"] = _prefill(model, ids)
            runs[f"decode@{th}"] = _decode(model, ids)
    ref = runs["prefill@4"]
    for name, logits in runs.items():
        bad = int((logits != ref).any(-1).sum())
        assert bad == 0, f"{repo} {name}: {bad}/{len(ids)} rows differ from prefill@4, max {(logits - ref).abs().max():.3g}"
    # Patched model stays close to stock torch (it is a re-ordering of the same arithmetic).
    tgt = torch.tensor(ids[1:])
    nll_stock = F.cross_entropy(stock[:-1], tgt).item()
    nll_inv = F.cross_entropy(ref[:-1], tgt).item()
    assert abs(nll_stock - nll_inv) < 1e-3, (nll_stock, nll_inv)
    assert (stock - ref).abs().max() < 0.05
