"""The gpu-int CDF profile and the zip / unzip streams of logpile/vllm_coder.py, on CPU tensors (no vLLM needed).
The GPU end-to-end round trip runs in data/benchmarks/vllm_zip.py."""

import torch

from logpile.vllm_coder import TOTAL, _UnzipStream, _ZipStream, bounds_rows, cdf_rows, decode_rows, search


def logits(rows, vocab=3000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, vocab, generator=g) * 4
    x[:, 7] += 12  # peaked rows, as on logs
    x[::3, 11] = -1e4  # a token far below the rest
    return x


def test_cdf_is_valid_and_row_invariant():
    x = logits(9)
    cdf = cdf_rows(x)
    assert cdf.shape == (9, 3001) and (cdf[:, 0] == 0).all() and (cdf[:, -1] == TOTAL).all()
    assert (cdf.diff(dim=-1) >= 2).all()
    for r in range(9):
        assert torch.equal(cdf_rows(x[r:r + 1])[0], cdf[r])
    assert torch.equal(cdf_rows(x[2:7]), cdf[2:7])


def test_round_trip_through_streams():
    x = logits(300, seed=1)
    tokens = torch.multinomial(x.softmax(-1), 1, generator=torch.Generator().manual_seed(2))[:, 0].tolist()
    tokens[5] = 11  # an extremely unlikely token
    z = _ZipStream(tokens)
    for a, b in ((0, 1), (1, 40), (40, 41), (41, 300)):  # prefill chunks of any size
        z.rows(a, x[a:b])
    data, padding = z.encoder.finish()
    u = _UnzipStream(data, padding, len(tokens))
    for r in range(len(tokens)):
        cdf = cdf_rows(x[r:r + 1])
        w = torch.tensor([u.decoder.window()], dtype=torch.float64)
        t = search(cdf, w[:, 0], w[:, 1])
        u.step(int(t), int(cdf[0, t]), int(cdf[0, t + 1]))
    assert u.tokens == tokens


def test_fast_paths_match_the_full_cdf():
    """bounds_rows / decode_rows (used by the zip hook and the unzip processor) give exactly the full CDF's values, so the
    format is unchanged: every token, including the first, last and extremely unlikely ones, and searches at real
    decoder windows plus the edges of the interval."""
    for vocab, seed in ((3000, 3), (151936, 4)):
        x = logits(40, vocab, seed)
        x[1] = 0.0  # all ties
        cdf = cdf_rows(x)
        t = torch.randint(0, vocab, (40,), generator=torch.Generator().manual_seed(seed))
        t[:4] = torch.tensor([0, vocab - 1, 11, 7])
        lo, hi = bounds_rows(x, t)
        assert torch.equal(lo, cdf.gather(1, t[:, None])[:, 0]) and torch.equal(hi, cdf.gather(1, t[:, None] + 1)[:, 0])
        g = torch.Generator().manual_seed(seed + 10)
        width = torch.randint(1 << 30, (1 << 32) - 1, (40,), generator=g).double()
        for position in (torch.zeros(40), width - 1, torch.floor(torch.rand(40, generator=g, dtype=torch.float64) * width),
                         torch.floor(cdf.gather(1, t[:, None])[:, 0].double() / TOTAL * width)):  # exactly on a bound
            ref = search(cdf, width, position)
            tok, a, b = decode_rows(x, width, position)
            assert torch.equal(tok, ref)
            assert torch.equal(a, cdf.gather(1, ref[:, None])[:, 0]) and torch.equal(b, cdf.gather(1, ref[:, None] + 1)[:, 0])
