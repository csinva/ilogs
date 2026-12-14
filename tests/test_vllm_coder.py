"""The gpu-int CDF profile and the zip / unzip streams of ilogs/engine/vllm_coder.py, on CPU tensors (no vLLM needed).
The GPU end-to-end round trip runs in data/benchmarks/vllm_zip.py."""

from pathlib import Path

import torch

from ilogs.engine.vllm_coder import TOTAL, _UnzipStream, _ZipStream, bounds_rows, cdf_rows, decode_rows, search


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


def test_v2_block_paths_match_the_cumsum_paths():
    """ZN2: bounds and the decode search from block sums equal the int64 cumsum versions bit for bit (any vocabulary size,
    tokens at block edges and at both ends, peaked and flat rows, float16 logits)."""
    from ilogs.engine.vllm_coder import bounds_rows_block, decode_rows_block
    for vocab, seed, scale in ((3000, 3, 4.0), (151936, 4, 20.0), (1025, 5, 0.01), (151936, 6, 1.0)):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(24, vocab, generator=g) * scale
        x[:4, :5] += 60
        if seed == 6:
            x = x.half()
        t = torch.randint(0, vocab, (24,), generator=g)
        t[:6] = torch.tensor([0, vocab - 1, 511, 512, vocab - 2, 1])
        a, b = bounds_rows(x, t), bounds_rows_block(x, t)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        w = torch.randint(1 << 30, 1 << 32, (24,), generator=g).double()
        p = torch.floor(torch.rand(24, generator=g, dtype=torch.float64) * w)
        p[0], p[1] = 0, w[1] - 1
        for u, v in zip(decode_rows(x, w, p), decode_rows_block(x, w, p)):
            assert torch.equal(u, v)


def test_v2_c_drafter_and_simulator():
    """The C drafter proposes the continuation of the longest earlier match (as _NgramDrafter); simulate counts rounds."""
    import numpy as np
    from ilogs import _native
    from ilogs.engine.vllm_coder import _CDrafter, _NgramDrafter

    class S:
        def __init__(self, tokens):
            self.tokens = tokens
    a = S([1, 2, 3, 4, 5, 6, 7, 8, 9])
    b = S([2, 3, 4])
    d = _CDrafter(4, pad=99)
    out, n = d.step([a, b])
    assert n.tolist() == [0, 4] and out[1].tolist() == [5, 6, 7, 8] and out[0].tolist() == [99] * 4  # b's suffix "2 3 4" matches a; a has no earlier match
    orders = np.array(_NgramDrafter.ORDERS, dtype=np.int32)
    toks = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3], dtype=np.int32)
    r, m = np.zeros(1, np.int32), np.zeros(len(toks), np.uint8)
    steps = _native.simulate(toks, np.array([0, len(toks)], np.int64), 8, orders, r, m)
    assert steps == r[0] and r[0] < len(toks) and m.sum() == r[0] and m[0] == 1


def test_v2_block_paths_in_chunks():
    """More rows than one chunk: the chunked block paths still equal the cumsum paths."""
    from ilogs.engine import vllm_coder as vc
    g = torch.Generator().manual_seed(7)
    x = torch.randn(vc._CHUNK * 2 + 5, 2000, generator=g) * 6
    t = torch.randint(0, 2000, (len(x),), generator=g)
    a, b = bounds_rows(x, t), vc.bounds_rows_block(x, t)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    w = torch.randint(1 << 30, 1 << 32, (len(x),), generator=g).double()
    p = torch.floor(torch.rand(len(x), generator=g, dtype=torch.float64) * w)
    for u, v in zip(decode_rows(x, w, p), vc.decode_rows_block(x, w, p)):
        assert torch.equal(u, v)


def test_v3_fast_cuts_match_the_real_bisection():
    """fast-cuts: the integer-threshold search gives the same eq-rounds cuts as bisecting a real threshold 40 times."""
    import numpy as np
    from ilogs.engine.vllm_coder import _n3_greedy_search

    def old(cs, lens, segment, target):
        def greedy(tau):
            out = []
            for c, n in zip(cs, lens):
                b = [0]
                while b[-1] < n:
                    a = b[-1]
                    e = int(np.searchsorted(c, c[a] + tau, "right")) - 1
                    b.append(max(a + 1, min(e, a + segment, n)))
                out.append(b)
            return out
        lo, hi = 0.0, float(max(c[-1] for c in cs) + 1)
        for _ in range(40):
            mid = (lo + hi) / 2
            if sum(len(b) - 1 for b in greedy(mid)) <= target:
                hi = mid
            else:
                lo = mid
        return greedy(hi)

    rng = np.random.default_rng(1)
    for seg, n_in, size in ((64, 4, 3000), (256, 3, 5000), (1024, 2, 9000)):
        lens = [int(size * rng.uniform(0.7, 1.3)) for _ in range(n_in)]
        cs = [np.concatenate([[0], np.cumsum((rng.random(n) < rng.uniform(0.1, 0.9)).astype(np.int64))]) for n in lens]
        for extra in (0.1, 0.25, 0.5):
            target = round(sum(-(-n // seg) for n in lens) * (1 + extra))
            assert _n3_greedy_search(cs, lens, seg, target) == old(cs, lens, seg, target)


def test_v3_gpu_range_matches_the_c_decoder():
    """gpu-range: windows identical to the C range decoder at every step, error flag on a wrong interval (GPU only)."""
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU (data/benchmarks/gpu_range_check.py runs it in the vLLM container)")
    import importlib.util
    spec = importlib.util.spec_from_file_location("grc", Path(__file__).resolve().parents[1] / "research/compress_v1/data/benchmarks/gpu_range_check.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.run(streams=60) is None
