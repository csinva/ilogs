"""ilogs/finetune/intv2_ref.py: primitives, and its attention against ilogs-main's int64 reference (engine_int_attn.iattn_ref). CPU."""
import math

import pytest
import torch


def test_primitives():
    from ilogs.finetune import intv2_ref as R
    g = torch.Generator().manual_seed(0)
    n = torch.randint(0, 1 << 46, (2000,), generator=g) >> torch.randint(0, 46, (2000,), generator=g)
    assert R.isqrt(n).tolist() == [math.isqrt(int(v)) for v in n.tolist()]
    assert R.bitlen(torch.tensor([0, 1, 2, 255, 256, 1 << 40])).tolist() == [0, 1, 2, 8, 9, 41]
    p = torch.tensor([-7, -1, 0, 1, 7, 1000])
    assert R.requant(p, torch.tensor(2)).tolist() == [-2, 0, 0, 0, 2, 250] and R.requant(p, torch.tensor(-3)).tolist() == (p * 8).tolist()
    assert R.requant(p, torch.tensor(0)).tolist() == p.tolist()
    u = torch.tensor([[-1000, 3, 500, 0, 1000], [1, -1, 0, 0, 0]])
    X, M = R.req8(u)
    assert X.tolist() == [[-127, 0, 64, 0, 127], [127, -127, 0, 0, 0]] and M.tolist() == [[1000], [1]]
    assert [t.tolist() for t in R.rowscale(torch.tensor([5, 70000, 1 << 20]))] == [[5, 35000, 32768], [0, 1, 5]]
    x = torch.randint(-(1 << 30), 1 << 30, (8, 128), generator=g)
    X = R.l2n(x, R.TQ)
    assert int((X * X).sum(-1).max()) < 1 << 30 and int((X * X).sum(-1).min()) > (R.TQ - 16) ** 2
    m, sh = R.mult(torch.tensor([0.0055, 3.0, 1e-9], dtype=torch.float64))
    assert torch.allclose(m.double() * 2.0 ** -sh.double(), torch.tensor([0.0055, 3.0, 1e-9], dtype=torch.float64), rtol=1e-4) and int(m.max()) <= 1 << 15


@pytest.mark.parametrize("win", [None, (24, 4)])
def test_attention_equals_engine_reference(win):
    EA = pytest.importorskip("ilogs.engine_int_attn")
    from ilogs.finetune import intv2_ref as R
    g = torch.Generator().manual_seed(1)
    T, SH = 70, 5
    Q = torch.randint(-R.QMAX, R.QMAX + 1, (T, R.H, R.HD), generator=g)
    K = torch.randint(-127, 128, (T, R.HK, R.HD), generator=g)
    V = torch.randint(-127, 128, (T, R.HK, R.HD), generator=g)
    Q[5:9] = Q[5:9] // 64      # flat rows: many keys with weight
    m = object.__new__(R.IntV2)
    o = R.IntV2.attention(m, Q, K, V, SH, win, chunk=32).view(T, R.H, R.HD)
    ref = EA.iattn_ref((Q >> 7).to(torch.int8), (Q & 127).to(torch.int8), K[None].to(torch.int8), V[None].to(torch.int8), 0, list(range(T)), None, SH, R.OSH,
                       R.H // R.HK, W=win[0] if win else 0, nsink=win[1] if win else 4, poly=R.POLY)
    assert torch.equal(o, ref)
    assert int(o.abs().max()) <= 127 << R.OSH
