"""Metal kernels (mps_kernels.py) against the torch int64 versions in intops.py, on MPS.

    python xplat/test_mps_kernels.py
"""
import os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intops as O, mps_kernels as MK  # noqa: E402


def torch_normalize(x, t):
    saved, O._mk = O._mk, None
    try:
        return O.normalize(x, t, generic=True)
    finally:
        O._mk = saved


def test_normalize():
    g = torch.Generator().manual_seed(0)
    n = 0
    for d in (128, 1024, 2048, 3072):
        for t in (4079, 4072, 4067, 2 ** 14 - 1):
            for scale in (0, 1, 7, 18, 25, 31, 40):
                x = torch.randint(-(1 << scale) if scale else -1, (1 << scale) if scale else 2, (37, d), generator=g, dtype=torch.int64)
                x[0] = 0                                   # zero row
                x[1, :] = 0; x[1, 5] = -(1 << scale)       # one large entry
                x[2] = (1 << scale)                        # all equal
                xm = x.to("mps")
                a = MK.normalize(xm, t)
                b = torch_normalize(xm, t)
                for u, v, name in zip(a, b, ("X", "s", "s0")):
                    assert torch.equal(u.cpu(), v.cpu()), (d, t, scale, name)
                n += x.shape[0]
    x = torch.randint(-(1 << 20), 1 << 20, (3, 5, 16, 128), generator=g).to("mps")  # 4-d, like q/k heads
    for u, v in zip(MK.normalize(x, 2 ** 14 - 1), torch_normalize(x, 2 ** 14 - 1)):
        assert torch.equal(u.cpu(), v.cpu())
    print(f"ok normalize: {n} rows equal (X, s, s0)")


def test_idiv():
    g = torch.Generator().manual_seed(1)
    n = 1 << 18
    a = torch.randint(0, 1 << 62, (n,), generator=g)
    a[:1000] = torch.arange(1000)
    for hi in (2, 1 << 15, 1 << 31, 1 << 44, 1 << 62):
        b = torch.randint(1, hi, (n,), generator=g)
        q = MK.idiv(a.to("mps"), b.to("mps")).cpu()
        assert torch.equal(q, torch.div(a, b, rounding_mode="floor")), hi
    q = MK.idiv(a[:64, None].to("mps"), b[None, :8].to("mps")).cpu()   # broadcast
    assert torch.equal(q, torch.div(a[:64, None], b[None, :8], rounding_mode="floor"))
    print(f"ok idiv: {5 * n} quotients equal")


def bench():
    x = torch.randint(-(1 << 24), 1 << 24, (64, 1024), dtype=torch.int64, device="mps")
    for name, f in (("metal", lambda: MK.normalize(x, 4079)), ("torch", lambda: torch_normalize(x, 4079))):
        f(); torch.mps.synchronize(); t0 = time.time()
        for _ in range(50):
            f()
        torch.mps.synchronize()
        print(f"{name} normalize [64, 1024]: {(time.time() - t0) / 50 * 1000:.2f} ms")


if __name__ == "__main__":
    test_normalize()
    test_idiv()
    bench()
