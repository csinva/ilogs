"""Zip-side fused CDF bounds (ILOGS_ZIP_FCDF=1, engine_coder._zip_bounds): the same (lo, hi) integers as
engine_intv2_coder.bounds_fused on the head's int32 logits, without its torch ops (block prefix cat / cumsum, quantization,
gathers, _q, _pk_empty: about 45 small launches per 2048-row chunk). Per chunk: the head (_ihead8 with tile maxima), the row
max from the tile maxima, engine_intv2_coder._iblk (512-column block sums) and gate_fused._bnd (one program per row: block
prefix, (k, Cs) quantization, the token's packed index, its in-block prefix and count, (lo, hi), empty interval of an absent id).
A uint16 tile-relative variant (ILOGS_LG16's head) was slower: its block sums gather the tile maxima (jobs 2678862, 2678882)."""
import torch
import triton


class ZipCDF:
    """Per zip archive (after set_pack): buffers for chunks of up to R rows; bounds(h, tokens) -> (lo, hi) int64 views."""

    def __init__(self, eng, R, dev="cuda"):
        from ilogs.engine import intv2_coder as C2
        self.C2, self.e, self.R = C2, eng, int(R)
        self.P = int(eng.VL)
        self.nb = -(-self.P // C2.BLOCK)
        self.NT = int(eng.exp_cdf32.numel())
        i64 = dict(dtype=torch.int64, device=dev)
        self.pb = torch.empty(R, self.nb, **i64)
        self.pc = torch.empty(R, self.nb + 1, **i64)
        self.kq, self.cs, self.lo, self.hi = (torch.empty(R, **i64) for _ in range(4))
        self.lg = torch.empty(R, self.P, dtype=torch.int32, device=dev)
        pk = getattr(eng, "pk", None)
        self.pk = pk
        self.okt = pk["ok"].to(torch.int8) if pk is not None else None
        self.Bq = C2.TOTAL - 2 * self.P

    def bounds(self, h, t):
        from ilogs.engine.gate_fused import _bnd
        C2, e, R = self.C2, self.e, h.shape[0]
        lg, tm = e.head_logits(h, out=self.lg[:R], tmax=True)
        mx = tm.amax(-1).contiguous()  # = lg.amax(-1) (bounds_fused's _prefix takes it from the tile maxima too)
        C2._iblk[(R, self.nb)](lg, mx, e.exp_cdf32, self.pb, self.P, self.NT, lg.stride(0), self.nb, BLK=C2.BLOCK, FMT=0)
        pk = self.pk
        t = t.contiguous()
        _bnd[(R,)](lg, mx, e.exp_cdf32, self.pb, t, pk["inv"] if pk else t, self.okt if pk else t, self.pc, self.kq, self.cs, self.lo,
                   self.hi, self.P, self.NT, lg.stride(0), self.nb, pk["inv"].numel() if pk else 1, pk["ok"].numel() if pk else 1,
                   self.Bq, PACK=pk is not None, BLK=C2.BLOCK, NBP=triton.next_power_of_2(self.nb), FMT=0)
        return self.lo[:R], self.hi[:R]
