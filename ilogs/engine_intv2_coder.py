"""ilogs-int-v2 as the model of EngineCoder (v11 candidate): IntV2Engine has the Qwen3Engine interface EngineCoder uses
(forward over (token, slot, position) rows in tiles, logits, V, G, NKV, nsink, qdec, qzip, windows) on the integer kernels of
ilogs/engine_intv2_fused.py, with ring caches for the windowed layers; install(vc) swaps the coder's bounds and unzip search
for the int-v2 CDF (intv2_ref.IntV2.bounds: table weights exp_cdf[min(max - l, 17407)], total 2^30, at least 2 per token),
so zip, unzip, dedup, framing and the GPU range decoder of EngineCoder run unchanged on integer logits.
The CDF search follows vllm_coder._decode_rows_block (block sums of 512, then one block) with int64 sums.
"""
import torch

from .engine import ring_sizes, layer_windows
from .engine_intv2_fused import IntV2Fast, head_init, head_logits
from .finetune.intv2_ref import bitlen, TOTAL

BLOCK = 512
_ENG = [None]


class IntV2Engine(IntV2Fast):
    def __init__(self, int_path, slots, max_len, cfg, windows=None, ring_rows=0):
        win, nsink = layer_windows(cfg, windows, 4)
        rings = ring_sizes(win, int(ring_rows), max_len)
        super().__init__(int_path, slots, max_len, qt=16, ring=rings)
        assert [w[0] if w else 0 for w in self.win] == list(win), (self.win, win)
        self.windows, self.nsink = list(win), int(nsink)
        self.G, self.NKV, self.V = 2, 8, self.head_w.shape[0]
        self.qdec, self.qzip = 8, 16
        self.embed = None
        self.exp_cdf32 = self.exp_cdf.to(torch.int32).contiguous()
        head_init(self)
        self._lg = {}
        self.last = None
        _ENG[0] = self

    def forward(self, tokens, slots, pos, tiles, qt=8):
        return self.forward_rows(tokens.long(), slots.long(), pos.long(), tiles, qt)

    def logits(self, h, out=None):
        R = h.shape[0]
        buf = self._lg.get(R)
        if buf is None:
            buf = self._lg[R] = torch.empty(R, self.V, dtype=torch.int32, device=h.device)
        self.last = head_logits(self, h, out=buf)
        return self.last


def _weights(lg):
    e = _ENG[0]
    d = (lg.amax(-1, keepdim=True) - lg).clamp(max=e.exp_cdf.shape[0] - 1)
    return e.exp_cdf32[d.long()]


def _quant(C):
    k = (bitlen(C) - 32).clamp(min=0)
    return k, C >> k, TOTAL - 2 * _ENG[0].V


def _q(Pm1, j, k, Cs, Bq):
    return torch.where(j <= 0, torch.zeros_like(Pm1), ((Pm1 >> k) * Bq) // Cs + 2 * j)


def bounds_int(lg, tokens, rows=256):
    """(lo, hi) of tokens in the int-v2 CDF of int32 logits rows (as intv2_ref.IntV2.bounds)."""
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    los, his = [], []
    for a in range(0, lg.shape[0], rows):
        c = _weights(lg[a:a + rows]).long()
        P = torch.cumsum(c, -1)
        k, Cs, Bq = _quant(P[:, -1:])
        t = tokens[a:a + rows].long()[:, None]
        los.append(_q(P.gather(1, (t - 1).clamp(min=0)), t, k, Cs, Bq)[:, 0])
        his.append(_q(P.gather(1, t), t + 1, k, Cs, Bq)[:, 0])
    return torch.cat(los), torch.cat(his)


def decode_int(lg, width, position):
    """(token, lo, hi) per row: the token whose interval holds the range decoder's position (range.c's search)."""
    if lg.dtype != torch.int32:
        lg = _ENG[0].last
    V = lg.shape[1]
    c = _weights(lg)
    rows = c.shape[0]
    nb = -(-V // BLOCK)
    cp = torch.nn.functional.pad(c, (0, nb * BLOCK - V)).view(rows, nb, BLOCK)
    Pb = torch.cumsum(cp.sum(-1, dtype=torch.int64), -1)
    Pc = torch.cat([Pb.new_zeros(rows, 1), Pb], -1)
    k, Cs, Bq = _quant(Pc[:, -1:])
    w, p = width.double()[:, None], position.double()[:, None]
    sc = lambda b: torch.floor(b.double() / float(TOTAL) * w)  # noqa: E731
    jc = (torch.arange(nb, device=c.device) * BLOCK).expand(rows, -1)
    kb = (sc(_q(Pc[:, :-1], jc, k, Cs, Bq)) <= p).sum(-1, keepdim=True) - 1
    base = Pc.gather(1, kb)
    blk = cp.gather(1, kb[:, :, None].expand(-1, 1, BLOCK))[:, 0].long()
    inner = torch.cumsum(blk, -1)
    jf = kb * BLOCK + torch.arange(BLOCK, device=c.device)
    Pf = base + torch.cat([inner.new_zeros(rows, 1), inner[:, :-1]], -1)
    ok = (jf < V) & (sc(_q(Pf, jf.clamp(max=V), k, Cs, Bq)) <= p)
    off = ok.sum(-1, keepdim=True) - 1
    tok = (kb * BLOCK + off)[:, 0]
    return tok, _q(Pf.gather(1, off), tok[:, None], k, Cs, Bq)[:, 0], _q(base + inner.gather(1, off), tok[:, None] + 1, k, Cs, Bq)[:, 0]


def install(vc):
    vc.bounds_rows_block = bounds_int
    vc.decode_rows_block = decode_int
