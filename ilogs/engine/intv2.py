"""ilogs-int-v2 on CUDA kernels (v11, E5): the finetune session's exact int64 reference forward (ilogs/engine/intv2_ref.py)
with its matmuls replaced by the integer kernels: int8 GEMMs with the (rs, m, sh) requant epilogue (ilogs/engine/int_kernels.py)
and the two-pass integer attention with the cubic P (ilogs/engine/int_attn.py). The elementwise steps (norms, RoPE, SiLU,
int8 rounding of rows) stay int64 torch for now. Every value is an integer, so the result must equal the reference bit for
bit; data/benchmarks/intv2_check.py compares the per-layer residual hashes, logits and CDF bounds with the test vector.

    m = IntV2Cuda(path)                 # an ilogs-int-v2 model.safetensors
    x = m.forward(tokens[B, T])         # rows from position 0, as IntV2.forward
"""
import torch

from ilogs.engine.intv2_ref import IntV2, H, HK, HD, POLY, OSH, SAT, I64, req8, rowscale, sha
from ilogs.engine.int_kernels import igemm, requant
from ilogs.engine.int_attn import iattn

ZERO_TAB = torch.zeros(1, dtype=torch.int32)


class IntV2Cuda(IntV2):
    def __init__(self, path, qt=16):
        super().__init__(path, "cuda")
        from safetensors import safe_open
        self.qt = qt
        with safe_open(path, "pt", device="cuda") as f:
            for i, p in enumerate(self.layers):
                for k in ("qkv", "o", "gu", "down"):
                    n = f"l{i}.{k}"
                    p[k + "8"] = (f.get_tensor(n + ".w").contiguous(), f.get_tensor(n + ".m").to(torch.int32).contiguous(),
                                  f.get_tensor(n + ".sh").to(torch.int32).contiguous())
        self.tab = ZERO_TAB.cuda()

    def lin(self, p, k, X8, rs, rs0):
        """GEMM of rows X8 (int64 values in [-127, 127], [.., K]) -> int64 [.., N], as intv2_ref.Lin."""
        w, m, sh = p[k + "8"]
        sh_ = X8.shape
        a = X8.reshape(-1, sh_[-1]).to(torch.int8).contiguous()
        acc = igemm(a, w)
        y = requant(acc, rs.reshape(-1).to(torch.int32).contiguous(), rs0.reshape(-1).to(torch.int32).contiguous(), m, sh)
        return y.to(I64).view(*sh_[:-1], w.shape[0])

    def attn(self, q, k, v, SH, win):
        """q int64 [B, T, 16, 128] (|q| <= 16383), k, v int64 [B, T, 8, 128] in [-127, 127] -> int64 [B, T, 2048]."""
        B, T = q.shape[:2]
        qh = (q >> 7).to(torch.int8).reshape(B * T, H, HD).contiguous()
        ql = (q & 127).to(torch.int8).reshape(B * T, H, HD).contiguous()
        kc, vc = k.to(torch.int8).contiguous(), v.to(torch.int8).contiguous()
        ts, tr, tn, tp = [], [], [], []
        for b in range(B):
            for a in range(0, T, self.qt):
                ts.append(b); tr.append(b * T + a); tn.append(min(self.qt, T - a)); tp.append(a)
        tiles = torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device="cuda")
        W, ns = (win if win is not None else (0, 4))
        o = iattn(qh, ql, kc, vc, tiles, self.tab, SH, OSH, H // HK, self.qt, W=W, nsink=ns, poly=POLY)
        return o.to(I64).view(B, T, H * HD)

    @torch.no_grad()
    def forward(self, tokens, per_layer=None):
        B, T = tokens.shape
        x = self.emb[tokens.to(self.dev)].to(I64)
        for p, win in zip(self.layers, self.win):
            qkv = self.lin(p, "qkv", *self.norm8(x, p["G1"]))
            q = self.qk(qkv[..., :H * HD].view(B, T, H, HD), p["Gq"], p["mq"], p["shq"], 16383)
            k = self.qk(qkv[..., H * HD:(H + HK) * HD].view(B, T, HK, HD), p["Gk"], p["mk"], p["shk"], 127)
            v = qkv[..., (H + HK) * HD:].clamp(-127, 127).view(B, T, HK, HD)
            o = self.attn(q, k, v, p["SH"], win)
            A8, M = req8(o << p["ev"])
            x = (x + self.lin(p, "o", A8, *rowscale(M))).clamp(-SAT, SAT)
            g, u = self.lin(p, "gu", *self.norm8(x, p["G2"])).chunk(2, -1)
            D8, M = req8(self.silu_mul(g, u))
            x = (x + self.lin(p, "down", D8, *rowscale(M))).clamp(-SAT, SAT)
            if per_layer is not None:
                per_layer.append(sha(x))
        return x


class IntV2Step(IntV2Cuda):
    """A slot KV cache (int8 K and V per layer, [slots, max_len, 8, 128]) and a forward over rows (token, slot, position)
    in tiles of consecutive positions of one slot, as ilogs/engine.Qwen3Engine.forward: each row's k and v go to the cache
    first, then it attends to every earlier position of its slot. Same integers as IntV2.forward for any split of a row into
    calls (zip prefill, one-token unzip steps)."""

    def __init__(self, path, slots, max_len, qt=16, lens=None):
        super().__init__(path, qt)
        lens = lens or [max_len] * len(self.layers)
        self.kc = [torch.zeros(slots, n, HK, HD, dtype=torch.int8, device="cuda") for n in lens]
        self.vc = [torch.zeros(slots, n, HK, HD, dtype=torch.int8, device="cuda") for n in lens]

    def qk_rows(self, raw, G, m, sh, lim, pos):
        """As IntV2.qk for rows at positions pos: raw [M, heads, 128]."""
        X = (self._l2n(raw) * G + (1 << 13)) >> 14
        c, s = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        a, b = X[..., :HD // 2], X[..., HD // 2:]
        R = torch.cat([(a * c - b * s + (1 << 13)) >> 14, (b * c + a * s + (1 << 13)) >> 14], -1)
        from ilogs.engine.intv2_ref import requant as rq
        return rq(R * m, torch.tensor(sh, device=R.device)).clamp(-lim, lim)

    @staticmethod
    def _l2n(x):
        from ilogs.engine.intv2_ref import l2n, TQ
        return l2n(x, TQ)

    @torch.no_grad()
    def forward_rows(self, tokens, slots, pos, tiles, qt):
        M = tokens.shape[0]
        x = self.emb[tokens].to(I64)
        for i, (p, win) in enumerate(zip(self.layers, self.win)):
            qkv = self.lin(p, "qkv", *self.norm8(x, p["G1"]))
            q = self.qk_rows(qkv[:, :H * HD].view(M, H, HD), p["Gq"], p["mq"], p["shq"], 16383, pos)
            k = self.qk_rows(qkv[:, H * HD:(H + HK) * HD].view(M, HK, HD), p["Gk"], p["mk"], p["shk"], 127, pos)
            v = qkv[:, (H + HK) * HD:].clamp(-127, 127).view(M, HK, HD)
            self.kc[i][slots, pos] = k.to(torch.int8)
            self.vc[i][slots, pos] = v.to(torch.int8)
            W, ns = (win if win is not None else (0, 4))
            o = iattn((q >> 7).to(torch.int8).contiguous(), (q & 127).to(torch.int8).contiguous(), self.kc[i], self.vc[i], tiles,
                      self.tab, p["SH"], OSH, H // HK, qt, W=W, nsink=ns, poly=POLY).to(I64)
            A8, Mx = req8(o << p["ev"])
            x = (x + self.lin(p, "o", A8, *rowscale(Mx))).clamp(-SAT, SAT)
            g, u = self.lin(p, "gu", *self.norm8(x, p["G2"])).chunk(2, -1)
            D8, Mx = req8(self.silu_mul(g, u))
            x = (x + self.lin(p, "down", D8, *rowscale(Mx))).clamp(-SAT, SAT)
        return x


def tiles_for(slots, starts, counts, qt):
    ts, tr, tn, tp, rs, rp, row = [], [], [], [], [], [], 0
    for s, p0, n in zip(slots, starts, counts):
        for a in range(0, n, qt):
            ts.append(s); tr.append(row + a); tn.append(min(qt, n - a)); tp.append(p0 + a)
        rs += [s] * n; rp += list(range(p0, p0 + n)); row += n
    d = "cuda"
    return (torch.tensor(rs, device=d), torch.tensor(rp, device=d), torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device=d))
