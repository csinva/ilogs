"""gpu-draft (report 01b, v3): the n-gram drafter of ilogs/native/draft.c on the GPU, so a speculative unzip step with
gpu-range never waits for the host. With the host drafter, every step copies the decoded tokens to the host for the next
proposal; here the decoded tokens are read from the decoder's GPU log (GpuRange.record) and the proposal is a kernel writing vLLM's draft tokens.

Same rule as draft.c: for each order n in ORDERS (longest first) a table maps the hash of a window tok[q - n, q) of any
stream to (stream, q); a stream with i tokens drafts the continuation tok[q, q + k) of the longest order whose window
tok[i - n, i) is found, cut at the source stream's decoded length. Differences, none of which changes the decoded bytes
(drafts only decide how many positions one forward verifies; gpu-range accepts a draft only if decoding gives it):
- the tables are direct mapped (2^TBITS slots per order): a colliding window overwrites the older entry, and a key
  written while another program reads the slot may pair with the other entry's value (that draft is just verified);
- programs of one step insert and look up concurrently, so a stream may miss a window another stream adds that step;
- rows without a draft are padded with `pad` (the start token, which unzip never decodes, so it is never accepted).

GpuDrafter(g, k, orders, pad)   g: the batch's gpu_range.GpuRange (n: decoded tokens per stream)
  .draft(s, out, order=None)    out[r, :k] = drafts for stream s[r] (s[r] < 0: pad); order[r] = the matched order (0: none)
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE = True
except ImportError:
    HAVE = False


if HAVE:
    @triton.jit
    def _hash(TOK, base, n):
        h = tl.full((), 0, tl.int64)
        for j in range(0, n):
            h = h * 1000003 + tl.load(TOK + base + j).to(tl.int64) + 1
        return tl.where(h == 0, 1, h)

    @triton.jit
    def _slot(key, MASK):
        x = key ^ ((key >> 33) & 2147483647)
        x = x * -49064778989728563  # 0xff51afd7ed558ccd as int64 (draft.c mix())
        x = x ^ ((x >> 33) & 2147483647)
        return x & MASK

    @triton.jit
    def _draft(S, OUT, ORDO, TOK, OFF, N, DONE, ORD, KEY, VAL, NORD: tl.constexpr, SIZE, MASK, K: tl.constexpr,
               KP: tl.constexpr, pad):
        r = tl.program_id(0)
        ar = tl.arange(0, KP)
        s = tl.load(S + r)
        out = tl.full((KP,), 0, dtype=tl.int64) + pad
        fo = tl.full((), 0, tl.int64)
        if s >= 0:
            off = tl.load(OFF + s)
            n = tl.load(N + s)
            done = tl.load(DONE + s)
            for o in tl.static_range(NORD):  # insert this stream's new windows
                m = tl.load(ORD + o)
                for q in range(tl.maximum(done, m), n):
                    key = _hash(TOK, off + q - m, m)
                    sl = _slot(key, MASK)
                    tl.store(KEY + o * SIZE + sl, key)
                    tl.store(VAL + o * SIZE + sl, s * 4294967296 + q)
            tl.store(DONE + s, n)
            found = 0
            for o in tl.static_range(NORD):  # longest order first
                m = tl.load(ORD + o)
                if (found == 0) & (m <= n):
                    key = _hash(TOK, off + n - m, m)
                    sl = _slot(key, MASK)
                    if tl.load(KEY + o * SIZE + sl) == key:
                        v = tl.load(VAL + o * SIZE + sl)
                        src = v >> 32
                        p = v & 4294967295
                        ln = tl.minimum(tl.load(N + src) - p, K)
                        if ln > 0:
                            t = tl.load(TOK + tl.load(OFF + src) + p + ar, mask=ar < ln, other=0).to(tl.int64)
                            out = tl.where(ar < ln, t, out)
                            found = 1
                            fo = m.to(tl.int64)
        tl.store(OUT + r * K + ar, out, mask=ar < K)
        tl.store(ORDO + r, fo)


class GpuDrafter:
    def __init__(self, g, k, orders, pad, tbits=20):
        dev = g.n.device
        self.g, self.k, self.pad = g, int(k), int(pad)
        self.off, self.tok = g.off, g.tok  # the decoder's forced-token log (gpu_range.GpuRange.record)
        self.done = torch.zeros_like(g.count)
        self.ord = torch.tensor(sorted(orders, reverse=True), dtype=torch.int64, device=dev)
        self.size = 1 << tbits
        self.key = torch.zeros(len(orders) * self.size, dtype=torch.int64, device=dev)
        self.val = torch.zeros_like(self.key)

    def draft(self, s, out, order=None):
        """order: optional int64 [R] output, the matched order of each row's draft (0: no draft; gpu-head's hybrid rule)."""
        R = len(s)
        res = torch.empty(R, self.k, dtype=torch.int64, device=s.device)
        if order is None:
            order = torch.empty(R, dtype=torch.int64, device=s.device)
        if R:
            _draft[(R,)](s.contiguous(), res, order, self.tok, self.off, self.g.n, self.done, self.ord, self.key, self.val,
                         NORD=len(self.ord), SIZE=self.size, MASK=self.size - 1, K=self.k,
                         KP=triton.next_power_of_2(self.k), pad=self.pad)
        out.copy_(res.to(out.dtype))
