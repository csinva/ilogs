"""gpu-range (report 01b, v3): the range decoder of ilogs/native/range.c on the GPU, so an unzip step never waits for the
host. The v2 unzip processor copies each step's decoded bounds to the host, narrows the C decoders there and copies the
next windows back: vLLM's async scheduling cannot run ahead of that round trip. Here every stream's state (low, high,
code, bit position) lives in GPU tensors, the logits processor reads the windows, searches the CDF and narrows on the
GPU, and the host sees the tokens only through vLLM's own output.

The arithmetic is range.c's: scaled() is (uint64)((double)bound / 2^30 * (double)width) (a division by a power of two,
then one rounded product: no fused multiply-add), the same narrow test, and normalize_range's two loops reading bits
MSB first from the packed data, then 31 trailing one bits (lp_read_bit). Reading past those sets the stream's error flag.

GpuRange(streams)   streams: [(data bytes, padding bits, token count)]
  .window(s)        -> (width, position) int64 for stream indices s (as decoder_window)
  .narrow(s, ok, lo, hi)  stream s[i] takes [lo[i], hi[i]) where ok[i]; n[s] += 1
  .accept(start, s, ok, hasd, lo, hi) -> drafts taken per request (speculative verify, see _accept)
  .record(s, at, tok, ok) / .logged()  the forced-token log, compared with vLLM's output after the batch
  .check()          -> raises if a stream is short, long or ran out of bits (one host sync, after the batch)
"""
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAVE = True
except ImportError:
    HAVE = False

MAXIMUM = (1 << 32) - 1


if HAVE:
    @triton.jit
    def _bit(BITS, pos, end, trail, err):
        inb = pos < end
        byte = tl.load(BITS + pos // 8, mask=inb, other=0).to(tl.int64)
        bit = tl.where(inb, (byte >> (7 - pos % 8)) & 1, 1)
        err = err | ((~inb) & (trail <= 0)).to(tl.int32)
        trail = tl.where(inb, trail, trail - 1)
        pos = tl.where(inb, pos + 1, pos)
        return bit, pos, trail, err

    @triton.jit
    def _normalize(BITS, low, high, code, pos, end, trail, err):
        while (low >> 31) == (high >> 31):
            bit, pos, trail, err = _bit(BITS, pos, end, trail, err)
            code = (code & 2147483647) * 2 + bit
            low = (low & 2147483647) * 2
            high = (high & 2147483647) * 2 + 1
        while low // 1073741824 + 1 == high // 1073741824:
            bit, pos, trail, err = _bit(BITS, pos, end, trail, err)
            code = (code & 2147483648) + (code & 1073741823) * 2 + bit
            low = (low & 2147483648) + (low & 1073741823) * 2
            high = (high & 2147483648) + (high & 1073741823) * 2 + 1
        return low, high, code, pos, trail, err

    @triton.jit
    def _accept(START, S, OK, HASD, LO, HI, ACC, BITS, POS, END, TRAIL, LOW, HIGH, CODE, N, CNT, ERR):
        """Request q (first row START[q], stream S[q]) takes the drafts of rows START[q], START[q] + 1, ... in order
        while the row has a draft (HASD), the stream is short of its count and the code value lies in the draft's
        interval [LO, HI) (decoders_accept's test); ACC[q] = drafts taken."""
        q = tl.program_id(0)
        acc = 0
        if tl.load(OK + q) != 0:
            s = tl.load(S + q)
            r0 = tl.load(START + q)
            low = tl.load(LOW + s)
            high = tl.load(HIGH + s)
            code = tl.load(CODE + s)
            pos = tl.load(POS + s)
            end = tl.load(END + s)
            trail = tl.load(TRAIL + s)
            err = tl.load(ERR + s)
            n = tl.load(N + s)
            cnt = tl.load(CNT + s)
            go = (tl.load(HASD + r0) != 0) & (n < cnt)
            while go:
                a = tl.load(LO + r0 + acc).to(tl.int64)
                b = tl.load(HI + r0 + acc).to(tl.int64)
                width = high - low + 1
                lower = (a.to(tl.float64) / 1073741824.0 * width.to(tl.float64)).to(tl.int64)
                upper = (b.to(tl.float64) / 1073741824.0 * width.to(tl.float64)).to(tl.int64)
                cp = code - low
                inside = (a >= 0) & (a < b) & (b <= 1073741824) & (lower < upper) & (upper <= width) & (lower <= cp) & (cp < upper)
                if inside:
                    old = low
                    low = old + lower
                    high = old + upper - 1
                    low, high, code, pos, trail, err = _normalize(BITS, low, high, code, pos, end, trail, err)
                    acc += 1
                    n += 1
                    go = (tl.load(HASD + r0 + acc) != 0) & (n < cnt)
                else:
                    go = False
            tl.store(LOW + s, low)
            tl.store(HIGH + s, high)
            tl.store(CODE + s, code)
            tl.store(POS + s, pos)
            tl.store(TRAIL + s, trail)
            tl.store(ERR + s, err)
            tl.store(N + s, n)
        tl.store(ACC + q, acc)

    @triton.jit
    def _narrow(S, OK, LO, HI, BITS, POS, END, TRAIL, LOW, HIGH, CODE, N, ERR):
        r = tl.program_id(0)
        if tl.load(OK + r) != 0:
            _narrow_at(tl.load(S + r), tl.load(LO + r).to(tl.int64), tl.load(HI + r).to(tl.int64), BITS, POS, END, TRAIL, LOW,
                       HIGH, CODE, N, ERR)

    @triton.jit
    def _narrow_at(s, a, b, BITS, POS, END, TRAIL, LOW, HIGH, CODE, N, ERR):
        """Stream s takes [a, b) (int64): _narrow's body, also called by the fused gated step (ilogs/engine/gate_fused.py)."""
        low = tl.load(LOW + s)
        high = tl.load(HIGH + s)
        code = tl.load(CODE + s)
        pos = tl.load(POS + s)
        end = tl.load(END + s)
        trail = tl.load(TRAIL + s)
        err = tl.load(ERR + s)
        width = high - low + 1
        lower = (a.to(tl.float64) / 1073741824.0 * width.to(tl.float64)).to(tl.int64)
        upper = (b.to(tl.float64) / 1073741824.0 * width.to(tl.float64)).to(tl.int64)
        cp = code - low
        bad = (a < 0) | (a >= b) | (b > 1073741824) | (lower >= upper) | (upper > width) | (cp < lower) | (cp >= upper)
        err = err | bad.to(tl.int32)
        old = low
        low = tl.where(bad, low, old + lower)
        high = tl.where(bad, high, old + upper - 1)
        low, high, code, pos, trail, err = _normalize(BITS, low, high, code, pos, end, trail, err)
        tl.store(LOW + s, low)
        tl.store(HIGH + s, high)
        tl.store(CODE + s, code)
        tl.store(POS + s, pos)
        tl.store(TRAIL + s, trail)
        tl.store(ERR + s, err)
        tl.store(N + s, tl.load(N + s) + 1)


def _start(data, padding):
    """(code, bit position, trailing ones left) after decoder_new's first 32 bits."""
    pos, end, trail, code = padding, 8 * len(data), 31, 0
    for _ in range(32):
        if pos < end:
            bit = (data[pos // 8] >> (7 - pos % 8)) & 1; pos += 1
        elif trail:
            trail -= 1; bit = 1
        else:
            raise ValueError("segment shorter than the decoder's first 32 bits")
        code = code * 2 + bit
    return code, pos, trail


class GpuRange:
    def __init__(self, streams, device):
        S = len(streams)
        off = np.zeros(S + 1, dtype=np.int64)
        for i, (d, _, _) in enumerate(streams):
            off[i + 1] = off[i] + len(d)
        st = np.array([_start(d, p) for d, p, _ in streams], dtype=np.int64).reshape(S, 3)
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64)).to(device)  # noqa: E731
        self.bits = torch.frombuffer(bytearray(b"".join(d for d, _, _ in streams) or b"\0"), dtype=torch.uint8).to(device)
        self.pos, self.end = t(8 * off[:-1] + st[:, 1]), t(8 * off[1:])
        self.trail, self.code = t(st[:, 2]), t(st[:, 0])
        self.low, self.high = t(np.zeros(S)), t(np.full(S, MAXIMUM))
        self.n, self.count = t(np.zeros(S)), t([c for _, _, c in streams])
        self.err = torch.zeros(S, dtype=torch.int32, device=device)
        # forced-token log: stream i's tokens at tok[off[i]:off[i] + count[i]] (one spare slot per stream, plus a dump slot)
        self.off = torch.cat([torch.zeros(1, dtype=torch.int64, device=device), torch.cumsum(self.count + 1, 0)[:-1]])
        self.tok = torch.zeros(int(sum(c + 1 for _, _, c in streams)) + 1, dtype=torch.int32, device=device)

    def window(self, s):
        return self.high[s] - self.low[s] + 1, self.code[s] - self.low[s]

    def narrow(self, s, ok, lo, hi):
        if len(s):
            _narrow[(len(s),)](s.contiguous(), ok.to(torch.int32).contiguous(), lo.contiguous(), hi.contiguous(), self.bits,
                               self.pos, self.end, self.trail, self.low, self.high, self.code, self.n, self.err)

    def accept(self, start, s, ok, hasd, lo, hi):
        acc = torch.zeros(len(start), dtype=torch.int64, device=self.n.device)
        if len(start):
            _accept[(len(start),)](start.contiguous(), s.contiguous(), ok.to(torch.int32).contiguous(),
                                   hasd.to(torch.int32).contiguous(), lo.contiguous(), hi.contiguous(), acc, self.bits,
                                   self.pos, self.end, self.trail, self.low, self.high, self.code, self.n, self.count,
                                   self.err)
        return acc

    def record(self, s, at, tok, ok):
        """Log token tok[i] of stream s[i] at position at[i] where ok[i] (others go to the dump slot); no host sync."""
        idx = torch.where(ok, self.off[s.clamp(min=0)] + at, torch.full_like(at, len(self.tok) - 1))
        self.tok[idx] = tok.to(torch.int32)

    def logged(self):
        """[tokens of stream i] from the log (one host copy, after the batch)."""
        t, o, c = self.tok.cpu().numpy(), self.off.cpu().numpy(), self.count.cpu().numpy()
        return [t[a:a + n].tolist() for a, n in zip(o, c)]

    def check(self):
        n, c, e = (x.cpu().numpy() for x in (self.n, self.count, self.err))
        bad = np.flatnonzero((n != c) | (e != 0))
        if len(bad):
            i = int(bad[0])
            raise RuntimeError(f"gpu-range: {len(bad)} streams failed; stream {i} decoded {n[i]} of {c[i]} tokens, error {e[i]}")
