"""ilogs engine: a small Qwen3 forward for the coder, without vLLM (v8 work, report 01b).

Why: with the pruned ilogs-lm models, vLLM's per-step host work (scheduler, KV block manager, request bookkeeping) costs
more than the GPU work, so unzip is host-bound (report 01b Sec. 8). Here a step is a fixed sequence of kernels that a CUDA
graph replays, and the host only launches it.

Exactness: zip (every position of a segment at once) and unzip (one position, or a few verified drafts, per step) must
give bit-identical logits rows. Every kernel computes a row from that row's inputs only, with the same constexpr tile
shapes whatever the number of rows, so a row does not depend on what else is in the batch:
  * gemm: one Triton tile config (BM, BN, BK, warps) for every M; the K loop runs in the same order.
  * attention: a program takes one tile of QPT consecutive query positions of one segment (QPT * G rows, G query heads
    per KV head) and loops over KV blocks of BN keys from 0, masking keys after each row's position. Keys a row cannot
    see contribute exact zeros, so a row gets the same result whether its tile holds 1 query (plain decode), up to QPT
    (speculative verify) or QPT (zip).
  * rms norm and q/k norm + rotary: one program per row (per row and head).
The KV cache is [slots, max_len, kv_heads, head_dim] per layer (no paging): slot s holds one segment.
"""
import json
import math
import os

import torch
import triton
import triton.language as tl

QPT = 8     # query positions per attention tile (also the most rows per segment in one step)
QZIP = int(os.environ.get("ILOGS_QZIP", 16))  # zip tiles: 16 positions (tl.dot M = 32) give the same bits as QPT = 8 rows (results/v9_zip), 1.35x faster attention
BN_ATT = 64  # keys per attention block
GEMM_CFG = dict(BM=128, BN=128, BK=64, GROUP_M=8, num_warps=8, num_stages=3)


# ---------------------------------------------------------------- kernels
@triton.jit(do_not_specialize=["M"])
def _gemm(A, B, C, M, N, K, sam, sbn, scm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    """C[M, N] = A[M, K] @ B[N, K]^T (bf16 in, fp32 accumulate, C's dtype out). K must be a multiple of BK."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
    tl.store(C + rm[:, None] * scm + rn[None, :], acc.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit(do_not_specialize=["M"])
def _gemm_split(A, B, P, M, N, K, sam, sbn, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    """Split-K partials: P[k, M, N] = A[:, k*KS:(k+1)*KS] @ B[:, k*KS:(k+1)*KS]^T in fp32 (KS a multiple of BK)."""
    pid = tl.program_id(0)
    ks = tl.program_id(1)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = ks * KS + tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, KS, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
    tl.store(P + ks * M * N + rm[:, None] * N + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


@triton.jit
def _split_reduce(P, C, MN, SP: tl.constexpr, BLOCK: tl.constexpr):
    """C = sum over k of P[k] in order k = 0 .. SP - 1 (fp32), as C's dtype."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < MN
    acc = tl.load(P + i, mask=m, other=0.0)
    for k in tl.static_range(1, SP):
        acc += tl.load(P + k * MN + i, mask=m, other=0.0)
    tl.store(C + i, acc.to(C.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["M"])
def _gemm_chunked(A, B, C, M, N, K, sam, sbn, scm, KS, SP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GROUP_M: tl.constexpr):
    """Same bits as _gemm_split + _split_reduce in one launch (for many rows): each K chunk of KS is summed into its own
    fp32 accumulator from zero, and the chunks are added in order k = 0 .. SP - 1."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    for ks in tl.static_range(SP):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, KS, BK):
            a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
            b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptr += BK
            b_ptr += BK
        if ks == 0:
            tot = acc
        else:
            tot = tot + acc
    tl.store(C + rm[:, None] * scm + rn[None, :], tot.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


@triton.jit(do_not_specialize=["M"])
def _gemm_chunked1(A, B, C, M, N, K, sam, sbn, scm, KS, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr):
    """_gemm_chunked as one software-pipelined loop over K: at the end of each K chunk of KS the chunk's accumulator is
    added to the total (the first chunk is copied) and restarts from zero. Same bits as _gemm_split + _split_reduce."""
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    fm = gid * GROUP_M
    gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + (pid % width) % gs
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_ptr = A + rm[:, None] * sam + rk[None, :]
    b_ptr = B + rn[None, :] * sbn + rk[:, None]
    mm, mn = rm < M, rn < N
    tot = tl.zeros((BM, BN), dtype=tl.float32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=mm[:, None], other=0.0)
        b = tl.load(b_ptr, mask=mn[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptr += BK
        b_ptr += BK
        if (k + BK) % KS == 0:
            tot = tl.where(k + BK == KS, acc, tot + acc)
            acc = tl.zeros((BM, BN), dtype=tl.float32)
    tl.store(C + rm[:, None] * scm + rn[None, :], tot.to(C.dtype.element_ty), mask=mm[:, None] & mn[None, :])


# per weight shape (N, K): (BM, BN, BK, split-K, warps, stages), chosen for about 256 rows (>= 128 programs) and fixed for
# every M, so a row's result never depends on the batch (split-K partials are summed in a fixed order). GEMM_SPLIT = False
# keeps the single config GEMM_CFG for every shape (the first engine bytes).
GEMM_SHAPES = {(4096, 1024): (128, 128, 64, 2, 4, 4), (1024, 2048): (128, 64, 64, 4, 4, 4),
               (6144, 1024): (128, 128, 64, 2, 4, 4), (1024, 3072): (128, 64, 64, 4, 4, 4)}
GEMM_SPLIT = [False]


def gemm_plan(N, K, M):
    """The kernel for a split_gemm GEMM of shape (N, K) with M rows: "split" (_gemm_split + _split_reduce) or
    (impl, BM, BN, warps, stages) for _gemm_chunked (impl 0) or _gemm_chunked1 (impl 1). All give the same bits (the K
    chunks of GEMM_SHAPES are summed from zero and added in order), so the choice may depend on M; picked from
    data/benchmarks/gemm_chunk_check.py on an H100 (results/v8_engine/gemm_chunk_check.json)."""
    if K == 1024:  # qkv, gate-up: 2 K chunks
        return (0, 64, 64, 4, 4) if M <= 128 else (0, 64, 128, 4, 4) if M <= 256 else (0, 128, 128, 8, 3)
    return "split" if M <= 512 else (0, 64, 64, 4, 4) if M <= 1536 else (1, 128, 128, 8, 3)  # o, down: 4 K chunks


GEMM_PLAN = [gemm_plan]  # replaceable (data/benchmarks/gemm_chunk_check.py forces each kernel)


def gemm(a, w, out=None, dtype=torch.bfloat16):
    M, K = a.shape
    N = w.shape[0]
    if out is None:
        out = torch.empty(M, N, dtype=dtype, device=a.device)
    sh = GEMM_SHAPES.get((N, K)) if GEMM_SPLIT[0] else None
    if sh is not None and M:
        BM, BN, BK, SP, nw, ns = sh
        pl = GEMM_PLAN[0](N, K, M)
        if pl != "split":
            impl, cm, cn, cw, cs = pl
            grid = (triton.cdiv(M, cm) * triton.cdiv(N, cn),)
            if impl:
                _gemm_chunked1[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), K // SP, BM=cm, BN=cn,
                                     BK=BK, GROUP_M=8, num_warps=cw, num_stages=cs)
            else:
                _gemm_chunked[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), K // SP, SP=SP, BM=cm,
                                    BN=cn, BK=BK, GROUP_M=8, num_warps=cw, num_stages=cs)
            return out
        part = torch.empty(SP, M, N, dtype=torch.float32, device=a.device)
        _gemm_split[(triton.cdiv(M, BM) * triton.cdiv(N, BN), SP)](a, w, part, M, N, K, a.stride(0), w.stride(0), K // SP,
                                                                     BM=BM, BN=BN, BK=BK, GROUP_M=8, num_warps=nw, num_stages=ns)
        assert out.stride(0) == N
        _split_reduce[(triton.cdiv(M * N, 1024),)](part, out, M * N, SP=SP, BLOCK=1024)
        return out
    c = GEMM_CFG
    grid = (triton.cdiv(M, c["BM"]) * triton.cdiv(N, c["BN"]),)
    _gemm[grid](a, w, out, M, N, K, a.stride(0), w.stride(0), out.stride(0), BM=c["BM"], BN=c["BN"], BK=c["BK"],
                GROUP_M=c["GROUP_M"], num_warps=c["num_warps"], num_stages=c["num_stages"])
    return out


@triton.jit
def _rmsnorm(X, R, W, Y, H, sx, sr, sy, eps, D: tl.constexpr, HAS_R: tl.constexpr):
    """Y = rmsnorm(X (+ R)) * W per row; with R, the sum X + R (bf16) is also written back to H (the residual)."""
    row = tl.program_id(0)
    d = tl.arange(0, D)
    x = tl.load(X + row * sx + d)
    if HAS_R:
        x = (x.to(tl.float32) + tl.load(R + row * sr + d).to(tl.float32)).to(tl.bfloat16)
        tl.store(H + row * sr + d, x)
    xf = x.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xf * xf, 0) / D + eps)
    y = (xf * inv).to(tl.bfloat16).to(tl.float32) * tl.load(W + d).to(tl.float32)
    tl.store(Y + row * sy + d, y.to(tl.bfloat16))


@triton.jit
def _qk_rope_cache(QKV, QN, KN, COS, SIN, POS, SLOT, Q, KC, VC, sqkv, sq_m, sq_h, sc_s, sc_p, sc_h, eps,
                   NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr):
    """Per row and head of the fused qkv projection: q/k rms norm (head_dim) and rotary (neox halves, fp32 tables),
    q to Q[row, h], k and v to the cache at (slot, position)."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(POS + row)
    slot = tl.load(SLOT + row)
    half: tl.constexpr = D // 2
    i = tl.arange(0, half)
    if h < NH + NKV:
        x1 = tl.load(QKV + row * sqkv + h * D + i).to(tl.float32)
        x2 = tl.load(QKV + row * sqkv + h * D + half + i).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
        if h < NH:
            w1 = tl.load(QN + i).to(tl.float32); w2 = tl.load(QN + half + i).to(tl.float32)
        else:
            w1 = tl.load(KN + i).to(tl.float32); w2 = tl.load(KN + half + i).to(tl.float32)
        x1 = (x1 * inv).to(tl.bfloat16).to(tl.float32) * w1
        x2 = (x2 * inv).to(tl.bfloat16).to(tl.float32) * w2
        x1 = x1.to(tl.bfloat16).to(tl.float32)
        x2 = x2.to(tl.bfloat16).to(tl.float32)
        c = tl.load(COS + pos * half + i)
        s = tl.load(SIN + pos * half + i)
        y1 = (x1 * c - x2 * s).to(tl.bfloat16)
        y2 = (x2 * c + x1 * s).to(tl.bfloat16)
        if h < NH:
            tl.store(Q + row * sq_m + h * sq_h + i, y1)
            tl.store(Q + row * sq_m + h * sq_h + half + i, y2)
        else:
            kh = h - NH
            base = KC + slot * sc_s + pos * sc_p + kh * sc_h
            tl.store(base + i, y1.to(KC.dtype.element_ty))
            tl.store(base + half + i, y2.to(KC.dtype.element_ty))
    else:
        vh = h - NH - NKV
        base = VC + slot * sc_s + pos * sc_p + vh * sc_h
        tl.store(base + i, tl.load(QKV + row * sqkv + h * D + i).to(VC.dtype.element_ty))
        tl.store(base + half + i, tl.load(QKV + row * sqkv + h * D + half + i).to(VC.dtype.element_ty))


@triton.jit
def _attn(Q, KC, VC, O, T_SLOT, T_ROW, T_N, T_POS, scale, sq_m, sq_h, sc_s, sc_p, sc_h, so_m, so_h,
          G: tl.constexpr, QT: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    """Program (tile t, kv head kh): rows r = qi * G + g for the tile's queries qi < n (positions p0 + qi of one slot)
    and the G query heads of kh. Keys 0 .. p0 + n - 1 in blocks of BN; row r sees keys <= its position."""
    t = tl.program_id(0)
    kh = tl.program_id(1)
    slot = tl.load(T_SLOT + t)
    row0 = tl.load(T_ROW + t)
    n = tl.load(T_N + t)
    p0 = tl.load(T_POS + t)
    R: tl.constexpr = QT * G
    r = tl.arange(0, R)
    qi = r // G
    hq = kh * G + r % G
    valid = qi < n
    qpos = p0 + qi
    d = tl.arange(0, D)
    q = tl.load(Q + (row0 + qi)[:, None] * sq_m + hq[:, None] * sq_h + d[None, :], mask=valid[:, None], other=0.0)
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    end = p0 + n
    kb = KC + slot * sc_s + kh * sc_h
    vb = VC + slot * sc_s + kh * sc_h
    for s in range(0, end, BN):
        kp = s + tl.arange(0, BN)
        km = kp < end
        k = tl.load(kb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(k)) * scale
        sc = tl.where(kp[None, :] <= qpos[:, None], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vb + kp[:, None] * sc_p + d[None, :], mask=km[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(O + (row0 + qi)[:, None] * so_m + hq[:, None] * so_h + d[None, :], o.to(tl.bfloat16), mask=valid[:, None])


@triton.jit
def _silu_mul(GU, Y, I, sg, sy, BLOCK: tl.constexpr):
    """Y[row] = silu(G) * U (fp32 math, bf16 out) for GU = [G | U] (each I wide)."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < I
    g = tl.load(GU + row * sg + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + row * sg + I + c, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * sy + c, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16), mask=m)


# ---------------------------------------------------------------- model
class Qwen3Engine:
    """Weights of a Hugging Face Qwen3 checkpoint (bf16), a slot KV cache and the forward pass.

    forward(tokens, slots, pos, tiles) runs rows (token, slot, position): each tile (slot, first row, n, first position)
    names n <= QPT consecutive rows of one slot at consecutive positions; rows must be grouped into tiles in order.
    The rows' k/v go to the cache first, so a row attends to every earlier position of its slot (written in this or an
    earlier call) and itself. Returns the final hidden states [rows, hidden] (bf16); logits(h) gives [rows, vocab]."""

    def __init__(self, path, slots, max_len, device="cuda", kv_dtype=torch.bfloat16, fuse=False, split_gemm=False):
        from safetensors import safe_open
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.cfg = cfg
        self.H, self.NH, self.NKV, self.D = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.L, self.I, self.V, self.eps = cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"], cfg["rms_norm_eps"]
        assert self.NH % self.NKV == 0 and self.D == 128
        self.G = self.NH // self.NKV
        assert QPT * self.G >= 16
        f = safe_open(os.path.join(path, "model.safetensors"), "pt", device=device)
        g = lambda k: f.get_tensor(k).to(torch.bfloat16).contiguous()  # noqa: E731
        self.embed = g("model.embed_tokens.weight")
        self.lm_head = self.embed if cfg.get("tie_word_embeddings", True) else g("lm_head.weight")
        self.norm = g("model.norm.weight")
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append(dict(
                ln1=g(p + "input_layernorm.weight"), ln2=g(p + "post_attention_layernorm.weight"),
                qkv=torch.cat([g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"), g(p + "self_attn.v_proj.weight")]).contiguous(),
                o=g(p + "self_attn.o_proj.weight"), qn=g(p + "self_attn.q_norm.weight"), kn=g(p + "self_attn.k_norm.weight"),
                gu=torch.cat([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]).contiguous(),
                down=g(p + "mlp.down_proj.weight")))
        theta = cfg.get("rope_theta", 1e6)
        inv = 1.0 / (theta ** (torch.arange(0, self.D, 2, dtype=torch.float64) / self.D))
        ang = torch.arange(max_len, dtype=torch.float64)[:, None] * inv[None]
        self.cos = ang.cos().float().to(device).contiguous()
        self.sin = ang.sin().float().to(device).contiguous()
        self.slots, self.max_len, self.device = slots, max_len, device
        shape = (slots, max_len, self.NKV, self.D)
        self.kv_dtype = kv_dtype  # bfloat16, or float8_e4m3fn (k and v rounded to e4m3, no scale; widened to bf16 in attention)
        self.kc = [torch.zeros(shape, dtype=kv_dtype, device=device) for _ in range(self.L)]
        self.vc = [torch.zeros(shape, dtype=kv_dtype, device=device) for _ in range(self.L)]
        self.scale = 1.0 / math.sqrt(self.D)
        self.fuse = bool(fuse)  # fused SiLU-mul and residual add folded into the next rms norm (other bytes than fuse=False)
        GEMM_SPLIT[0] = bool(split_gemm)  # per-shape split-K GEMM configs (other bytes; one engine per process)

    def kv_bytes(self):
        return 2 * self.L * self.kc[0].numel() * self.kc[0].element_size()

    def forward(self, tokens, slots, pos, tiles, qt=QPT):
        """tiles: int32 [4, T] (slot, first row, n, first position); qt: the most positions per tile (QPT or QZIP)."""
        M = tokens.shape[0]
        H, NH, NKV, D = self.H, self.NH, self.NKV, self.D
        x = self.embed[tokens]  # residual stream [M, H] bf16
        hn = torch.empty_like(x)
        q = torch.empty(M, NH, D, dtype=torch.bfloat16, device=x.device)
        ao = torch.empty(M, NH * D, dtype=torch.bfloat16, device=x.device)
        T = tiles.shape[1]
        if self.fuse:
            return self._forward_fused(x, hn, q, ao, slots, pos, tiles, M, T, qt)
        for i, lw in enumerate(self.layers):
            _rmsnorm[(M,)](x, x, lw["ln1"], hn, x, x.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=False)
            qkv = gemm(hn, lw["qkv"])
            kc, vc = self.kc[i], self.vc[i]
            _qk_rope_cache[(M, NH + 2 * NKV)](qkv, lw["qn"], lw["kn"], self.cos, self.sin, pos, slots, q, kc, vc,
                                              qkv.stride(0), q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                              self.eps, NH=NH, NKV=NKV, D=D)
            _attn[(T, NKV)](q, kc, vc, ao, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, q.stride(0), q.stride(1),
                            kc.stride(0), kc.stride(1), kc.stride(2), ao.stride(0), D, G=self.G, QT=qt, D=D, BN=BN_ATT,
                            num_warps=4 if qt <= 16 else 8)
            a = gemm(ao, lw["o"])
            _rmsnorm[(M,)](a, x, lw["ln2"], hn, x, a.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            gu = gemm(hn, lw["gu"])
            act = (torch.nn.functional.silu(gu[:, :self.I].float()) * gu[:, self.I:].float()).to(torch.bfloat16)
            m = gemm(act, lw["down"])
            x = (x.float() + m.float()).to(torch.bfloat16)
        out = torch.empty_like(x)
        _rmsnorm[(M,)](x, x, self.norm, out, x, x.stride(0), x.stride(0), out.stride(0), self.eps, D=H, HAS_R=False)
        return out

    def _forward_fused(self, x, hn, q, ao, slots, pos, tiles, M, T, qt=QPT):
        H, NH, NKV, D = self.H, self.NH, self.NKV, self.D
        x = x.clone()  # residual stream, updated in place by the norms
        m = None
        act = torch.empty(M, self.I, dtype=torch.bfloat16, device=x.device)
        for i, lw in enumerate(self.layers):
            if m is None:
                _rmsnorm[(M,)](x, x, lw["ln1"], hn, x, x.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=False)
            else:  # x += m (the previous layer's MLP output), then the norm
                _rmsnorm[(M,)](m, x, lw["ln1"], hn, x, m.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            qkv = gemm(hn, lw["qkv"])
            kc, vc = self.kc[i], self.vc[i]
            _qk_rope_cache[(M, NH + 2 * NKV)](qkv, lw["qn"], lw["kn"], self.cos, self.sin, pos, slots, q, kc, vc,
                                              qkv.stride(0), q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                              self.eps, NH=NH, NKV=NKV, D=D)
            _attn[(T, NKV)](q, kc, vc, ao, tiles[0], tiles[1], tiles[2], tiles[3], self.scale, q.stride(0), q.stride(1),
                            kc.stride(0), kc.stride(1), kc.stride(2), ao.stride(0), D, G=self.G, QT=qt, D=D, BN=BN_ATT,
                            num_warps=4 if qt <= 16 else 8)
            a = gemm(ao, lw["o"])
            _rmsnorm[(M,)](a, x, lw["ln2"], hn, x, a.stride(0), x.stride(0), hn.stride(0), self.eps, D=H, HAS_R=True)
            gu = gemm(hn, lw["gu"])
            _silu_mul[(M, triton.cdiv(self.I, 1024))](gu, act, self.I, gu.stride(0), act.stride(0), BLOCK=1024)
            m = gemm(act, lw["down"])
        out = torch.empty_like(x)
        _rmsnorm[(M,)](m, x, self.norm, out, x, m.stride(0), x.stride(0), out.stride(0), self.eps, D=H, HAS_R=True)
        return out

    def logits(self, h, out=None):
        return gemm(h, self.lm_head, out=out)


def tiles_for(slots, starts, counts, device="cuda", qt=QPT):
    """Rows of segments laid out in order (segment j: counts[j] rows at positions starts[j] .. of slot slots[j]):
    -> (row slot, row position, tiles int32 [4, T]) with each segment's rows cut into tiles of QPT."""
    ts, tr, tn, tp, rs, rp = [], [], [], [], [], []
    row = 0
    for s, p0, n in zip(slots, starts, counts):
        for a in range(0, n, qt):
            k = min(qt, n - a)
            ts.append(s); tr.append(row + a); tn.append(k); tp.append(p0 + a)
        rs += [s] * n; rp += list(range(p0, p0 + n)); row += n
    t = torch.tensor([ts, tr, tn, tp], dtype=torch.int32, device=device)
    return (torch.tensor(rs, dtype=torch.int32, device=device), torch.tensor(rp, dtype=torch.int32, device=device), t)
