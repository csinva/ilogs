"""fp32-as-bf16 tensors and bf16 row scales of v1: cost under a sign/exponent symbol + 7-bit mantissa model (adaptive KT
counts, no side info) against the v1 coder's hi-byte / lo-byte trees (39,594 B and 14,968 B, from wcost.py)."""
import numpy as np, math, collections, re
import wprobe_load
L = wprobe_load.load()
def kt_seq(seq, A):  # adaptive KT code length (bits) of a symbol sequence over alphabet size A (escape-free, alpha = 1/2... use 0.5/A smoothing for big A)
    c = collections.Counter(); n = 0; b = 0.0; a = 0.4
    for s in seq:
        b -= math.log2((c[s] + a * (1 if c[s] else 0.02)) / (n + a * (len(c) + 0.02 * (A - len(c))) if n else A) ) if n else -math.log2(A); c[s] += 1; n += 1
    return b
def tree_bits(vals, nb, ctxs=None):  # adaptive binary tree, KT per node, optional context per symbol
    c = collections.defaultdict(lambda: [0.4, 0.4]); b = 0.0
    for i, v in enumerate(vals):
        node = 1
        for k in range(nb - 1, -1, -1):
            bit = (v >> k) & 1; cc = c[(ctxs[i] if ctxs is not None else 0, node)]; b -= math.log2(cc[bit] / (cc[0] + cc[1])); cc[bit] += 1; node = node * 2 + bit
    return b
def kind(n): return re.sub(r'blocks\.\d+\.', '', n)
for label, sel in [('fp32 as bf16', lambda n, c, a: c == 2 and a.size > 0 and not (a.view(np.uint32) & 0xFFFF).any() and 'rope' not in n),
                   ('bf16 scales, not delta-coded', lambda n, c, a: c == 1 and not ('.up.weight.scale' in n))]:
    ex, mant, kinds, tens = [], [], [], []; nvals = 0
    for ti, (n, c, a) in enumerate(L):
        if not sel(n, c, a): continue
        v = (a.view(np.uint32).ravel() >> 16) if c == 2 else a.ravel().astype(np.uint32)
        ex += (v >> 7).tolist(); mant += (v & 127).tolist(); kinds += [kind(n)] * v.size; tens += [ti] * v.size; nvals += v.size
    # exponent+sign symbol: adaptive per kind, restart per kind (kinds interleave across blocks, counts carry over)
    seqs = collections.defaultdict(list)
    for e, k in zip(ex, kinds): seqs[k].append(e)
    be = sum(kt_seq(s, 512) for s in seqs.values())
    bm = tree_bits(mant, 7); bm2 = tree_bits(mant, 7, [e & 1 for e in ex])
    # delta of exponent symbol to previous value in the same tensor
    print(f'{label}: {nvals} values; exp/sign per kind {be/8:.0f} B + mantissa {bm/8:.0f} B = {(be+bm)/8:.0f} B   (mantissa raw 7 bits {nvals*7/8:.0f} B; mantissa ctx exp lsb {bm2/8:.0f})')
