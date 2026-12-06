#!/usr/bin/env python3
"""Decode-time FLOPs per position of the neif2 transformer (engine constants: D 192, 16 layers = 12 KDA + 4 window,
3 heads x 64, d_mlp 1024, V 208) and the cost of compute-only arms relative to the transformer's 67.8 % CPU share."""
D, DM, V, NH, DH, SHARE = 192, 1024, 208, 3, 64, 0.678
MATMUL = 9.17e6                 # matmul weights (all layers + heads); 2 FLOP per weight per position
def kda(nh=3, dh=64): return nh * dh * dh * 6        # decay, k^T v update, q read-out per head state
def attn(w): return NH * DH * w * 4                     # QK + PV over the window (1 KV head)
def layer_mm(): return 2 * (4 * D * D + 2 * D * DM)     # q,k,v,o + up/down, per layer (approx.)
def total(w=2048, nk=12, nv=4, extra_k=0, extra_v=0, kda_dh=64):
    nh = D // kda_dh
    return (2 * MATMUL + (extra_k + extra_v) * layer_mm() + (nk + extra_k) * kda(nh, kda_dh) + (nv + extra_v) * attn(w))
base = total()
arms = {"window 2560": total(w=2560), "window 3072": total(w=3072), "window 4096": total(w=4096),
        "loop 1 KDA layer": total(extra_k=1), "loop 1 window layer": total(extra_v=1), "loop 2 (KDA + window)": total(extra_k=1, extra_v=1),
        "KDA 1 head x 192 (3x state)": total(kda_dh=192)}
print("base %.1f MFLOP/position (matmul %.1f, attention %.1f, KDA %.2f)" % (base / 1e6, 2 * MATMUL / 1e6, 4 * attn(2048) / 1e6, 12 * kda() / 1e6))
for k, v in arms.items():
    r = v / base - 1
    print("%-28s %+6.1f %% transformer FLOPs  -> %+5.1f %% decode CPU (at %.1f %% share)" % (k, 100 * r, 100 * r * SHARE, 100 * SHARE))
