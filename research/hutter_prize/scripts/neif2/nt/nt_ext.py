#!/usr/bin/env python3
"""Opt-in trainer extensions for neif2 (default off; configs without these keys behave exactly as before).

Installed by launch_x.py (training) and score_x.py (scoring) before the neif2 scripts run; nothing in train3/tree
or the existing nt/ scripts is edited.

1. Distillation during continued QAT, config key
     "nt_distill": {"teacher": <model.tch>, "teacher_cfg": <cfg.json of the teacher run>, "alpha0": 0.5,
                    "anneal": "linear" | "cosine" | "const", "T": 1.0, "log_every": 200}
   Training loss per micro-batch = sum CE + alpha * sum KL(teacher || student) over the scored positions, with
   alpha = alpha0 * s(fraction_done) annealed to 0 at the end of the run (fraction_done of the batch, as the LR plan).
   The teacher (same architecture, bf16 phase, frozen) runs under no_grad on the same micro-batch.  Only the training
   forward (model.training and grad enabled, no scale init) takes this path; evals, probes and the scorer run the
   stock forward.  The training log's train/loss is then CE + alpha*KL; CE and KL are logged to <out>/kd_log.jsonl.

2. Looping (one layer run twice with shared weights), arch key
     "arch": {"attnres": {...}, "nt_loop": {"gain_init": 0.0}}
   together with overrides n_layers 17, attention/mlp_weight_sharing_pattern [0..p, p, p+1..15] and a 17-entry
   value_embedding_pattern (helper: loop_overrides(p)).  Every repeat block (pattern[l] == pattern[l-1]) gets its own
   AttnRes queries (q_mix, q_mlp, as every block) plus two scalar output gains nt_g_mix, nt_g_mlp (init gain_init).
   AttnRes block boundaries follow the ORIGINAL layer index (pattern[l]), so the repeat pass joins its source's block;
   with gain 0 the model computes exactly the 16-layer function at the start (warm start from the shipped weights via
   nt_loop_init.py).  "gain_scale" k (default 1): gain = k * parameter, so AdamW moves the gain k times faster
   (the 15-step smoke moved the gains by only ~3e-4 at k = 1).  Supports AttnRes replace mode with block > 0 only.
"""
from __future__ import annotations

import json
import math
import os
import sys
import types

T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
if T3 + "/tree" not in sys.path:
    sys.path.insert(0, T3 + "/tree")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_KD = {"frac": 0.0}


def loop_overrides(p: int, n: int = 16, ve=(None, None, None, 0, None, None, None, 1, None, None, None, 2, None, None, None, 3)):
    pat = list(range(p + 1)) + list(range(p, n))
    vep = [ve[i] for i in pat]
    return {"overrides.n_layers": n + 1, "overrides.attention_weight_sharing_pattern": pat,
            "overrides.mlp_weight_sharing_pattern": pat, "overrides.value_embedding_pattern": vep}


# ----------------------------------------------------------------------------------------------------- looping
def _install_loop(raw, cfg, a, main):
    import arch
    from pysrc.model import rms_norm, make_rope_args, make_flex_attention_block_mask, InitializeScales
    lp = a["nt_loop"]
    at = a["attnres"]
    assert at.get("mode", "replace") == "replace" and int(at.get("block", 2)) > 0 and not at.get("hub"), \
        "nt_loop: AttnRes replace mode with block > 0, no hub"
    pat = list(cfg.attention_weight_sharing_pattern)
    assert pat == list(cfg.mlp_weight_sharing_pattern), "nt_loop: attention and MLP sharing must match"
    assert pat == sorted(pat), "nt_loop: sharing pattern must be non-decreasing (repeats are adjacent)"
    block_size = int(at.get("block", 2))
    gain0 = float(lp.get("gain_init", 0.0))
    gscale = float(lp.get("gain_scale", 1.0))   # gain = gscale * parameter: AdamW steps on the gain x gscale
    dev = next(raw.parameters()).device
    reps = [l for l in range(1, len(pat)) if pat[l] == pat[l - 1]]
    for l in reps:
        b = raw.blocks[l]
        b.nt_g_mix = torch.nn.Parameter(torch.full((1,), gain0 / gscale, device=dev))
        b.nt_g_mlp = torch.nn.Parameter(torch.full((1,), gain0 / gscale, device=dev))
    if main:
        print("nt_loop: pattern %s, repeat blocks %s, gain_init %g, +%d per-pass params" %
              (pat, reps, gain0, len(reps) * (2 * cfg.d_model + 2)), flush=True)

    def compute_last_activation(self, input_tokens, priors, cumulative_sequence_lengths, override_window_size=None,
                                initialize_scales=InitializeScales(None, None)):
        cfg_ = self.cfg
        batch_size, sequence_length = input_tokens.shape
        window_size = override_window_size if override_window_size is not None else cfg_.window_size
        fbm = (make_flex_attention_block_mask(cumulative_sequence_lengths=cumulative_sequence_lengths,
                                              sequence_length=sequence_length, window_size=window_size,
                                              device=input_tokens.device)
               if cfg_.attention_implementation == "flex_attention" else None)
        if priors is not None:
            priors = priors.to(cfg_.activation_dtype)
        tok = self.embedding(input_tokens, initialize_scales=initialize_scales)
        if cfg_.embedding_norm:
            tok = rms_norm(tok)
        x = tok
        if cfg_.prior_embedding:
            pe = self.prior_embedding(self.prior_embedding_input(priors), initialize_scales=initialize_scales)
            if cfg_.prior_embedding_norm:
                pe = rms_norm(pe)
            x = x + pe
        if cfg_.value_embedding_pattern is not None:
            hs = (batch_size, sequence_length, cfg_.n_key_value_heads, cfg_.d_head)
            ves = [e(input_tokens, initialize_scales=initialize_scales).view(hs) for e in self.value_embeddings]
            ve_by_layer = [ves[cfg_.value_embedding_pattern[l]] if cfg_.value_embedding_pattern[l] is not None else None
                           for l in range(cfg_.n_layers)]
        else:
            ve_by_layer = [None] * cfg_.n_layers
        rope_args = make_rope_args(sequence_length=sequence_length, cfg=cfg_, device=x.device)
        cu = cumulative_sequence_lengths
        ckpt = (bool(cfg_.gradient_checkpointing) and self.training and torch.is_grad_enabled()
                and os.environ.get("TF2_AR_CKPT", "1") == "1")
        done_blocks = [x]
        partial = None
        prev_v = -1
        for layer, block in enumerate(self.blocks):
            v = pat[layer]                       # original layer index: AttnRes blocks follow it
            if v != prev_v and v % block_size == 0 and partial is not None:
                done_blocks.append(partial)
                partial = None
            prev_v = v
            g_mix = getattr(block, "nt_g_mix", None)
            g_mlp = getattr(block, "nt_g_mlp", None)
            h = arch.depth_mix(done_blocks + ([partial] if partial is not None else []), block.q_mix)
            if ckpt:
                out = arch._tckpt.checkpoint(arch._attention_call, block, h, cu, rope_args, ve_by_layer[layer],
                                             window_size, fbm, initialize_scales, use_reentrant=False)
            else:
                out = arch._attention_call(block, h, cu, rope_args, ve_by_layer[layer], window_size, fbm, initialize_scales)
            if g_mix is not None:
                out = out * (gscale * g_mix).to(out.dtype)
            partial = out if partial is None else partial + out
            h = arch.depth_mix(done_blocks + [partial], block.q_mlp)
            if ckpt:
                out = arch._tckpt.checkpoint(lambda hh, b=block: b.mlp(rms_norm(hh), initialize_scales=initialize_scales),
                                             h, use_reentrant=False)
            else:
                out = block.mlp(rms_norm(h), initialize_scales=initialize_scales)
            if g_mlp is not None:
                out = out * (gscale * g_mlp).to(out.dtype)
            partial = partial + out
        h = arch.depth_mix(done_blocks + [partial], self.blocks[-1].q_final)
        return rms_norm(h)

    raw.compute_last_activation = types.MethodType(compute_last_activation, raw)
    raw._v7_arch = dict(raw._v7_arch, nt_loop={"repeat_blocks": reps, "gain_init": gain0, "gain_scale": gscale})
    return raw._v7_arch


def install_loop():
    """patch arch.install: after the stock AttnRes install, apply nt_loop if the arch dict asks for it"""
    import arch
    if getattr(arch.install, "_nt_ext", False):
        return
    orig = arch.install

    def install(raw, cfg, a, main=True):
        already = getattr(raw, "_v7_arch", None) is not None
        desc = orig(raw, cfg, a, main)
        if a and a.get("nt_loop") and not already:
            desc = _install_loop(raw, cfg, a, main)
        return desc

    install._nt_ext = True
    arch.install = install


# ------------------------------------------------------------------------------------------------ distillation
def _alpha(kd):
    a0 = float(kd.get("alpha0", 0.5))
    f = min(max(_KD["frac"], 0.0), 1.0)
    mode = kd.get("anneal", "linear")
    if mode == "const":
        return a0
    if mode == "cosine":
        return a0 * 0.5 * (1 + math.cos(math.pi * f))
    return a0 * (1 - f)


def install_distill(cfgj):
    kd = cfgj["nt_distill"]
    import rx3
    import arch
    import pysrc.data as pdata
    from dataclasses import dataclass
    from pysrc.model import Transformer, InitializeScales

    # fraction_done of the batch being built (rx7r builds Batch(...) with fraction_done; prefetch runs a few ahead)
    _B0 = pdata.Batch

    @dataclass(frozen=True)
    class Batch(_B0):
        def __post_init__(self):
            _KD["frac"] = float(self.fraction_done)

    pdata.Batch = Batch

    T = float(kd.get("T", 1.0))
    log_every = int(kd.get("log_every", 200))
    out_dir = cfgj["out"]
    st = {"teacher": None, "n": 0, "checked": False, "acc": None, "t_teacher": 0.0}
    orig_build = rx3.build_model

    def get_teacher(device):
        if st["teacher"] is None:
            tc = json.load(open(kd["teacher_cfg"]))
            t, tcfg = orig_build(tc, kd.get("teacher_phase", "bf16"), device, False)
            arch.install(t, tcfg, tc.get("arch"), False)
            rx3.load_init(t, kd["teacher"], True, device, True)
            t.eval()
            t.requires_grad_(False)
            st["teacher"] = t
            print("nt_distill: teacher %s (%s phase) loaded, alpha0 %s anneal %s T %g" %
                  (kd["teacher"], kd.get("teacher_phase", "bf16"), kd.get("alpha0", 0.5), kd.get("anneal", "linear"), T),
                  flush=True)
        return st["teacher"]

    def kd_forward(self, input_tokens, priors, loss_mask, output_tokens, cumulative_sequence_lengths,
                   override_window_size=None, initialize_scales=InitializeScales(None, None)):
        a = _alpha(kd)
        if (not self.training or not torch.is_grad_enabled() or initialize_scales.weight_steps is not None
                or initialize_scales.activation_steps is not None):
            return Transformer.forward(self, input_tokens, priors, loss_mask, output_tokens, cumulative_sequence_lengths,
                                       override_window_size, initialize_scales)
        kw = dict(input_tokens=input_tokens, priors=priors, cumulative_sequence_lengths=cumulative_sequence_lengths,
                  override_window_size=override_window_size)
        logits = self.compute_logits(initialize_scales=initialize_scales, **kw)
        V = logits.size(-1)
        lf = logits.view(-1, V)
        m = loss_mask.flatten()
        ce = F.cross_entropy(lf, output_tokens.flatten(), reduction="none")
        ce_sum = torch.where(m, ce.to(torch.float32), 0.0).sum()
        if not st["checked"]:
            with torch.no_grad():
                ref = Transformer.forward(self, input_tokens, priors, loss_mask, output_tokens,
                                          cumulative_sequence_lengths, override_window_size, initialize_scales)
            print("nt_distill: CE path check, stock %.6f vs kd-path %.6f" % (ref.item(), ce_sum.item()), flush=True)
            st["checked"] = True
        teacher = get_teacher(lf.device)
        with torch.no_grad():
            tl = teacher.compute_logits(**kw).view(-1, V).float()
            tlogp = F.log_softmax(tl / T, -1)
            tp = tlogp.exp()
            tce = torch.where(m, F.cross_entropy(tl, output_tokens.flatten(), reduction="none"), 0.0).sum()
        slogp = F.log_softmax(lf.float() / T, -1)
        kl = (tp * (tlogp - slogp)).sum(-1) * (T * T)
        kl_sum = torch.where(m, kl, 0.0).sum()
        v = torch.stack([ce_sum.detach(), kl_sum.detach(), tce, m.sum().to(torch.float32)]).double()
        st["acc"] = v if st["acc"] is None else st["acc"] + v
        st["n"] += 1
        if st["n"] % log_every == 0:
            c = st["acc"].tolist()
            rec = {"micro_batches": st["n"], "frac": round(_KD["frac"], 5), "alpha": a, "ce": c[0] / c[3],
                   "kl": c[1] / c[3], "teacher_ce": c[2] / c[3], "tok": int(c[3])}
            print("NT_KD " + json.dumps(rec), flush=True)
            with open(os.path.join(out_dir, "kd_log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["acc"] = None
        if a <= 0:
            return ce_sum + 0.0 * kl_sum
        return ce_sum + a * kl_sum

    def build_model(cj, phase, device, main):
        raw, cfg = orig_build(cj, phase, device, main)
        if phase == "qat" and not st.get("student"):
            raw.forward = types.MethodType(kd_forward, raw)
            st["student"] = True
            if main:
                print("nt_distill: KD forward installed on the student", flush=True)
        return raw, cfg

    rx3.build_model = build_model


def install(cfgj, distill=True):
    a = cfgj.get("arch") or {}
    if a.get("nt_loop"):
        install_loop()
    if distill and cfgj.get("nt_distill"):
        install_distill(cfgj)
