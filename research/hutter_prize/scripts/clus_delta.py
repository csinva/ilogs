"""Per-cluster deltas for fx2-cmix-T (report 01, cluster experiments; sweeps/c01*.txt). Off unless a script is given
--delta / --train-only / --articles.

Question: does a small set of extra or retrained parameters, used only on one cluster of articles, lower the loss on
that cluster by more than its bytes cost? This module adds the candidate deltas to a loaded model, freezes the rest,
and evaluates on article subsets.

Deltas (spec 'REGEX:KIND', REGEX searched in the module names of the model's CastedLinear / CastedEmbedding modules):
  lora=R   y = W x + B (A x), A: R x d_in (normal / sqrt(d_in)), B: d_out x R (zeros): the start is the loaded model
  bias     y = W x + b, b: d_out (zeros). On '^embedding$' this is one d_model vector added to every token embedding,
           i.e. a cluster embedding (it reaches every layer through the token embedding connections); on 'mlp\\.up$' it
           shifts which hidden units are active; on '^unembedding$' it is a logit bias.
The new parameters are registered on the module as lora_a / lora_b / delta_bias, so the names of the loaded weights do
not change and pysrc.optimizer sorts them as usual (2-D block parameters to Muon, the rest to AdamW).
In a QAT model the delta parameters are not quantized: their bytes are counted as if they were (optimistic).

freeze(model, REGEX): only parameters whose name matches REGEX stay trainable (e.g. 'lora_|delta_bias' for the deltas,
'blocks\\.5\\.mlp\\.' to retrain one MLP as a per-cluster replacement). trim(opt) drops frozen parameters from the
optimizers. delta_bytes: trainable parameters x 2 copies (matrices at the int4 weight coder's rate: baseline v1's, read
from results/v1.json when that file exists, else 3.8 bits; vectors at 16 bits). result.json records the rate used.
eval_sets: loss of the model on article subsets (ordered pass, eval mode).
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

import pysrc.model as M

_installed = False
VEC_BITS, COPIES = 16, 2
V1_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v1.json')
V1_KEYS = ('int4_bits_per_weight', 'bits_per_weight', 'coder_bits_per_weight', 'int4_bits')


def int4_bits():
    """(bits per int4 weight, source): the rate of baseline v1's weight coder if results/v1.json has it (first of
    V1_KEYS found anywhere in the file, between 1 and 4 bits), else the shipped coder's 3.8"""
    def find(o):
        if isinstance(o, dict):
            for k in V1_KEYS:
                if isinstance(o.get(k), (int, float)) and 1 < o[k] <= 4:
                    return float(o[k]), k
            for v in o.values():
                r = find(v)
                if r:
                    return r
        return None
    if os.path.exists(V1_JSON):
        r = find(json.load(open(V1_JSON)))
        if r:
            return r[0], f'v1.json:{r[1]}'
    return 3.8, 'default 3.8 (no v1 rate found)'


STREAM_TOKENS = 586215331  # predicted tokens of the whole stream
NATS_PER_MB = 0.0124  # nats/token of the whole stream per MB of S at pass-through 0.76 (report 01 Sec. 3.6)


def install():
    global _installed
    if _installed:
        return
    lin, emb = M.CastedLinear.forward, M.CastedEmbedding.forward

    def lin_forward(self, x, *a, **k):
        out = lin(self, x, *a, **k)
        la = getattr(self, 'lora_a', None)
        if la is not None:
            out = out + F.linear(F.linear(x, la.type_as(x)), self.lora_b.type_as(x))
        db = getattr(self, 'delta_bias', None)
        if db is not None:
            out = out + db.type_as(out)
        return out

    def emb_forward(self, x, *a, **k):
        out = emb(self, x, *a, **k)
        db = getattr(self, 'delta_bias', None)
        if db is not None:
            out = out + db.type_as(out)
        return out

    M.CastedLinear.forward = lin_forward
    M.CastedEmbedding.forward = emb_forward
    _installed = True


def add(model, specs, seed=0):
    """add the deltas of specs (list of 'REGEX:lora=R' / 'REGEX:bias') to model; returns [(module name, kind, params)]"""
    install()
    g = torch.Generator().manual_seed(1000 + seed)
    done, seen = [], set()
    for spec in specs:
        rx, _, kind = spec.rpartition(':')
        hit = 0
        for name, mod in model.named_modules():
            if not isinstance(mod, (M.CastedLinear, M.CastedEmbedding)) or not re.search(rx, name):
                continue
            hit += 1
            if (id(mod), kind.split('=')[0]) in seen:  # a shared module is listed under every layer that uses it
                continue
            seen.add((id(mod), kind.split('=')[0]))
            w = mod.weight
            if kind.startswith('lora='):
                assert isinstance(mod, M.CastedLinear), f'lora on {name}: not a linear layer'
                r = int(kind[5:])
                d_out, d_in = w.shape
                mod.lora_a = torch.nn.Parameter((torch.randn(r, d_in, generator=g) / d_in ** 0.5).to(w))
                mod.lora_b = torch.nn.Parameter(torch.zeros(d_out, r).to(w))
                done.append((name, kind, r * (d_in + d_out)))
            elif kind == 'bias':
                d_out = w.shape[1] if isinstance(mod, M.CastedEmbedding) else w.shape[0]
                mod.delta_bias = torch.nn.Parameter(torch.zeros(d_out).to(w))
                done.append((name, kind, d_out))
            else:
                raise ValueError(f'unknown delta kind {kind!r}')
        assert hit, f'--delta {spec!r} matches no module'
    return done


def freeze(model, regex):
    """only parameters whose name matches regex stay trainable; returns their names"""
    names = []
    for n, q in model.named_parameters():
        q.requires_grad_(bool(re.search(regex, n)))
        if q.requires_grad:
            names.append(n)
    assert names, f'--train-only {regex!r} matches no parameter'
    return names


def trim(opt):
    """drop frozen parameters from both optimizers (their weight decay would otherwise still need a gradient check)"""
    for o in (opt.second_order, opt.adamw):
        for g in o.param_groups:
            g['params'] = [q for q in g['params'] if q.requires_grad]


def delta_stats(model):
    """trainable parameters and their bytes as a per-cluster delta (x2 copies)"""
    tr = [q for q in model.parameters() if q.requires_grad]
    n = sum(q.numel() for q in tr)
    rate, src = int4_bits()
    bits = sum(q.numel() * (rate if q.dim() >= 2 else VEC_BITS) for q in tr)
    return dict(trainable_params=n, delta_bytes=bits / 8 * COPIES, int4_bits=rate, int4_bits_source=src, all_trainable=len(tr) == sum(1 for _ in model.parameters()))


def set_name(path):
    return os.path.basename(path).removesuffix('.npy')


def parse_sets(train_file, eval_specs):
    """[(name, file or None)]: --eval-articles NAME=FILE / FILE / 'all' entries, default the training subset"""
    sets = []
    for s in eval_specs:
        name, eq, f = s.partition('=')
        if not eq:
            name, f = (set_name(s), s) if s != 'all' else ('all', '')
        sets.append((name, f or None))
    if not sets:
        sets = [(set_name(train_file) if train_file else 'all', train_file or None)]
    return sets


def eval_sets(model, kw, sets, dev, pack, workers, fwd=None):
    """{name: nats, tokens, nats_per_token} of model (left in eval mode) on each article set, ordered pass"""
    import fastloader
    if fwd is None:
        fwd = lambda mb: model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                               cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    model.eval()
    out = {}
    for name, f in sets:
        k = dict(kw, epochs=1)
        k.pop('articles_file', None)
        if f:
            k['articles_file'] = f
        it = iter(fastloader.ProcessLoader(k, dev, pack=pack, workers=workers, slots=2 * workers, ordered=True))
        nats, n = 0.0, 0
        try:
            with torch.inference_mode():
                for batch in it:
                    for mb in batch.micro_batches:
                        nats += float(fwd(mb))
                        n += int(mb.loss_mask.sum())
        finally:
            it.close()
        out[name] = dict(nats=nats, tokens=n, nats_per_token=nats / max(n, 1))
        print(f'eval {name}: {nats / max(n, 1):.5f} nats/token on {n} tokens', flush=True)
    return out


def summary(evals, evals_init, stats):
    """paired gain on every eval set and the net MB of S if the stream were tiled with clusters like the first set:
    delta bytes / token share of the set - gain / 0.0124 (negative = saves bytes; before any control is subtracted)"""
    res = dict(evals=evals, evals_init=evals_init, **stats)
    if evals_init:
        res['gain'] = {k: evals_init[k]['nats_per_token'] - v['nats_per_token'] for k, v in evals.items() if k in evals_init}
        k0 = next(iter(evals))
        if k0 in res['gain']:
            share = evals[k0]['tokens'] / STREAM_TOKENS
            res['net_mb_tiled'] = stats['delta_bytes'] / share / 1e6 - res['gain'][k0] / NATS_PER_MB
    return res
