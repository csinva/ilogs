"""L-level weight quantizers (ternary and up), level schedules and code accounting for qat_train.py / train_scratch.py /
score_model.py. Nothing here runs unless --levels is given or a --cfg-set / --set expression uses WT(...) (sweeps/t01.txt).

Why a separate quantizer: upstream's 3-level branch (StretchedElasticQuant, WL(3)) deploys s x {-2/3, 0, 2/3} and starts
from s = max|w|, and upstream's generic branch (5+ levels) blocks the gradient of every weight beyond the last level. TQ
keeps the generic code convention for every L (code = clamp(round(w / s), qmin, qmax), deployed weight = s x code, one
bf16 scale per output row), so a ternary site is an int4 site whose codes are -1, 0, 1: the C++ int8 kernels and the
export run unchanged, and qat_extras (rate term, oscillation freezing, code entropy) works on it as is.

TQ options (WT(L, **opts) in --cfg-set / --set, or 'key=value' after ':' in --levels):
  ste        'clip' (default): the weight gradient passes where qmin - margin <= w / s <= qmax + margin (margin 0 =
             upstream's generic rule; 0.485 with L = 3 = StretchedElasticQuant's window); 'identity': passes everywhere
             (BitNet b1.58).
  margin     see ste.
  scale_mode 'lsq' (default): learned row scale with upstream's LSQ gradient; 'absmean': s = k x mean|w| of the row,
             recomputed in every forward and not learned (BitNet b1.58 is k = 1: 31% zeros on Gaussian rows; k = 1.53 is
             the MSE-optimal ternary step: 46% zeros).
  k          multiplier for 'absmean' (scale mode and init).
  init       scale fit used at scale initialisation and at every level switch: 'mse' (default; per row, grid search
             then Lloyd steps on ||w - s code||^2), 'absmean' (k x mean|w|), 'max' (upstream: max|w| / qmax).
TQ(15 levels, defaults except init='max') computes exactly what upstream's W4 computes (checked in the CPU smoke test).

--levels 'REGEX=SPEC[:opts]' (repeatable): every weight-quantized module whose name matches REGEX (e.g. '\\.mlp\\.',
  'mlp\\.down', 'blocks\\.', '.') follows SPEC = 'L' or 'L0@F0,L1@F1,...': from training fraction Fi on it has Li levels
  (L = 0: no weight quantization, the latent weight is used). At a switch the row scales are re-fitted (init rule) to the
  weights the model deployed just before the switch (the old quantizer's output), unless the level count is unchanged.
--level-blend B: after each switch the deployed weight is (1 - a) x old + a x new, a rising linearly from 0 to 1 over
  the next fraction B of the run (old = the previous quantizer with its scales frozen, or the latent weight; a switch to
  L = 0 is immediate). The blend must end before the run does; score_model.py --levels uses the last level of each SPEC.
  opts 'keep=1': the --init checkpoint already has the first level of SPEC at these sites (continued QAT of a ternary
  model), so its scales are kept (no re-fit, no blend at fraction 0).
The module must already have a weight quantizer (qat_train.py: every int4 site; train_scratch.py: give the site a
quantizer with --set, e.g. --set 'mlp_quantization=MQ(weight=W4, activation=None)').

level_code_stats(model): static entropy of the deployed codes with one adaptive model per level count (how a coder
with a bit tree per alphabet codes them); code_bytes x 1.0093 = coder bytes (qat_extras docstring). Scale bytes are
not included (2 B per output row, the same for every level count).
"""
import math
import re
from dataclasses import dataclass, fields, replace

import torch
from torch.autograd import Function

import pysrc.quantization as PQ
from pysrc.quantization import Quantization
from qat_compile_fix import bf16_round_op

OPT_TYPES = dict(ste=str, margin=float, scale_mode=str, k=float, init=str)  # TQ fields; --levels also takes keep=1


@dataclass(frozen=True, slots=True)
class TQ(Quantization):
    ste: str = 'clip'
    margin: float = 0.0
    scale_mode: str = 'lsq'
    k: float = 1.0
    init: str = 'mse'

    def __post_init__(self) -> None:
        assert self.buckets != 2 and self.buckets >= 0
        assert self.ste in ('clip', 'identity') and self.scale_mode in ('lsq', 'absmean') and self.init in ('mse', 'absmean', 'max')


def WT(L, **opts):
    return TQ(buckets=L, block_size=None, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32,
              scale_init='scaled_max', epsilon=None, **opts)


def set_env():
    """names for train_scratch.py --set expressions that configure quantizers (same as fxmodel.quant_cfg_fn's, without cfg)"""
    from dataclasses import replace as rep
    from pysrc.model import MatmulQuantization
    W4 = Quantization(buckets=15, block_size=None, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32,
                      scale_init='scaled_max', epsilon=None)
    A8 = Quantization(buckets=256, block_size=None, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32,
                      scale_init='scaled_mean', epsilon=None)
    return dict(Q=Quantization, MQ=MatmulQuantization, W4=W4, W8=rep(W4, buckets=255), A8=A8, torch=torch,
                WL=lambda L: rep(W4, buckets=L), WT=WT, TQ=TQ)


def is_tq(q):
    return isinstance(q, TQ)


class LevelQuantFn(Function):
    """upstream's generic QuantizeFunction (round, clamp, LSQ scale gradient) with TQ's straight-through window"""

    @staticmethod
    def forward(ctx, blocks, flat_scale, quant, return_ints):
        dt = blocks.dtype
        blocks = blocks.to(quant.arithmetic_dtype)
        scale = flat_scale.unsqueeze(0).unsqueeze(-1)
        scale = scale.to(quant.scale_dtype).type_as(blocks)
        scaled_blocks = blocks / scale
        quantized_blocks = scaled_blocks.round().clamp(quant.qmin, quant.qmax)
        ctx.save_for_backward(scaled_blocks)
        ctx.quant = quant
        if return_ints:
            return quantized_blocks.to(torch.int64)
        return (scale * quantized_blocks).to(dt)

    @staticmethod
    def backward(ctx, grad_out):
        (u,) = ctx.saved_tensors
        q = ctx.quant
        gd = grad_out.dtype
        grad_out = grad_out.to(q.arithmetic_dtype)
        too_small = u < q.qmin
        too_big = q.qmax < u
        within = too_small.logical_not().logical_and(too_big.logical_not())
        if q.ste == 'identity':
            grad_input = grad_out
        elif q.margin:
            grad_input = grad_out * ((u >= q.qmin - q.margin) & (u <= q.qmax + q.margin)).type_as(grad_out)
        else:
            grad_input = grad_out * within.type_as(grad_out)
        gs = (grad_out * (too_small.type_as(grad_out) * q.qmin + too_big.type_as(grad_out) * q.qmax
                          + within.type_as(grad_out) * (u.round() - u))).sum(0).sum(-1)
        gs = gs / math.sqrt(u.numel() * q.qmax)
        return grad_input.to(gd), gs.to(gd), None, None


def dyn_scale(q, blocks):
    """'absmean' row scale [n_blocks], rounded to the scale dtype; not differentiated"""
    s = q.k * blocks.detach().to(q.arithmetic_dtype).abs().mean((0, -1))
    s = s.clamp_min(1e-12)
    return bf16_round_op(s) if q.scale_dtype == torch.bfloat16 else s


def _quant(q, blocks, flat_scale, return_ints):
    """deployed weights (or int codes) of blocks [batch, n_blocks, block_size] under quantizer q"""
    if q.buckets == 0:
        assert not return_ints
        return blocks
    if is_tq(q):
        if q.scale_mode == 'absmean':
            flat_scale = dyn_scale(q, blocks)
        elif q.scale_dtype == torch.bfloat16:
            flat_scale = bf16_round_op(flat_scale)
        return LevelQuantFn.apply(blocks, flat_scale, q, return_ints)
    if q.scale_dtype == torch.bfloat16:
        flat_scale = bf16_round_op(flat_scale)
    return PQ.QuantizeFunction.apply(blocks, flat_scale, q, return_ints)


@torch.no_grad()
def fit_scale(q, ref):
    """row scales [n_blocks] for quantizer q fitted to ref [batch, n_blocks, block_size] by q.init"""
    x = ref.to(q.arithmetic_dtype)
    qm = max(q.qmax, 1)
    amax = x.abs().amax((0, -1))
    if q.init == 'max':
        s = amax / qm
    elif q.init == 'absmean' or q.scale_mode == 'absmean':
        s = q.k * x.abs().mean((0, -1))
    else:  # mse: best of a grid of steps between 2% and 100% of max / qmax, then Lloyd steps s = <w, c> / <c, c>
        best, s = None, amax / qm
        for f in torch.linspace(0.02, 1.0, 50).tolist():
            c = (x / (amax * f / qm).clamp_min(1e-30).view(1, -1, 1)).round().clamp(q.qmin, q.qmax)
            e = ((x - c * (amax * f / qm).view(1, -1, 1)) ** 2).sum((0, -1))
            if best is None:
                best, s = e, amax * f / qm
            else:
                s = torch.where(e < best, amax * f / qm, s); best = torch.minimum(best, e)
        for _ in range(20):
            c = (x / s.clamp_min(1e-30).view(1, -1, 1)).round().clamp(q.qmin, q.qmax)
            den = (c * c).sum((0, -1))
            s = torch.where(den > 0, (x * c).sum((0, -1)) / den.clamp_min(1), s)
    return s.clamp_min(1e-12)


_installed = None


def install():
    """wrap Quantize.forward / initialize_scale (after qat_compile_fix.apply, if that is used). Modules whose quantizer
    is not a TQ and that are not blending take the wrapped functions unchanged."""
    global _installed
    if _installed is not None:
        return
    prev_fwd, prev_init = PQ.Quantize.forward, PQ.Quantize.initialize_scale
    _installed = (prev_fwd, prev_init)

    def forward(self, input, initialize_scales_steps, return_ints):
        q = self.quant
        old_q = getattr(self, 'lv_old_q', None)
        if old_q is None and not is_tq(q):
            return prev_fwd(self, input, initialize_scales_steps, return_ints)
        blocks = self.reshape_input(input)
        if initialize_scales_steps is not None:
            self.initialize_scale(blocks, steps=initialize_scales_steps)
            return input
        new = _quant(q, blocks, self.scale.view(-1), return_ints)
        if old_q is not None and not return_ints:
            old = _quant(old_q, blocks, self.lv_old_scale, False)
            new = old + self.lv_lam.type_as(new) * (new - old)
        return new.view(input.shape)

    def initialize_scale(self, sample_blocks, steps):
        q = self.quant
        if not is_tq(q) or q.init == 'max':
            return prev_init(self, sample_blocks, steps)
        with torch.no_grad():
            if q.buckets:
                self.scale.copy_(fit_scale(q, sample_blocks).reshape(self.scale.shape).type_as(self.scale))

    PQ.Quantize.forward = forward
    PQ.Quantize.initialize_scale = initialize_scale


def _set_blend(qw, old_q, old_scale, lam):
    """blend state of a Quantize module: the old quantizer and, as non-persistent buffers (not in the state dict; seen
    by torch.compile as inputs), its frozen scales and the blend weight"""
    _clear_blend(qw)
    qw.lv_old_q = old_q
    qw.register_buffer('lv_old_scale', old_scale, persistent=False)
    qw.register_buffer('lv_lam', lam, persistent=False)


def _clear_blend(qw):
    if getattr(qw, 'lv_old_q', None) is not None:
        del qw.lv_old_scale, qw.lv_lam
    qw.lv_old_q = None


def sites(model):
    for n, m in model.named_modules():
        qw = getattr(m, 'quantize_weight', None)
        if qw is not None and hasattr(m, 'weight') and getattr(qw, 'quant', None) is not None:
            yield n, m, qw


def scaled(qw, b):
    """(w / s in code units, s [n_blocks, 1]) for the quantizers whose codes are not round(w / scale parameter):
    TQ with scale_mode 'absmean', and upstream's 3-level StretchedElasticQuant (codes round(1.5 clamp(w / s)), step s / 1.5)"""
    q = qw.quant
    if is_tq(q):
        s = (dyn_scale(q, b.unsqueeze(0)) if q.scale_mode == 'absmean' else qw.scale.data.view(-1).to(q.scale_dtype)).view(-1, 1).type_as(b)
        return b / s, s
    assert q.buckets == 3, 'code accounting of upstream StretchedElasticQuant is implemented for 3 levels only'
    s = qw.scale.data.view(-1, 1).to(q.scale_dtype).type_as(b)
    c = PQ._STRETCHED_ELASTIC_CLIP_VAL
    return (b / s).clamp(-c, c) * 1.5, s / 1.5


@torch.no_grad()
def sync_scales(model):
    """write the 'absmean' scales into the scale parameters (the saved state dict then holds the deployed scales)"""
    for _, m, qw in sites(model):
        q = qw.quant
        if is_tq(q) and q.scale_mode == 'absmean' and q.buckets:
            b = qw.reshape_input(m.weight.data)
            qw.scale.copy_(dyn_scale(q, b).reshape(qw.scale.shape).type_as(qw.scale))


@torch.no_grad()
def level_code_stats(model):
    import qat_extras
    groups = {}
    for n, m, qw in sites(model):
        q = qw.quant
        if q.buckets == 0:
            continue
        u, _ = qat_extras.scaled(m, qw)
        c = u.round().clamp(q.qmin, q.qmax)
        g = groups.setdefault(q.buckets, dict(hist=torch.zeros(q.buckets, dtype=torch.int64), mlp=0))
        g['hist'] += torch.bincount((c.flatten() - q.qmin).long(), minlength=q.buckets).cpu()
        g['mlp'] += m.weight.numel() if '.mlp.' in n else 0
    out, tot_b, tot_n = {}, 0.0, 0
    for L, g in sorted(groups.items()):
        h = g['hist']; n = int(h.sum()); p = h[h > 0].double() / n
        bits = float(-(p * p.log2()).sum())
        out[str(L)] = dict(weights=n, mlp_weights=g['mlp'], bits_per_weight=bits, bytes=n * bits / 8,
                           zero_frac=float(h[L // 2]) / n)
        tot_b += n * bits / 8; tot_n += n
    return dict(code_bytes=tot_b, code_weights=tot_n, code_bits_per_weight=8 * tot_b / max(1, tot_n), code_groups=out)


_SPEC = re.compile(r'^(.*?)=([0-9@.,e+-]+)(?::(.*))?$')


def parse_spec(spec):
    """'REGEX=L0@F0,L1@F1[:k=v,...]' -> (regex, [(F, L), ...], opts)"""
    mt = _SPEC.match(spec)
    assert mt, f'bad --levels spec {spec!r}'
    rx, rest, o = mt.groups()
    opts = {}
    for kv in (o.split(',') if o else []):
        k, _, v = kv.partition('=')
        opts[k] = int(v) if k == 'keep' else OPT_TYPES[k](v)
    ev = []
    for e in rest.split(','):
        L, _, f = e.partition('@')
        ev.append((float(f) if f else 0.0, int(L)))
    assert rx and ev == sorted(ev, key=lambda t: t[0]) and ev[0][0] == 0.0, f'bad --levels spec {spec!r} (fractions must rise from 0)'
    return rx, ev, opts


def _mk(qw_quant, L, opts):
    base = {f.name: getattr(qw_quant, f.name) for f in fields(Quantization)}
    return TQ(**dict(base, buckets=L), **{k: v for k, v in opts.items() if k != 'keep'})


def apply_final(model, specs):
    """for scoring a saved model: every matching site gets the last level of its SPEC (scales come from the checkpoint)"""
    install()
    for spec in specs:
        rx, ev, opts = parse_spec(spec)
        hit = [(n, qw) for n, _, qw in sites(model) if re.search(rx, n)]
        assert hit, f'--levels {spec!r} matches no weight-quantized module'
        for n, qw in hit:
            qw.quant = _mk(qw.quant, ev[-1][1], opts)
            assert qw.quant.buckets, 'the last level of a --levels spec must not be 0'


class Levels:
    """level schedule of a training run. step(frac) before each optimisation step applies the due switches and moves
    the blends; it returns True when the set of quantizers changed (the caller then recompiles)."""

    def __init__(self, model, specs, blend):
        install()
        self.blend = blend
        self.plan = []  # (site names, events, opts)
        self.S = {n: (m, qw) for n, m, qw in sites(model)}
        seen = set()
        for spec in specs:
            rx, ev, opts = parse_spec(spec)
            names = [n for n in self.S if re.search(rx, n)]
            assert names, f'--levels {spec!r} matches no weight-quantized module'
            assert not seen & set(names), f'--levels {spec!r} overlaps an earlier spec'
            seen |= set(names)
            assert ev[-1][1] != 0, 'the last level of a --levels spec must not be 0'
            assert ev[-1][0] + (blend if len(ev) > 1 or blend else 0) <= 1.0 + 1e-9, 'the last blend must end within the run'
            self.plan.append((names, ev, opts))
            print(f'levels {rx!r}: {len(names)} sites, {sum(self.S[n][0].weight.numel() for n in names)} weights, schedule {ev}, {opts}', flush=True)
        self.has_off = any(L == 0 for _, ev, _ in self.plan for _, L in ev)
        self.cur = [-1] * len(self.plan)   # index of the last applied event per spec
        self.f0 = [None] * len(self.plan)  # start fraction of the running blend per spec

    @torch.no_grad()
    def _switch(self, i, j, frac):
        names, ev, opts = self.plan[i]
        L = ev[j][1]
        blended = False
        for n in names:
            m, qw = self.S[n]
            old_q = qw.quant
            _clear_blend(qw)  # a switch ends a running blend
            blocks = qw.reshape_input(m.weight.data)
            old_scale = qw.scale.data.detach().clone().view(-1)
            new_q = _mk(old_q, L, opts)
            keep = j == 0 and opts.get('keep')  # the checkpoint is already at this level: its scales stay, no blend
            if L and L != old_q.buckets and not keep:
                ref = _quant(old_q, blocks, old_scale, False) if old_q.buckets else blocks
                qw.scale.copy_(fit_scale(new_q, ref).reshape(qw.scale.shape).type_as(qw.scale))
            qw.quant = new_q
            if self.blend > 0 and L and L != old_q.buckets and not keep:  # switching a site off (L = 0) is immediate
                _set_blend(qw, old_q, old_scale, torch.zeros((), device=m.weight.device))
                blended = True
        self.cur[i] = j
        self.f0[i] = frac if blended else None
        print(f'levels: {len(names)} sites -> {L} levels at fraction {frac:.4f}' + (f', blend over {self.blend}' if blended else ''), flush=True)

    def step(self, frac):
        changed = False
        for i, (names, ev, opts) in enumerate(self.plan):
            while self.cur[i] + 1 < len(ev) and frac >= ev[self.cur[i] + 1][0] - 1e-12:
                self._switch(i, self.cur[i] + 1, max(frac, ev[self.cur[i] + 1][0]))
                changed = True
            if self.f0[i] is not None:
                a = (frac - self.f0[i]) / self.blend
                if a >= 1.0:
                    for n in names:
                        _clear_blend(self.S[n][1])
                    self.f0[i] = None
                    changed = True
                    print(f'levels: blend of {len(names)} sites done at fraction {frac:.4f}', flush=True)
                else:
                    for n in names:
                        if getattr(self.S[n][1], 'lv_old_q', None) is not None:
                            self.S[n][1].lv_lam.fill_(max(a, 0.0))
        return changed

    def log(self):
        r = {}
        for i, (names, ev, opts) in enumerate(self.plan):
            r[f'levels_{i}'] = ev[self.cur[i]][1] if self.cur[i] >= 0 else -1
            if self.f0[i] is not None:
                qw = self.S[names[0]][1]
                r[f'blend_{i}'] = float(qw.lv_lam) if getattr(qw, 'lv_old_q', None) is not None else 1.0
        return r

    def finish(self, model):
        """end of training: no blend may be left (the saved model must be the plain quantized one)"""
        left = [n for n, (m, qw) in self.S.items() if getattr(qw, 'lv_old_q', None) is not None]
        assert not left, f'{len(left)} sites still blending at the end of the run'
        assert all(c == len(ev) - 1 for c, (_, ev, _) in zip(self.cur, self.plan)), 'level schedule not finished'
        sync_scales(model)

    # checkpoint state: plain numbers and tensors only (torch.load weights_only)
    def state_dict(self):
        old = {}
        for n, (m, qw) in self.S.items():
            oq = getattr(qw, 'lv_old_q', None)
            if oq is not None:
                old[n] = dict(L=oq.buckets, tq=is_tq(oq), opts={k: getattr(oq, k) for k in OPT_TYPES} if is_tq(oq) else {},
                              scale=qw.lv_old_scale.clone(), lam=float(qw.lv_lam))
        return dict(cur=list(self.cur), f0=list(self.f0), old=old)

    def load_state_dict(self, d):
        """on a freshly built model (config quantizers): re-create the quantizers of the checkpointed position. The
        scales are those of the checkpoint's model state, which the caller loads."""
        for i, (names, ev, opts) in enumerate(self.plan):
            self.cur[i], self.f0[i] = d['cur'][i], d['f0'][i]
            for n in names:
                m, qw = self.S[n]
                cfg_q = qw.quant
                if self.cur[i] >= 0:
                    qw.quant = _mk(cfg_q, ev[self.cur[i]][1], opts)
                o = d['old'].get(n)
                if o is not None:
                    oq = _mk(cfg_q, o['L'], o['opts']) if o['tq'] else replace(cfg_q, buckets=o['L'])
                    _set_blend(qw, oq, o['scale'].to(m.weight.device), torch.full((), o['lam'], device=m.weight.device))
