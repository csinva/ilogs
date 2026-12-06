"""Optional parts of qat_train.py for the int4 quantization gap (report 01 Sec. 5.3), all off by default.

Why: in q02_e16_lrh 51.6% of the unclipped latent weights sit within 0.05 code units of a rounding boundary (10% if
uniform) and 14.8% of the codes differ after 4 more epochs at lr <= 2.5e-6 (q03_ctrl): the oscillation pattern of
Nagel et al. 2022 (Overcoming Oscillations in QAT). For such a weight the deployed level is where the oscillation stopped.

  --osc-freeze A:B   oscillation freezing (Nagel Alg. 1). Per weight: f = EMA (momentum --osc-ema) of "the code changed in
                     the direction opposite to its previous change"; a weight with f above the threshold (cosine from A at
                     the start to B at the end) is frozen at round(EMA of its codes) and re-set to code x scale after every step.
  --freeze-bias T    rate-aware tie break when freezing: the rounding threshold of the EMA code moves by T toward the level
                     that costs fewer bits under the current pooled code histogram (0 = plain rounding).
  --osc-damp R       oscillation damping: adds the gradient of ||w - s round(w / s)||^2 (in-range weights), rescaled per
                     tensor to R x the RMS of the loss gradient, R ramped from 0 by a cosine over the run.
  --rate-lambda L    rate term: L x bits of the int4 codes, L in nats/token per weight bit (true exchange rate at pass-through
                     0.76 and two copies: 2 x 0.0124 / 8e6 = 3.1e-9). Bits = -log2 of the pooled code histogram (what the
                     FX2TFWC2 coder reaches: one adaptive model for all int4 codes), linear between adjacent levels, so
                     d bits / d (w / s) = bits[ceil] - bits[floor]; gradients go to the latent weights and to the row scales
                     (with upstream's LSQ scale factor 1 / sqrt(numel x qmax)).
  --ema-decay D      also keep an EMA (decay D per step) of every parameter from fraction --ema-start of the run;
                     qat_train.py saves it as model_ema.tch next to model.tch and scores both (tag suffix _ema)
  --swa-frac F       average every parameter over the last fraction F of the steps and save the average (rounding the
                     averaged latent weight is a duty-cycle vote for a weight that sits on a boundary).
  --osc-log          only track and log the oscillation statistics (for a control).

int4_code_stats(model): pooled static entropy of the codes. On models/6m-q4-fp32.tch: 3.7860 bits/weight = 2,777,440 B;
the real coder spends 2,803,286 B on the same codes (3.8212 bits; emulation of the shipped .tfwc2, weight_sym/common.cost),
0.93% more, because its 11-bit shift-5 probabilities adapt too fast for i.i.d. codes (weight_sym/s5_coder_rate.py).
qat_train.py's weight_bytes is nominal (log2(15) bits per weight) and does not move with the code distribution, so
compare runs by int4_code_bytes (x 1.0093 for coder bytes).

CLI (CPU): python qat_extras.py CHECKPOINT [...]   prints the code statistics of state dicts (15 levels assumed)
"""
import math
import torch


def sites(model):
    """(name, module, Quantize) of every weight-quantized module (those pysrc.model.parameter_counts_by_precision counts)"""
    for n, m in model.named_modules():
        qw = getattr(m, 'quantize_weight', None)
        if qw is not None and hasattr(m, 'weight') and getattr(qw, 'quant', None) is not None:
            yield n, m, qw


def scaled(m, qw):
    """w / s as QuantizeFunction.forward computes it: [n_blocks, block_size] and the bf16-rounded scale [n_blocks, 1]"""
    assert qw.quant.epsilon is None
    b = qw.reshape_input(m.weight.data)[0].to(qw.quant.arithmetic_dtype)
    if getattr(qw.quant, 'scale_mode', 'lsq') != 'lsq' or (qw.quant.buckets in (3, 4) and not hasattr(qw.quant, 'ste')):
        import qat_levels  # computed scales (TQ 'absmean') and upstream's 3-level StretchedElasticQuant codes
        return qat_levels.scaled(qw, b)
    s = qw.scale.data.view(-1, 1).to(qw.quant.scale_dtype).type_as(b)
    return b / s, s


def _entropy(hist):
    p = hist[hist > 0].double() / hist.sum()
    return float(-(p * p.log2()).sum())


def _stats(us):
    """us: list of (w / s, qmin, qmax); codes pooled by value (code -128..127)"""
    hist = torch.zeros(256, dtype=torch.int64)
    near = n_in = 0
    for u, lo, hi in us:
        c = u.round().clamp(lo, hi)
        hist += torch.bincount((c.flatten() + 128).long(), minlength=256).cpu()
        inr = (u > lo) & (u < hi)
        near += int((((u - c).abs() > 0.45) & inr).sum()); n_in += int(inr.sum())
    n = int(hist.sum()); h = _entropy(hist)
    return dict(int4_weights=n, int4_bits_per_weight=h, int4_code_bytes=n * h / 8, boundary_frac=near / max(1, n_in),
                zero_frac=float(hist[128]) / n)


def int4_code_stats(model):
    return _stats([(scaled(m, qw)[0], qw.quant.qmin, qw.quant.qmax) for _, m, qw in sites(model)])


def int4_code_stats_sd(sd, qmax=7):
    sd = {k.removeprefix('_orig_mod.'): v for k, v in sd.items()}
    us = []
    for k, v in sd.items():
        sk = k[:-6] + 'quantize_weight.scale'
        if k.endswith('.weight') and sk in sd:
            s = sd[sk].float().to(torch.bfloat16).float().view(-1, 1)
            us.append((v.float().view(s.shape[0], -1) / s, -qmax, qmax))
    return _stats(us)


class Extras:
    def __init__(self, model, args):
        self.a, self.model, self.S = args, model, list(sites(model))
        self.thr = None
        if args.osc_freeze:
            t = [float(x) for x in args.osc_freeze.split(':')]
            self.thr = (t[0], t[-1])
        self.track = bool(self.thr or args.osc_log)
        self.st = []
        if self.track:
            for _, m, qw in self.S:
                c = scaled(m, qw)[0].round().clamp(qw.quant.qmin, qw.quant.qmax)
                self.st.append(dict(prev=c.to(torch.int8), dirn=torch.zeros_like(c, dtype=torch.int8), freq=torch.zeros_like(c),
                                    ema=c.clone(), frozen=torch.zeros_like(c, dtype=torch.bool), fval=torch.zeros_like(c)))
        self.swa, self.swa_n = None, 0
        self.ema, self.ema_n = None, 0
        self.acc = dict(flip=0.0, osc=0.0, n=0)
        self.last = {}
        self.n_w = sum(m.weight.numel() for _, m, _ in self.S)

    # ---- bit cost of every code under the pooled histogram (one table per level count)
    def _bits(self, us):
        tabs = {}
        for (u, s), (_, m, qw) in zip(us, self.S):
            q = qw.quant
            h = torch.bincount((u.round().clamp(q.qmin, q.qmax) - q.qmin).flatten().long(), minlength=q.buckets)
            tabs[q.buckets] = tabs.get(q.buckets, 0) + h
        out = {}
        for L, h in tabs.items():
            p = (h.double() + 1) / (h.sum() + L)
            out[L] = (-p.log2()).float()
        self.last['bits_per_weight'] = float(sum(_entropy(h) * float(h.sum()) for h in tabs.values()) / self.n_w)
        return out

    @torch.no_grad()
    def pre_step(self, frac, unmasked, gas):
        """after the backward passes of a step, before opt.step(): add the rate and damping gradients.
        The loss gradient in .grad is that of (sum of nats over the step's unmasked tokens) / gas."""
        a = self.a
        if not (a.rate_lambda or a.osc_damp):
            return
        us = [scaled(m, qw) for _, m, qw in self.S]
        if a.rate_lambda:
            bits = self._bits(us); k = a.rate_lambda * unmasked / gas
            for (u, s), (_, m, qw) in zip(us, self.S):
                q = qw.quant; b = bits[q.buckets]
                lo = u.floor().clamp(q.qmin, q.qmax - 1).long() - q.qmin
                g = torch.where((u >= q.qmin) & (u <= q.qmax), b[lo + 1] - b[lo], 0.0)  # bits per code unit
                m.weight.grad.add_((k * g / s).view_as(m.weight).to(m.weight.grad.dtype))
                gs = (g * (-u / s)).sum(-1) * (k / math.sqrt(u.numel() * q.qmax))
                if qw.scale.grad is not None:
                    qw.scale.grad.add_(gs.view_as(qw.scale).to(qw.scale.grad.dtype))
        if a.osc_damp:
            r = a.osc_damp * (1 - math.cos(math.pi * min(frac, 1.0))) / 2
            for (u, s), (_, m, qw) in zip(us, self.S):
                q = qw.quant
                d = torch.where((u > q.qmin) & (u < q.qmax), (u - u.round()) * s, 0.0)  # w - s round(w / s)
                gr = m.weight.grad
                gr.add_((d * (r * gr.norm() / d.norm().clamp_min(1e-30))).view_as(gr).to(gr.dtype))

    def _threshold(self, frac):
        a, b = self.thr
        return b + (a - b) * (1 + math.cos(math.pi * min(frac, 1.0))) / 2

    @torch.no_grad()
    def post_step(self, frac):
        """after opt.step(): oscillation statistics, freezing, re-projection of frozen weights, parameter averaging"""
        a = self.a
        if self.track:
            us = [scaled(m, qw) for _, m, qw in self.S]
            bits = self._bits(us) if (self.thr and a.freeze_bias) else None
            thr = self._threshold(frac) if self.thr else None
            flip = osc = hi = fr = 0
            for (u, s), (_, m, qw), st in zip(us, self.S, self.st):
                q = qw.quant
                c = u.round().clamp(q.qmin, q.qmax).to(torch.int8)
                ch = c != st['prev']; d = (c - st['prev']).sign()
                o = ch & (st['dirn'] != 0) & (d != st['dirn'])
                st['freq'].lerp_(o.type_as(st['freq']), a.osc_ema)
                st['dirn'] = torch.where(ch, d, st['dirn']); st['prev'] = c
                st['ema'].lerp_(c.type_as(st['ema']), a.osc_ema)
                flip += int(ch.sum()); osc += int(o.sum())
                if thr is not None:
                    new = (st['freq'] > thr) & ~st['frozen']
                    if new.any():
                        e = st['ema']
                        fl = e.floor().clamp(q.qmin, q.qmax - 1)
                        t = 0.5
                        if bits is not None:
                            b = bits[q.buckets]; i = fl.long() - q.qmin
                            t = 0.5 + a.freeze_bias * (b[i + 1] - b[i]).sign()
                        v = (fl + (e - fl > t).type_as(e)).clamp(q.qmin, q.qmax)
                        st['fval'] = torch.where(new, v, st['fval']); st['frozen'] |= new
                    w = qw.reshape_input(m.weight.data)[0]
                    w.copy_(torch.where(st['frozen'], (st['fval'] * s).type_as(w), w))
                    st['prev'] = torch.where(st['frozen'], st['fval'].to(torch.int8), st['prev'])
                    hi += int((st['freq'] > thr).sum()); fr += int(st['frozen'].sum())
            self.acc['flip'] += flip / self.n_w; self.acc['osc'] += osc / self.n_w; self.acc['n'] += 1
            if thr is not None:
                self.last.update(frozen=fr / self.n_w, osc_thr=thr)
        if a.swa_frac and frac >= 1 - a.swa_frac - 1e-9:
            ps = [p.data for p in self.model.parameters()]
            if self.swa is None:
                self.swa = [p.clone() for p in ps]
            else:
                for avg, p in zip(self.swa, ps):
                    avg.add_((p - avg) / (self.swa_n + 1))
            self.swa_n += 1
        if getattr(a, 'ema_decay', 0) and frac >= a.ema_start - 1e-9:
            ps = [p.data for p in self.model.parameters()]
            if self.ema is None:
                self.ema = [p.detach().float().clone() for p in ps]
            else:
                for e, p in zip(self.ema, ps):
                    e.lerp_(p.float(), 1 - a.ema_decay)
            self.ema_n += 1

    def log(self):
        r = dict(self.last)
        if self.acc['n']:
            r.update(flips_per_step=self.acc['flip'] / self.acc['n'], osc_per_step=self.acc['osc'] / self.acc['n'])
            self.acc = dict(flip=0.0, osc=0.0, n=0)
        return r

    @torch.no_grad()
    def finalize(self):
        """before the model is saved: averaged parameters in, frozen weights at code x (averaged) scale"""
        if self.swa is not None:
            for avg, p in zip(self.swa, self.model.parameters()):
                p.data.copy_(avg)
        if self.thr:
            for (_, m, qw), st in zip(self.S, self.st):
                _, s = scaled(m, qw)
                w = qw.reshape_input(m.weight.data)[0]
                w.copy_(torch.where(st['frozen'], (st['fval'] * s).type_as(w), w))
        return dict(swa_steps=self.swa_n, ema_steps=self.ema_n, frozen_frac=self.last.get('frozen', 0.0))

    @torch.no_grad()
    def ema_state_dict(self):
        """state dict of the model with the EMA parameters in place of the final ones (buffers as in the model)"""
        sd = {k: v.clone() for k, v in self.model.state_dict().items()}
        for (n, p), e in zip(self.model.named_parameters(), self.ema):
            sd[n] = e.to(p.dtype)
        return sd

    def state_dict(self):
        return dict(st=self.st, swa=self.swa, swa_n=self.swa_n, last=self.last, ema=self.ema, ema_n=self.ema_n)

    def load_state_dict(self, d):
        self.st, self.swa, self.swa_n, self.last = d['st'], d['swa'], d['swa_n'], d['last']
        self.ema, self.ema_n = d.get('ema'), d.get('ema_n', 0)


if __name__ == '__main__':
    import json, sys
    for path in sys.argv[1:]:
        sd = torch.load(path, map_location='cpu', weights_only=False)
        print(path, json.dumps(int4_code_stats_sd(sd.get('model', sd))))
