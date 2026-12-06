"""Quantization-aware training of fx2-cmix-T from a bf16 checkpoint (upstream's quantize recipe), with variants.

Model: training_recipes.quantize's config (int4 weights with 15 levels, 8-bit activations, bf16 activations, fp32
master weights) with --cfg-set overrides evaluated with these names in scope: Q (pysrc.quantization.Quantization),
MQ (pysrc.model.MatmulQuantization), W4 / W8 (15 / 255-level weight quantization), A8 (256-level activations),
torch, cfg (the recipe's config). Examples:
  --cfg-set 'unembedding_quantization=MQ(weight=W8, activation=A8)'     (mixed precision: int8 head)
  --cfg-set 'mlp_quantization=MQ(weight=W4, activation=None)'           (no activation quantization in the MLPs)
The weights (--init, default models/6m.tch; or a QAT checkpoint such as models/6m-q4-fp32.tch, whose scales are kept)
are loaded non-strictly as the recipe does, then the missing quantization scales are initialised as pysrc.train.initialize_scales does (1 step for the weights, then 256 steps of activation statistics,
on the first batches; training then starts from the first batch again).
Training: upstream's optimizer (Muon + AdamW, lr --lr, wd 0.1 / 0.01), learning-rate multiplier cosine from
--warmup-mult to 1 over the run (the recipe's schedule: warmup_epochs = epochs), --epochs over --data.
--distill A: loss = (1 - A) cross entropy + A KL(teacher || student) with the bf16 teacher --teacher (train_6m config),
on the same positions.
Speed: torch.compile with qat_compile_fix 'pre' (exact; upstream could not compile QAT), fastloader.ProcessLoader,
pack 2, no checkpointing, batched Muon. Resumable: <out>/ckpt.pt every --ckpt-every steps.
Writes <out>/model.tch (state dict of the quantize config, loadable by the cooldown recipe with the same --cfg-set),
<out>/train.jsonl, <out>/result.json (args, bytes of the deployed weights from pysrc.model.transformer_parameter_counts).
Cluster experiments (off by default; clus_delta.py, sweeps/c01*.txt): --articles, --eval-articles, --eval-init, --delta
and --train-only as in train_scratch.py. The article sets are scored in this process with the training config (bf16
activations; the cooldown recipe that --score uses has fp32 activations), before and after training, so the gain is
paired. Delta parameters are left unquantized here (their bytes are counted as int4).
Run from the upstream work dir:  python qat_train.py --data DIR --out DIR [--epochs E] [--cfg-set k=expr ...]
"""
import argparse, dataclasses, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qat_compile_fix
qat_compile_fix.apply(['pre'])
import fastloader, fastpath
from fxmodel import load_recipe_model, quant_cfg_fn, recipe_config
import pysrc.model as M
import pysrc.optimizer as O
from pysrc.model import InitializeScales, MatmulQuantization, Transformer
from pysrc.quantization import Quantization
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--init', default='models/6m.tch')
p.add_argument('--cfg-set', action='append', default=[])
p.add_argument('--horizon', type=float, default=0, help='schedule and data length in epochs (default ceil(--epochs)); with --epochs < --horizon the run stops early inside the longer schedule and another run can resume it with --resume-from (seed screens)')
p.add_argument('--data-seed', type=int, default=0, help='seed of the epoch permutations (0 = upstream order)')
p.add_argument('--resume-from', default='', help='start from this ckpt.pt (another run stopped early with the same --horizon) when --out has none')
p.add_argument('--epochs', type=float, default=8)
p.add_argument('--lr', type=float, default=2.5e-6)
p.add_argument('--warmup-mult', type=float, default=10.0)
p.add_argument('--final-mult', type=float, default=1.0)
p.add_argument('--sched', default='cos', choices=['cos', 'wsd', 'linear'], help='after warmup: cos = cosine warmup-mult -> final-mult; linear = linear warmup-mult -> final-mult; wsd = hold warmup-mult, then decay to final-mult over the last --decay-frac')
p.add_argument('--decay-frac', type=float, default=0.2, help='wsd: fraction of the run spent decaying')
p.add_argument('--decay-shape', default='sqrt', choices=['sqrt', 'linear'], help='wsd decay: 1-sqrt (Hagele et al. 2024) or linear')
p.add_argument('--warmup-frac', type=float, default=0.0, help='linear warmup from 0 over this fraction (continued QAT: fresh optimizer state)')
p.add_argument('--init-steps', type=int, default=256)
p.add_argument('--distill', type=float, default=0.0)
p.add_argument('--teacher', default='models/6m.tch')
p.add_argument('--pack', type=int, default=2)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--ckpt-every', type=int, default=500)
p.add_argument('--log-every', type=int, default=50)
p.add_argument('--no-compile', action='store_true')
p.add_argument('--clamp-latent', type=float, default=0, help='on a fresh start, clamp every quantized weight to +-K steps of its kept scale (K=7 with a wider grid keeps the 15-level function exactly)')
p.add_argument('--scale-mult', action='append', default=[], help="REGEX=F: on a fresh start, multiply every *.quantize_weight.scale whose name matches REGEX by F (re-fit the kept 15-level steps to fewer levels)")
p.add_argument('--rate-lambda', type=float, default=0.0, help='qat_extras: rate term, nats/token per int4 weight bit (true exchange rate 3.1e-9)')
p.add_argument('--osc-freeze', default='', help="qat_extras: 'A:B' freeze weights whose oscillation frequency exceeds a threshold annealed from A to B")
p.add_argument('--osc-ema', type=float, default=0.02, help='qat_extras: EMA momentum of the oscillation frequency and of the codes')
p.add_argument('--freeze-bias', type=float, default=0.0, help='qat_extras: shift the rounding threshold of a frozen weight by this much toward the cheaper code')
p.add_argument('--osc-damp', type=float, default=0.0, help='qat_extras: oscillation damping, final RMS relative to the loss gradient per tensor')
p.add_argument('--osc-log', action='store_true', help='qat_extras: only log oscillation statistics')
p.add_argument('--ema-decay', type=float, default=0.0, help='qat_extras: keep an EMA of the parameters (decay per step); saved as model_ema.tch and scored too')
p.add_argument('--ema-start', type=float, default=0.5, help='fraction of the run where the EMA starts')
p.add_argument('--swa-frac', type=float, default=0.0, help='qat_extras: save the average of the parameters over this last fraction of the steps')
p.add_argument('--levels', action='append', default=[], help="qat_levels: 'REGEX=L' or 'REGEX=L0@F0,L1@F1[:opts]' weight levels (3 = ternary) of the matching sites, with a schedule over the run")
p.add_argument('--level-blend', type=float, default=0.0, help='qat_levels: after each level switch, blend from the old to the new quantizer over this fraction of the run')
p.add_argument('--score', action='store_true', help='at the end, score <out>/model.tch on --data with the cooldown recipe (score_model.py)')
p.add_argument('--articles', default='', help='clusters: train on these articles only (.npy of indices into article-boundaries.int32)')
p.add_argument('--eval-articles', action='append', default=[], help="clusters: final evaluation on these article sets, 'FILE', 'NAME=FILE' or 'all' (repeatable; default the training set)")
p.add_argument('--eval-init', action='store_true', help='clusters: also evaluate the sets before training (paired gain in result.json)')
p.add_argument('--delta', action='append', default=[], help="clus_delta: 'REGEX:lora=R' or 'REGEX:bias' on the matching linear / embedding modules")
p.add_argument('--train-only', default='', help='clus_delta: only parameters whose name matches this regex are trained')
args = p.parse_args()
HZ = int(math.ceil(args.horizon or args.epochs)); assert args.epochs <= HZ
os.makedirs(args.out, exist_ok=True)
clus = bool(args.articles or args.eval_articles or args.eval_init or args.delta or args.train_only)
torch.manual_seed(0)
dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
import torch._inductor.config as ic
ic.emulate_precision_casts = True

cfg_fn = quant_cfg_fn(args.cfg_set)


CK = f'{args.out}/ckpt.pt'
ck = (torch.load(CK, map_location=dev) if args.ckpt_every and os.path.exists(CK)
      else torch.load(args.resume_from, map_location=dev) if args.resume_from else None)
model = load_recipe_model('training_recipes.quantize', args.init, dev, cfg_fn=cfg_fn)  # non-strict, as the recipe
model.train()
teacher = None
if args.distill > 0:
    teacher = Transformer(recipe_config('training_recipes.train_6m')).to(dev)
    teacher.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in torch.load(args.teacher, map_location=dev).items()})
    teacher.eval().requires_grad_(False)

kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True,
          epochs=HZ, data_seed=args.data_seed, micro_batch_tokens=131072, gradient_accumulation_steps=8,
          max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1)
if args.articles:
    kw['articles_file'] = args.articles
stop_frac = args.epochs / HZ


def fwd(m, mb, **k):
    return m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
             cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None, **k)


init_sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(args.init, map_location=dev).items()}
loaded_scales = {n for n, _ in model.named_parameters() if n.endswith('.scale') and n in init_sd
                 and init_sd[n].shape == dict(model.named_parameters())[n].shape}
n_scales = sum(1 for n, _ in model.named_parameters() if n.endswith('.scale'))
if not ck and len(loaded_scales) < n_scales:  # quantization scales: pysrc.train.initialize_scales (weights first, then activations), eager
    t0 = time.perf_counter()
    init_it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=args.workers, slots=2 * args.workers))
    with torch.no_grad():
        b = next(init_it)
        fwd(model, b.micro_batches[0], initialize_scales=InitializeScales(weight_steps=1, activation_steps=None))
        isc = InitializeScales(weight_steps=None, activation_steps=args.init_steps * 8)
        for _ in range(args.init_steps):
            b = next(init_it)
            for mb in b.micro_batches:
                fwd(model, mb, initialize_scales=isc)
    init_it.close()
    with torch.no_grad():  # scales the --init checkpoint already has (a QAT checkpoint) are kept, not re-initialised
        for n, q in model.named_parameters():
            if n in loaded_scales:
                q.copy_(init_sd[n])
    print(f'scales initialised in {time.perf_counter() - t0:.0f} s ({len(loaded_scales)} kept from --init)', flush=True)
if not ck and args.clamp_latent:
    with torch.no_grad():
        nq = 0
        for mn, m in model.named_modules():
            qw = getattr(m, 'quantize_weight', None)
            if qw is None or not hasattr(m, 'weight'):
                continue
            blocks = qw.reshape_input(m.weight.data)
            sc = qw.scale.view(1, -1, 1).to(qw.quant.scale_dtype).type_as(blocks)
            m.weight.data.copy_(((blocks / sc).clamp(-args.clamp_latent, args.clamp_latent) * sc).view(m.weight.shape))
            nq += 1
        print(f'clamp-latent +-{args.clamp_latent}: {nq} weight tensors', flush=True)
if not ck and args.scale_mult:
    import re
    with torch.no_grad():
        for spec in args.scale_mult:
            rx, _, f = spec.rpartition('=')
            hit = [n for n, q in model.named_parameters() if n.endswith('quantize_weight.scale') and re.search(rx, n)]
            for n, q in model.named_parameters():
                if n in hit:
                    q.mul_(float(f))
            print(f'scale-mult {rx!r} x{f}: {len(hit)} weight scales', flush=True)


def sched(f):
    f = min(f / (1.0 if args.horizon else stop_frac), 1.0)  # --horizon: the schedule spans the horizon
    if f < args.warmup_frac:
        return args.warmup_mult * f / args.warmup_frac
    f = (f - args.warmup_frac) / (1 - args.warmup_frac)
    if args.sched == 'linear':
        t = 1 - f
    elif args.sched == 'wsd':
        d = max(0.0, (f - (1 - args.decay_frac)) / args.decay_frac)
        t = 1 - (math.sqrt(d) if args.decay_shape == 'sqrt' else d)
    else:
        t = (math.cos(f * math.pi) + 1) / 2
    return t * args.warmup_mult + (1 - t) * args.final_mult


ocfg = OptimizerConfig(learning_rate_multiplier_schedule=sched,
                       second_order_config=MuonConfig(base_learning_rate=args.lr, weight_decay=0.1, momentum=0.95,
                                                      adjust_lr_fn='match_rms_adamw'),
                       adamw_config=AdamWConfig(base_learning_rate=args.lr, weight_decay=0.01, betas=(0.95, 0.99)))
delta_list, evals_init = [], None
if clus:  # deltas are added after the scales are initialised (the init passes run the plain model)
    import clus_delta
    delta_list = clus_delta.add(model, args.delta) if args.delta else []
    model.to(dev)
    if args.train_only:
        print(f'training only {len(clus_delta.freeze(model, args.train_only))} parameter tensors', flush=True)
opt = O.make_optimizers(model, ocfg)
fastpath.use_batched_muon(opt)
if clus:
    clus_delta.trim(opt)
    eval_names = clus_delta.parse_sets(args.articles, args.eval_articles)
    EI = f'{args.out}/eval_init.json'
    if args.eval_init:
        if os.path.exists(EI):
            evals_init = json.load(open(EI))
        else:
            evals_init = clus_delta.eval_sets(model, kw, eval_names, dev, args.pack, max(args.workers, 6), fwd=lambda mb: fwd(model, mb))
            json.dump(evals_init, open(EI, 'w'))
            model.train()
start_step = 0
prev_elapsed = 0.0
if ck:
    model.load_state_dict(ck['model']); opt.second_order.load_state_dict(ck['muon']); opt.adamw.load_state_dict(ck['adamw'])
    start_step, prev_elapsed = ck['step'], ck['elapsed_s']
    print(f'resumed from step {start_step}', flush=True)
lv = None
if args.levels:  # level schedule (qat_levels): switches due at fraction 0 are applied here, before the first step
    import qat_levels
    lv = qat_levels.Levels(model, args.levels, args.level_blend)
    if ck:
        lv.load_state_dict(ck['levels'])
    else:
        lv.step(0.0)
ex = None
if args.rate_lambda or args.osc_freeze or args.osc_damp or args.osc_log or args.swa_frac or args.ema_decay:
    import qat_extras
    assert not (lv and lv.has_off), 'qat_extras options need every site quantized for the whole run (no 0 in --levels)'
    ex = qat_extras.Extras(model, args)
    if ck:
        ex.load_state_dict(ck['extras'])


def loss_fn(m, mb):
    if teacher is None:
        return fwd(m, mb)
    act = m.compute_last_activation(input_tokens=mb.input_tokens, priors=mb.priors,
                                    cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    logits = m.last_activation_to_logits(act, priors=mb.priors).float().flatten(0, 1)
    with torch.no_grad():
        ta = teacher.compute_last_activation(input_tokens=mb.input_tokens, priors=mb.priors,
                                             cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
        tl = teacher.last_activation_to_logits(ta, priors=mb.priors).float().flatten(0, 1)
    mask = mb.loss_mask.flatten()
    lp = logits.log_softmax(-1)
    ce = F.nll_loss(lp, mb.output_tokens.flatten(), reduction='none')
    kl = (tl.softmax(-1) * (tl.log_softmax(-1) - lp)).sum(-1)
    return torch.where(mask, (1 - args.distill) * ce + args.distill * kl, 0.0).sum(), torch.where(mask, ce, 0.0).sum().detach()


step_fn = loss_fn if args.no_compile else torch.compile(loss_fn)
data = fastloader.ProcessLoader(kw, dev, pack=args.pack, workers=args.workers, slots=2 * args.workers, start=start_step)
log = open(f'{args.out}/train.jsonl', 'a' if ck else 'w')
step, toks, t_start, t_meas, toks_meas = start_step, 0, time.perf_counter(), None, 0
it = iter(data)
for batch in it:
    if batch.fraction_done > stop_frac + 1e-9:
        break
    if lv and lv.step(batch.fraction_done / stop_frac) and not args.no_compile:
        torch._dynamo.reset(); step_fn = torch.compile(loss_fn)  # the quantizers changed
    lrs = opt.update_learning_rate_schedule(fraction_done=batch.fraction_done)
    tot_ce, unmasked = 0.0, 0
    for mb in batch.micro_batches:
        out = step_fn(model, mb)
        loss, ce = (out, out.detach()) if teacher is None else out
        (loss / data.gradient_accumulation_steps).backward()
        tot_ce += ce; unmasked += mb.loss_mask.sum(); toks += mb.input_tokens.numel()
    if ex:
        ex.pre_step(batch.fraction_done / stop_frac, float(unmasked), data.gradient_accumulation_steps)
    opt.step(); opt.zero_grad()
    if ex:
        ex.post_step(batch.fraction_done / stop_frac)
    if step == start_step + 20:
        torch.cuda.synchronize(); t_meas, toks_meas = time.perf_counter(), toks
    if step % args.log_every == 0 or batch.is_last:
        rec = dict(step=step, frac=batch.fraction_done / stop_frac, lr_mult=lrs.multiplier, loss=float(tot_ce / unmasked))
        if ex:
            rec.update(ex.log())
        if lv:
            rec.update(lv.log())
        log.write(json.dumps(rec) + '\n'); log.flush(); print(json.dumps(rec), flush=True)
    step += 1
    if args.ckpt_every and step % args.ckpt_every == 0 and not batch.is_last:
        torch.save(dict(model=model.state_dict(), muon=opt.second_order.state_dict(), adamw=opt.adamw.state_dict(), step=step,
                        elapsed_s=prev_elapsed + time.perf_counter() - t_start, **(dict(extras=ex.state_dict()) if ex else {}),
                        **(dict(levels=lv.state_dict()) if lv else {})), CK + '.tmp')
        os.replace(CK + '.tmp', CK)
torch.cuda.synchronize()
t_end = time.perf_counter()
if args.epochs < HZ:  # stopped early inside --horizon: keep the exact state for --resume-from
    torch.save(dict(model=model.state_dict(), muon=opt.second_order.state_dict(), adamw=opt.adamw.state_dict(), step=step,
                    elapsed_s=prev_elapsed + time.perf_counter() - t_start, **(dict(extras=ex.state_dict()) if ex else {}),
                    **(dict(levels=lv.state_dict()) if lv else {})), CK)
ex_res = ex.finalize() if ex else {}
if lv:
    lv.finish(model)
elif 'qat_levels' in sys.modules:
    sys.modules['qat_levels'].sync_scales(model)  # WT(...) sites from --cfg-set
torch.save(model.state_dict(), f'{args.out}/model.tch')
if ex is not None and ex.ema is not None:
    torch.save(ex.ema_state_dict(), f'{args.out}/model_ema.tch')
try:
    it.close()
except Exception as e:
    print('loader close:', repr(e), flush=True)
counts = M.transformer_parameter_counts(model)
res = dict(vars(args), steps=step, train_wall_s=prev_elapsed + t_end - t_start,
           tokens_per_s=(toks - toks_meas) / (t_end - t_meas) if t_meas else float('nan'),
           weight_bytes=counts.total.bytes, weight_bits_hist={str(c.bits_per_parameter): c.n_parameters for c in counts.total.counts}, params=sum(q.numel() for q in model.parameters()),
           job=os.environ.get('SLURM_JOB_ID', ''))
try:  # weight_bytes is nominal (log2(levels) bits per weight); int4_code_bytes is the entropy of the deployed codes
    import qat_extras
    res.update(qat_extras.int4_code_stats(model), **ex_res)
    if 'qat_levels' in sys.modules:  # one code model per level count (int4_code_bytes pools all sites in one)
        res.update(sys.modules['qat_levels'].level_code_stats(model))
except Exception as e:
    print('int4_code_stats:', repr(e), flush=True)
if clus:  # article sets, in this process (bf16 activations, as trained)
    evals = clus_delta.eval_sets(model, kw, eval_names, dev, args.pack, max(args.workers, 6), fwd=lambda mb: fwd(model, mb))
    res.update(clus_delta.summary(evals, evals_init, clus_delta.delta_stats(model)), deltas=delta_list)
    res['nats_per_token'] = next(iter(evals.values()))['nats_per_token']
print('RESULT ' + json.dumps(res, default=str), flush=True)
# result.json marks the run done for the sweep launcher: written after scoring, so a preemption during scoring reruns it
write_result = lambda: json.dump(res, open(f'{args.out}/result.json', 'w'), indent=1, default=str)
if args.score:
    import subprocess
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'score_model.py'), '--data', args.data,
           '--checkpoint', f'{args.out}/model.tch', '--recipe', 'training_recipes.cooldown', '--tag', 'qat_' + os.path.basename(args.out),
           '--out', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'score.jsonl')]
    for c in args.cfg_set:
        cmd += ['--cfg-set', c]
    for c in args.levels:
        cmd += ['--levels', c]
    for c in args.delta:
        cmd += ['--delta', c]
    if args.articles:
        cmd += ['--articles', args.articles]
    log.close()
    del opt, data, it, step_fn, model, teacher
    import gc; gc.collect(); torch.cuda.empty_cache()
    subprocess.run(cmd, check=False)
    if os.path.exists(f'{args.out}/model_ema.tch'):
        ce = list(cmd); ce[ce.index('--checkpoint') + 1] = f'{args.out}/model_ema.tch'; ce[ce.index('--tag') + 1] += '_ema'
        subprocess.run(ce, check=False)
write_result()
os._exit(0)
