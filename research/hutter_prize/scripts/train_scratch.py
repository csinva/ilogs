"""Train an fx2-cmix-T transformer from scratch on a data dir (data-5 proxy experiments), bf16 phase only.

Model: training_recipes.train_6m's TransformerConfig (the record's architecture) with --set overrides, e.g.
  --set n_layers=24 --set 'attention_weight_sharing_pattern=list(range(12))*2' --set 'mlp_weight_sharing_pattern=list(range(12))*2'
(a looped transformer: 24 layer evaluations through 12 unique blocks; each layer keeps its own residual / embedding
scalars and the U-net skips span all layers). Override values are Python expressions.
Schedule: train_6m's, with its epoch counts scaled to --epochs: lr 5e-4, the first 20% of training decays the multiplier
from 8 to 1 (cosine), then cosine to 0.025; Muon (wd 0.1, momentum 0.95) on block matrices, AdamW elsewhere.
Batches: upstream's (2^20 tokens per step as 8 micro batches of 131,072 positions, articles never split).
Speed (same math as upstream): torch.compile, fastloader.ProcessLoader with pack micro batches per forward,
batched Muon. Throughput and MFU are logged; FLOPs count every layer evaluation (shared weights counted per use).
Resumable: every --ckpt-every steps <out>/ckpt.pt (model, both optimizers, step, elapsed time) is written atomically,
and a rerun with the same --out continues from it (the loader skips the batches already trained on).
At the end: cross entropy on the whole data dir in eval mode (eval_model.py's ordered pass), saved with the config.
QAT from scratch (off by default; sweeps/t01.txt): a --set that gives a site a quantizer, e.g.
  --set 'mlp_quantization=MQ(weight=WT(3), activation=None)'      (ternary MLP weights from step 0; names as in --cfg-set
  of qat_train.py: Q, MQ, W4, W8, A8, WL(L), and qat_levels' WT(L, **opts) / TQ)
trains with that quantizer in the loop (qat_compile_fix 'pre', weight scales initialised on the first batch, activation
scales, if any, on --init-steps batches), and --levels / --level-blend (qat_levels) schedule the level count of the
quantized sites over the run, e.g. --set 'mlp_quantization=MQ(weight=W4, activation=None)' --levels '\.mlp\.=0@0,3@0.5'
(bf16 MLP weights for the first half, ternary after). result.json then also holds the code entropy (code_bytes).
Cluster experiments (off by default; clus_delta.py, sweeps/c01*.txt): --articles FILE trains on a subset of the
articles (.npy of article indices, from clus_make.py; read from --data in place by fastloader.make_ds), --delta adds
LoRA / bias deltas, --train-only REGEX freezes every other parameter, --eval-articles sets the article sets of the
final evaluation (default: the training subset) and --eval-init also scores them before training, so result.json
holds the paired gain per set, the bytes of the trained parameters and net_mb_tiled.
Per-layer MLP widths (architecture search, off by default; sweeps/n01.txt, notes/nas_plan.md): --mlp-widths
'[384]*4+[768]*8' (a Python expression or a comma list, one width per layer) replaces the MLPs whose width differs from
d_mlp by fresh ones of that width right after construction (nas_arch.apply_mlp_widths: upstream's init for that width),
so parameter counts, FLOPs, checkpoints, resume and model.tch all carry the per-layer shapes; result.json gets
mlp_widths_final, and score_model.py takes the same flag (or --mlp-widths auto). Not combined with --prune-mlp.
Batch size (off by default; sweeps/b01.txt, notes/brainstorm_2026-12-06.md): --accum N = micro batches of 131,072
positions per optimizer step (default 8 = upstream's 2^20 tokens per step). --accum 4 / 2 take 2x / 4x as many optimizer
steps per epoch at the same tokens per epoch (the schedule is a function of the fraction of the data, so it is
unchanged); --pack is lowered to a divisor of N. Steps, ckpt.pt and --resume-from count optimizer steps of that N.
Run from the upstream work dir:  python train_scratch.py --data DIR --out DIR [--epochs E] [--set k=v ...]
"""
import argparse, dataclasses, importlib, json, math, os, sys, time
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath
from pysrc.data import CollatedArticlesDataLoader
from pysrc.model import Transformer
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig
import pysrc.optimizer as O

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', default='training_recipes.train_6m')
p.add_argument('--set', action='append', default=[], help='TransformerConfig override k=python_expr')
p.add_argument('--adapters', default='', help="pass_adapters spec, e.g. 'repeats:64', 'all:64' or '12,13:32'")
p.add_argument('--horizon', type=float, default=0, help='schedule and data length in epochs (default ceil(--epochs)); with --epochs < --horizon the run stops early inside the longer schedule and another run can resume it with --resume-from (seed screens)')
p.add_argument('--data-seed', type=int, default=0, help='seed of the epoch permutations (0 = upstream order)')
p.add_argument('--resume-from', default='', help='start from this ckpt.pt (another run stopped early with the same --horizon) when --out has none')
p.add_argument('--epochs', type=float, default=64)
p.add_argument('--lr', type=float, default=5e-4)
p.add_argument('--warmup-frac', type=float, default=0.2)
p.add_argument('--warmup-mult', type=float, default=8.0)
p.add_argument('--final-mult', type=float, default=0.025)
p.add_argument('--accum', type=int, default=8, help='micro batches (131,072 positions each) per optimizer step; 8 = upstream (2^20 tokens per step), 4 or 2 = smaller batches and more steps per epoch')
p.add_argument('--pack', type=int, default=0, help='micro batches per forward; 0 = 4 up to 12 layers, 2 up to 24, else 1 (memory)')
p.add_argument('--workers', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--no-compile', action='store_true')
p.add_argument('--log-every', type=int, default=50)
p.add_argument('--max-merge', type=int, default=0, help='join consecutive articles into documents of up to N tokens (upstream max_merge_tokens; <= 131072): context carries across article boundaries')
p.add_argument('--init', default='', help='start from this bf16 state dict (e.g. models/6m.tch; a _orig_mod. prefix is stripped) instead of a fresh init')
p.add_argument('--mlp-widths', default='', help="per-layer MLP hidden units, e.g. '[384]*4+[768]*8' or a comma list (nas_arch; default: d_mlp everywhere)")
p.add_argument('--prune-mlp', type=int, default=0, help='prune every block\'s MLP hidden units down to this many (0 = off)')
p.add_argument('--prune-at', default='0.5', help="training fraction of the prune: 'F' one shot, or 'F0:F1:R' R equal rounds at fractions spread from F0 to F1")
p.add_argument('--ckpt-every', type=int, default=500, help='steps between resumable checkpoints (<out>/ckpt.pt); 0 = none')
p.add_argument('--levels', action='append', default=[], help="qat_levels: 'REGEX=L0@F0,L1@F1[:opts]' weight levels of the matching quantized sites over the run (0 = not quantized, 3 = ternary)")
p.add_argument('--level-blend', type=float, default=0.0, help='qat_levels: blend from the old to the new quantizer over this fraction of the run after each level switch')
p.add_argument('--init-steps', type=int, default=64, help='batches of activation statistics for activation quantizer scales (only if --set adds activation quantizers)')
p.add_argument('--articles', default='', help='clusters: train on these articles only (.npy of indices into article-boundaries.int32)')
p.add_argument('--eval-articles', action='append', default=[], help="clusters: final evaluation on these article sets, 'FILE', 'NAME=FILE' or 'all' (repeatable; default the training set)")
p.add_argument('--eval-init', action='store_true', help='clusters: also evaluate the sets before training (paired gain in result.json)')
p.add_argument('--delta', action='append', default=[], help="clus_delta: 'REGEX:lora=R' or 'REGEX:bias' on the matching linear / embedding modules")
p.add_argument('--train-only', default='', help='clus_delta: only parameters whose name matches this regex are trained')
args = p.parse_args()
HZ = int(math.ceil(args.horizon or args.epochs)); assert args.epochs <= HZ
os.makedirs(args.out, exist_ok=True)
clus = bool(args.articles or args.eval_articles or args.eval_init or args.delta or args.train_only)


class _Cfg(Exception):
    def __init__(self, cfg):
        self.cfg = cfg


def recipe_config(recipe):
    """the TransformerConfig the recipe's main() builds (captured at Transformer construction)"""
    os.environ.setdefault('LOCAL_RANK', '0'); os.environ.setdefault('WORLD_SIZE', '1')
    r = importlib.import_module(recipe)
    saved = (r.dist.init_process_group, r.Transformer)

    def grab(cfg):
        raise _Cfg(cfg)
    r.dist.init_process_group = lambda *a, **k: None
    r.Transformer = grab
    try:
        r.main()
    except _Cfg as c:
        return c.cfg
    finally:
        r.dist.init_process_group, r.Transformer = saved
    raise RuntimeError('no config')


def layer_flops_per_token(model):
    """6 x matmul weights used per token (every layer evaluation counts its shared weights again) + softmax attention
    score/value matmuls + KDA chunked state matmuls; embedding lookups free, prior embedding is a matmul"""
    cfg = model.cfg
    n = 0
    for name, prm in model.named_parameters():
        if prm.dim() >= 2 and not name.startswith(('embedding.', 'value_embeddings.', 'blocks.')):
            n += prm.numel()
    for b in model.blocks:
        n += sum(q.numel() for q in b.parameters() if q.dim() >= 2)
    kimi = [cfg.kimi_linear[cfg.attention_weight_sharing_pattern[l]] for l in range(cfg.n_layers)]
    n_attn = sum(1 for k in kimi if not k)
    attn = n_attn * 2 * 2 * cfg.window_size * cfg.n_query_heads * cfg.d_head * 3 / 2
    # KDA (chunk size 64): per token and head ~ 2*C*dk (intra-chunk scores) + 2*C*dv (intra values) + 4*dk*dv (state in/out)
    C, dk = 64, cfg.kimi_linear_d_head
    kda = sum(kimi) * cfg.kimi_linear_n_heads * (2 * C * dk + 2 * C * dk + 4 * dk * dk) * 3
    return 6 * n + attn + kda, n


def unique_params(model):
    blocks = sum(q.numel() for q in {id(q): q for b in model.blocks for q in b.parameters()}.values())
    total = sum(q.numel() for q in model.parameters())
    return total, blocks


torch.manual_seed(args.seed)
dev = torch.device('cuda'); torch.cuda.set_device(0)
cfg = recipe_config(args.recipe)
over = {}
import re
_QNAMES = re.compile(r'\b(Q|MQ|WL|WT|TQ)\(|\b(W4|W8|A8)\b')
for kv in args.set:
    k, _, v = kv.partition('=')
    if _QNAMES.search(v):  # quantizer expressions (QAT from scratch): the names of qat_train.py's --cfg-set
        import qat_levels
        over[k] = eval(v, qat_levels.set_env())
    else:
        over[k] = eval(v)
cfg = dataclasses.replace(cfg, **over)
fastpath.tile_rope()
model = Transformer(cfg).to(dev)
if args.mlp_widths:  # per-layer MLP widths (nas_arch): fresh MLPs of the given widths, before quantizer / optimizer setup
    import nas_arch
    assert not args.prune_mlp, '--mlp-widths is not combined with --prune-mlp'
    nas_arch.apply_mlp_widths(model, nas_arch.parse_mlp_widths(args.mlp_widths, cfg.n_layers))
    print('MLP widths per layer:', nas_arch.mlp_widths(model), flush=True)
has_q = any(type(m).__name__ == 'Quantize' for m in model.modules())  # QAT from scratch (a --set gave a site a quantizer)
if has_q:
    import qat_compile_fix, qat_levels
    qat_compile_fix.apply(['pre']); qat_levels.install()
    import torch._inductor.config as ic
    ic.emulate_precision_casts = True
init_sd = {}
if args.init:
    init_sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(args.init, map_location=dev).items()}
    model.load_state_dict(init_sd, strict=not has_q)
    print(f'initialised from {args.init}', flush=True)
adapter_layers = []
if args.adapters:
    import pass_adapters
    adapter_layers = pass_adapters.add(model, args.adapters)
delta_list = []
if clus:
    import clus_delta
    delta_list = clus_delta.add(model, args.delta, args.seed) if args.delta else []
    if args.train_only:
        print(f'training only {len(clus_delta.freeze(model, args.train_only))} parameter tensors', flush=True)
cmodel = model if args.no_compile else torch.compile(model)
n_total, n_block = unique_params(model)
fpt, n_used = layer_flops_per_token(model)

kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True,
          epochs=HZ, data_seed=args.data_seed, micro_batch_tokens=131072, gradient_accumulation_steps=args.accum,
          max_article_tokens=2**17, max_merge_tokens=args.max_merge or None, device=dev, rank=0, world_size=1)
if args.articles:
    kw['articles_file'] = args.articles
if not args.pack:
    args.pack = 4 if cfg.n_layers <= 12 else 2 if cfg.n_layers <= 24 else 1
args.pack = math.gcd(args.pack, args.accum)  # the loader needs pack | accum (no change at the default accum 8 with pack 1, 2, 4 or 8)
CK = f'{args.out}/ckpt.pt'
ck = (torch.load(CK, map_location=dev) if args.ckpt_every and os.path.exists(CK)
      else torch.load(args.resume_from, map_location=dev) if args.resume_from else None)
start_step = ck['step'] if ck else 0
data = fastloader.ProcessLoader(kw, dev, pack=args.pack, workers=args.workers, slots=2 * args.workers, start=start_step)
stop_frac = args.epochs / HZ


def sched(f):
    f = min(f / (1.0 if args.horizon else stop_frac), 1.0)  # --horizon: the schedule spans the horizon
    if f < args.warmup_frac:
        t = (math.cos(f / args.warmup_frac * math.pi) + 1) / 2
        return t * args.warmup_mult + (1 - t)
    s = (f - args.warmup_frac) / (1 - args.warmup_frac)
    t = (math.cos(s * math.pi) + 1) / 2
    return t + (1 - t) * args.final_mult


ocfg = OptimizerConfig(learning_rate_multiplier_schedule=sched,
                       second_order_config=MuonConfig(base_learning_rate=args.lr, weight_decay=0.1, momentum=0.95,
                                                      adjust_lr_fn='match_rms_adamw'),
                       adamw_config=AdamWConfig(base_learning_rate=args.lr, weight_decay=0.01, betas=(0.95, 0.99)))
opt = O.make_optimizers(model, ocfg)
fastpath.use_batched_muon(opt)
evals_init = None
if clus:
    clus_delta.trim(opt)
    eval_names = clus_delta.parse_sets(args.articles, args.eval_articles)
    EI = f'{args.out}/eval_init.json'
    if args.eval_init:  # the loaded model on the eval sets, same code path as the final evaluation (kept across resumes)
        if os.path.exists(EI):
            evals_init = json.load(open(EI))
        else:
            evals_init = clus_delta.eval_sets(model, kw, eval_names, dev, args.pack, max(args.workers, 6))
            json.dump(evals_init, open(EI, 'w'))
# MLP pruning (train larger, prune to --prune-mlp hidden units): unit importance = ||down[:, i]|| * RMS of its activation
# relu(up_i x)^2 on one training batch; up rows (and bias), down columns and their optimizer state are sliced in place
d_mlp0 = model.blocks[0].mlp.up.weight.shape[0]  # = cfg.d_mlp unless --mlp-widths (then the widths never change)
prune_events = []
if args.prune_mlp:
    pa = [float(x) for x in args.prune_at.split(':')]
    fr = [pa[0]] if len(pa) == 1 else [pa[0] + (pa[1] - pa[0]) * i / (int(pa[2]) - 1) for i in range(int(pa[2]))]
    sizes = [round(d_mlp0 - (d_mlp0 - args.prune_mlp) * (i + 1) / len(fr)) for i in range(len(fr))]
    prune_events = list(zip(fr, sizes))


def slice_mlp(keep_per_block):
    """replace up rows (and bias) / down columns by new Parameters holding the kept units (autograd keeps the old shape of
    a leaf, so in-place .data slicing breaks backward) and move their optimizer state and param_group slots over"""
    for b, keep in zip(model.blocks, keep_per_block):
        for mod, name, dim in ((b.mlp.up, 'weight', 0), (b.mlp.down, 'weight', 1), (b.mlp.up, 'bias', 0)):
            old = getattr(mod, name)
            if old is None:
                continue
            new = torch.nn.Parameter(old.detach().index_select(dim, keep).contiguous(), requires_grad=old.requires_grad)
            for o in (opt.second_order, opt.adamw):
                for g in o.param_groups:
                    g['params'] = [new if q is old else q for q in g['params']]
                if old in o.state:
                    st = o.state.pop(old)
                    o.state[new] = {k: (v.index_select(dim, keep).contiguous() if torch.is_tensor(v) and v.shape == old.shape else v)
                                    for k, v in st.items()}
            setattr(mod, name, new)


def cur_d_mlp():
    return model.blocks[0].mlp.up.weight.shape[0]


def prune_to(k, batch):
    acts = {}
    hooks = [b.mlp.down.register_forward_pre_hook(
        lambda m, a, i=i: acts.__setitem__(i, acts.get(i, 0) + a[0].float().pow(2).flatten(0, -2).mean(0)))
        for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        for mb in batch.micro_batches:
            model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                  cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    for h in hooks:
        h.remove()
    keep = []
    for i, b in enumerate(model.blocks):
        score = b.mlp.down.weight.float().norm(dim=0) * acts[i].sqrt()
        keep.append(score.topk(k).indices.sort().values)
    slice_mlp(keep)
    torch._dynamo.reset()
    print(f'pruned MLP to {k} hidden units', flush=True)


if has_q and not ck:  # quantization scales, as pysrc.train.initialize_scales: weights on one micro batch, then activations
    from pysrc.model import InitializeScales
    ifw = lambda mb, isc: model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                                cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None, initialize_scales=isc)
    init_it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=args.workers, slots=2 * args.workers))
    with torch.no_grad():
        ifw(next(init_it).micro_batches[0], InitializeScales(weight_steps=1, activation_steps=None))
        if any(type(m).__name__ == 'Quantize' and m.batched for m in model.modules()):
            for _ in range(args.init_steps):
                for mb in next(init_it).micro_batches:
                    ifw(mb, InitializeScales(weight_steps=None, activation_steps=args.init_steps * 8))
        kept = 0
        for n, q in model.named_parameters():  # scales the --init checkpoint already has are kept
            if n.endswith('.scale') and n in init_sd and init_sd[n].shape == q.shape:
                q.copy_(init_sd[n]); kept += 1
    init_it.close()
    print(f'quantization scales initialised ({kept} kept from --init)', flush=True)
lv = None
if args.levels:
    assert has_q, '--levels needs quantized sites: give them a quantizer with --set'
    lv = qat_levels.Levels(model, args.levels, args.level_blend)
    if ck:
        lv.load_state_dict(ck['levels'])
    else:
        lv.step(0.0)
if ck:
    if ck.get('d_mlp', d_mlp0) != d_mlp0:  # resume a pruned run: shrink to the saved width before loading
        slice_mlp([torch.arange(ck['d_mlp'], device=dev)] * len(model.blocks))
    model.load_state_dict(ck['model']); opt.second_order.load_state_dict(ck['muon']); opt.adamw.load_state_dict(ck['adamw'])
    print(f'resumed from step {start_step} ({ck["elapsed_s"] / 60:.1f} min trained)', flush=True)


def save_ckpt(step):
    torch.save(dict(model=model.state_dict(), muon=opt.second_order.state_dict(), adamw=opt.adamw.state_dict(), step=step,
                    elapsed_s=prev_elapsed + time.perf_counter() - t_start, segments=segments + 1, d_mlp=cur_d_mlp(),
                    **(dict(levels=lv.state_dict()) if lv else {})), CK + '.tmp')
    os.replace(CK + '.tmp', CK)

log = open(f'{args.out}/train.jsonl', 'a' if ck else 'w')
model.train()
step, toks_total, t_start, t_meas, toks_meas = start_step, 0, time.perf_counter(), None, 0
prev_elapsed, segments = (ck['elapsed_s'], ck['segments']) if ck else (0.0, 0)
it = iter(data)
for batch in it:
    if batch.fraction_done > stop_frac + 1e-9:
        break
    for fe, ke in prune_events:
        if batch.fraction_done / stop_frac >= fe and cur_d_mlp() > ke:
            prune_to(ke, batch)
            cmodel = model if args.no_compile else torch.compile(model)
    if lv and lv.step(batch.fraction_done / stop_frac) and not args.no_compile:
        torch._dynamo.reset(); cmodel = torch.compile(model)  # the quantizers changed
    t0 = time.perf_counter()
    lrs = opt.update_learning_rate_schedule(fraction_done=batch.fraction_done)
    total, unmasked, toks = 0.0, 0, 0
    for mb in batch.micro_batches:
        loss = cmodel(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                      cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
        (loss / data.gradient_accumulation_steps).backward()
        total += loss.detach(); unmasked += mb.loss_mask.sum(); toks += mb.input_tokens.numel()
    opt.step(); opt.zero_grad()
    toks_total += toks
    if step == start_step + 20:  # measure throughput after compilation / warmup (of this segment)
        torch.cuda.synchronize(); t_meas, toks_meas = time.perf_counter(), toks_total
    if step % args.log_every == 0 or batch.is_last:
        rec = dict(step=step, frac=batch.fraction_done / stop_frac, lr_mult=lrs.multiplier, loss=float(total / unmasked),
                   step_s=time.perf_counter() - t0)
        if lv:
            rec.update(lv.log())
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(json.dumps(rec), flush=True)
    step += 1
    if args.ckpt_every and step % args.ckpt_every == 0 and not batch.is_last:
        save_ckpt(step)
torch.cuda.synchronize()
t_end = time.perf_counter()
tps = (toks_total - toks_meas) / (t_end - t_meas) if t_meas else float('nan')
if args.epochs < HZ:  # stopped early inside --horizon: keep the exact state for --resume-from
    save_ckpt(step)
if lv:
    lv.finish(model)
elif has_q:
    qat_levels.sync_scales(model)
torch.save(model.state_dict(), f'{args.out}/model.tch')
try:
    it.close()  # stop the loader workers
except Exception as e:
    print('loader close:', repr(e), flush=True)

# evaluation: every article in file order, eval mode, same model (bf16 activations as trained)
model.eval()
# micro batches built in worker processes (fastloader ordered mode: same file-order micro batches as
# iter_ordered_micro_batches), packed like training; the single-threaded loader made the whole-stream eval loader-bound
def eval_parallel():
    ev = fastloader.ProcessLoader(dict(kw, epochs=1), dev, pack=args.pack, workers=max(args.workers, 6),
                                  slots=2 * max(args.workers, 6), ordered=True)
    nats, n_pred = 0.0, 0
    ev_it = iter(ev)
    try:
        with torch.inference_mode():
            for batch in ev_it:
                for mb in batch.micro_batches:
                    nats += float(model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                                        output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                                        override_window_size=None))
                    n_pred += int(mb.loss_mask.sum())
    finally:
        ev_it.close()
    return nats, n_pred


def eval_serial():  # upstream's single-threaded ordered loader (slow on the whole stream; fallback only)
    ev = CollatedArticlesDataLoader(**dict(kw, epochs=1, gradient_accumulation_steps=1))
    nats, n_pred = 0.0, 0
    with torch.inference_mode():
        for _, mb in ev.iter_ordered_micro_batches():
            nats += float(model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                                output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                                override_window_size=None))
            n_pred += int(mb.loss_mask.sum())
    return nats, n_pred


te = time.perf_counter()
clus_res = {}
if clus:  # article sets (clus_delta); the headline nats_per_token is the first set
    evals = clus_delta.eval_sets(model, kw, eval_names, dev, args.pack, max(args.workers, 6))
    nats, n_pred = next(iter(evals.values()))['nats'], next(iter(evals.values()))['tokens']
    clus_res = dict(clus_delta.summary(evals, evals_init, clus_delta.delta_stats(model)), deltas=delta_list)
else:
    try:
        nats, n_pred = eval_parallel()
    except Exception as e:
        print('parallel eval failed, falling back to the serial loader:', repr(e), flush=True)
        nats, n_pred = eval_serial()
res = dict(vars(args), overrides={k: repr(v) for k, v in over.items()}, steps=step, train_wall_s=prev_elapsed + t_end - t_start,
           segments=segments + 1, resumed_from_step=start_step,
           tokens_per_s=tps, flops_per_token=fpt, mfu=tps * fpt / 989.4e12, matmul_weights_used_per_token=n_used,
           params_total=n_total, d_mlp_final=cur_d_mlp(), mlp_widths_final=[b.mlp.up.weight.shape[0] for b in model.blocks], params_total_final=unique_params(model)[0], adapter_layers=adapter_layers, params_blocks_unique=n_block, layer_evals=cfg.n_layers,
           eval_predicted_tokens=n_pred, eval_nats=nats, nats_per_token=nats / n_pred, eval_s=time.perf_counter() - te,
           peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30, gpu=torch.cuda.get_device_name(),
           job=os.environ.get('SLURM_JOB_ID', ''), **clus_res)
if has_q:  # entropy of the deployed weight codes (one code model per level count)
    res.update(qat_levels.level_code_stats(model))
json.dump(res, open(f'{args.out}/result.json', 'w'), indent=1)
print('RESULT ' + json.dumps(res), flush=True)
os._exit(0)
