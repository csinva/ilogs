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
p.add_argument('--epochs', type=float, default=64)
p.add_argument('--lr', type=float, default=5e-4)
p.add_argument('--warmup-frac', type=float, default=0.2)
p.add_argument('--warmup-mult', type=float, default=8.0)
p.add_argument('--final-mult', type=float, default=0.025)
p.add_argument('--pack', type=int, default=0, help='micro batches per forward; 0 = 4 up to 12 layers, 2 up to 24, else 1 (memory)')
p.add_argument('--workers', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--no-compile', action='store_true')
p.add_argument('--log-every', type=int, default=50)
p.add_argument('--ckpt-every', type=int, default=500, help='steps between resumable checkpoints (<out>/ckpt.pt); 0 = none')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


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
for kv in args.set:
    k, _, v = kv.partition('=')
    over[k] = eval(v)
cfg = dataclasses.replace(cfg, **over)
fastpath.tile_rope()
model = Transformer(cfg).to(dev)
adapter_layers = []
if args.adapters:
    import pass_adapters
    adapter_layers = pass_adapters.add(model, args.adapters)
cmodel = model if args.no_compile else torch.compile(model)
n_total, n_block = unique_params(model)
fpt, n_used = layer_flops_per_token(model)

kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True,
          epochs=int(math.ceil(args.epochs)), micro_batch_tokens=131072, gradient_accumulation_steps=8,
          max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1)
if not args.pack:
    args.pack = 4 if cfg.n_layers <= 12 else 2 if cfg.n_layers <= 24 else 1
CK = f'{args.out}/ckpt.pt'
ck = torch.load(CK, map_location=dev) if args.ckpt_every and os.path.exists(CK) else None
start_step = ck['step'] if ck else 0
data = fastloader.ProcessLoader(kw, dev, pack=args.pack, workers=args.workers, slots=2 * args.workers, start=start_step)
stop_frac = args.epochs / math.ceil(args.epochs)


def sched(f):
    f = min(f / stop_frac, 1.0)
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
if ck:
    model.load_state_dict(ck['model']); opt.second_order.load_state_dict(ck['muon']); opt.adamw.load_state_dict(ck['adamw'])
    print(f'resumed from step {start_step} ({ck["elapsed_s"] / 60:.1f} min trained)', flush=True)


def save_ckpt(step):
    torch.save(dict(model=model.state_dict(), muon=opt.second_order.state_dict(), adamw=opt.adamw.state_dict(), step=step,
                    elapsed_s=prev_elapsed + time.perf_counter() - t_start, segments=segments + 1), CK + '.tmp')
    os.replace(CK + '.tmp', CK)

log = open(f'{args.out}/train.jsonl', 'a' if ck else 'w')
model.train()
step, toks_total, t_start, t_meas, toks_meas = start_step, 0, time.perf_counter(), None, 0
prev_elapsed, segments = (ck['elapsed_s'], ck['segments']) if ck else (0.0, 0)
it = iter(data)
for batch in it:
    if batch.fraction_done > stop_frac + 1e-9:
        break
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
        log.write(json.dumps(rec) + '\n'); log.flush()
        print(json.dumps(rec), flush=True)
    step += 1
    if args.ckpt_every and step % args.ckpt_every == 0 and not batch.is_last:
        save_ckpt(step)
torch.cuda.synchronize()
t_end = time.perf_counter()
tps = (toks_total - toks_meas) / (t_end - t_meas) if t_meas else float('nan')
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
try:
    nats, n_pred = eval_parallel()
except Exception as e:
    print('parallel eval failed, falling back to the serial loader:', repr(e), flush=True)
    nats, n_pred = eval_serial()
res = dict(vars(args), overrides={k: repr(v) for k, v in over.items()}, steps=step, train_wall_s=prev_elapsed + t_end - t_start,
           segments=segments + 1, resumed_from_step=start_step,
           tokens_per_s=tps, flops_per_token=fpt, mfu=tps * fpt / 989.4e12, matmul_weights_used_per_token=n_used,
           params_total=n_total, adapter_layers=adapter_layers, params_blocks_unique=n_block, layer_evals=cfg.n_layers,
           eval_predicted_tokens=n_pred, eval_nats=nats, nats_per_token=nats / n_pred, eval_s=time.perf_counter() - te,
           peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30, gpu=torch.cuda.get_device_name(),
           job=os.environ.get('SLURM_JOB_ID', ''))
json.dump(res, open(f'{args.out}/result.json', 'w'), indent=1)
print('RESULT ' + json.dumps(res), flush=True)
os._exit(0)
