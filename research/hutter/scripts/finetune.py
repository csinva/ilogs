"""Fine-tune an fx2-cmix-T transformer checkpoint on a data dir (data-5), optionally as a looped transformer.

Model: the config of --recipe (default training_recipes.quantize: bf16 activations, int4/int8 quantization-aware, so the
result stays deployable in the compressor's int4 format), with --init loaded strictly (quantization scales included,
no re-initialisation). --loop L adds a gated second pass over layers L (looped.add_loop, gates = 0, so step 0 computes
the base model; checked on the first batch). Optimizer: upstream's (pysrc.optimizer: Muon on block matrices, lr x
0.2 sqrt(max dim), wd 0.1, momentum 0.95; AdamW lr, wd 0.01, betas (0.95, 0.99) on embeddings / head / scalars /
loop gates), learning-rate multiplier: linear warmup over --warmup of training then cosine to --final-mult.
Speed: fastloader.ProcessLoader (exact upstream batches: 8 micro batches of 131,072 positions per step, 2^20 tokens),
pack=2 (fastpath), batched Muon (bit-identical). --compile: torch.compile, exact once qat_compile_fix 'pre' rounds the weight scales to bf16 outside QuantizeFunction.
Writes <out>/train.jsonl (one line per step), <out>/model.tch (state dict), <out>/model.json (loop layers, args).
Run from the upstream work dir:  python finetune.py --data DIR --out DIR [--loop 0-11] [--epochs E] [--lr LR]
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath, looped
from fxmodel import load_recipe_model
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--recipe', default='training_recipes.quantize')
p.add_argument('--init', default='models/6m-q4-fp32.tch')
p.add_argument('--loop', default='', help='layers of the gated second pass, e.g. 0-11 or 6-11 or 0,3,6,9')
p.add_argument('--epochs', type=int, default=4)
p.add_argument('--lr', type=float, default=2.5e-5, help='peak learning rate (Muon base and AdamW)')
p.add_argument('--gate-lr-mult', type=float, default=1.0, help='extra multiplier on the loop gates learning rate')
p.add_argument('--warmup', type=float, default=0.05)
p.add_argument('--final-mult', type=float, default=0.0)
p.add_argument('--pack', type=int, default=2)
p.add_argument('--compile', action='store_true', help='torch.compile (inductor) with --fix applied; no checkpointing')
p.add_argument('--no-ckpt', action='store_true', help='no gradient checkpointing (more memory, faster)')
p.add_argument('--fix', default='pre', help='qat_compile_fix patches applied before building the model (pre: exact under compile)')
p.add_argument('--workers', type=int, default=4)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


def parse_layers(s):
    out = []
    for part in filter(None, s.split(',')):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


dev = torch.device('cuda'); torch.cuda.set_device(0)
torch.manual_seed(0)
fastpath.tile_rope()
if args.fix:
    import qat_compile_fix
    qat_compile_fix.apply(args.fix.split(','))
if args.compile or args.no_ckpt:
    import pysrc.model as _M
    _M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
if args.compile:
    import torch._inductor.config as _ic
    _ic.emulate_precision_casts = True
model = load_recipe_model(args.recipe, args.init, dev, force_strict=True)
layers = parse_layers(args.loop)
kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=args.epochs,
          micro_batch_tokens=131072, gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None,
          device=dev, rank=0, world_size=1)
data = fastloader.ProcessLoader(kw, dev, pack=args.pack, workers=args.workers, slots=2 * args.workers)


def step_loss(m, mbs):
    return sum(m(input_tokens=b.input_tokens, priors=b.priors, loss_mask=b.loss_mask, output_tokens=b.output_tokens,
                 cumulative_sequence_lengths=b.cumulative_sequence_lengths, override_window_size=None) for b in mbs)


it = iter(data)
first = next(it)
model.train()
if layers:
    with torch.no_grad():
        base = step_loss(model, first.micro_batches[:1])
        looped.add_loop(model, layers)
        lo = step_loss(model, first.micro_batches[:1])
    assert torch.equal(base, lo), (base.item(), lo.item())
    print(f'loop {layers}: zero-gate loss identical to base ({base.item():.6f})', flush=True)
n_params = sum(p.numel() for p in model.parameters())

base_lr = args.lr
sched = lambda f: (f / args.warmup if f < args.warmup else
                   args.final_mult + (1 - args.final_mult) * (1 + math.cos(math.pi * (f - args.warmup) / (1 - args.warmup))) / 2)
cfg = OptimizerConfig(learning_rate_multiplier_schedule=sched,
                      second_order_config=MuonConfig(base_learning_rate=base_lr, weight_decay=0.1, momentum=0.95,
                                                     adjust_lr_fn='match_rms_adamw'),
                      adamw_config=AdamWConfig(base_learning_rate=base_lr, weight_decay=0.01, betas=(0.95, 0.99)))
from pysrc.optimizer import make_optimizers as _mk
import pysrc.optimizer as O
opt = O.make_optimizers(model, cfg)
fastpath.use_batched_muon(opt)
if layers and args.gate_lr_mult != 1:
    g = model.loop_gates
    grp = next(gr for gr in opt.adamw.param_groups if any(q is g for q in gr['params']))
    grp['params'] = [q for q in grp['params'] if q is not g]
    opt.adamw.add_param_group(dict(grp, params=[g], lr=grp['lr'] * args.gate_lr_mult))
    gate_group = opt.adamw.param_groups[-1]
else:
    gate_group = None

cmodel = torch.compile(model) if args.compile else model
log = open(f'{args.out}/train.jsonl', 'w')
t_start = time.perf_counter(); toks_total = 0
batch = first
step = 0
while True:
    t0 = time.perf_counter()
    lrs = opt.update_learning_rate_schedule(fraction_done=batch.fraction_done)
    if gate_group is not None:
        gate_group['lr'] = lrs.adamw_lr * args.gate_lr_mult
    total, unmasked, toks = 0.0, 0, 0
    for mb in batch.micro_batches:
        loss = cmodel(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                     output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                     override_window_size=None)
        (loss / data.gradient_accumulation_steps).backward()
        total += loss.detach(); unmasked += mb.loss_mask.sum(); toks += mb.input_tokens.numel()
    opt.step(); opt.zero_grad()
    rec = dict(step=step, epoch=batch.epoch, lr_mult=lrs.multiplier, loss=float(total / unmasked),
               step_s=time.perf_counter() - t0, tokens=toks)
    if layers:
        rec['gate_abs_mean'] = float(model.loop_gates.detach().abs().mean())
    toks_total += toks
    log.write(json.dumps(rec) + '\n'); log.flush()
    if step % 20 == 0:
        print(json.dumps(rec), flush=True)
    step += 1
    if batch.is_last:
        break
    batch = next(it)
wall = time.perf_counter() - t_start
torch.save(model.state_dict(), f'{args.out}/model.tch')
meta = dict(vars(args), loop_layers=layers, steps=step, wall_s=wall, tokens_per_s=toks_total / wall, n_params=n_params,
            gpu=torch.cuda.get_device_name())
json.dump(meta, open(f'{args.out}/model.json', 'w'), indent=1)
print('DONE ' + json.dumps(meta), flush=True)
os._exit(0)
