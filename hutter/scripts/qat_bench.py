"""Speed and equivalence of quantization-aware training (training_recipes.quantize) variants on one H100.

Model: the quantize recipe's config with models/6m-q4-fp32.tch (fxmodel.load_recipe_model). Variants:
  --no-ckpt   skip gradient checkpointing (upstream turns it on to fit 32 GB RTX 5090s; same math, more memory)
  --compile   torch.compile with inductor's emulate_precision_casts=True, which keeps the bf16 round trips of the
              quantization scales that plain compile removes (the reason upstream forbids compile in QAT)
  --pack N    N micro batches per forward (fastpath), batched Muon always on, fastloader.ProcessLoader
Equivalence: loss and gradient norm of one fixed micro batch (pack 1, no optimizer step) against eager without
checkpointing. Throughput: --steps steps after --warmup steps on data-5. Appends a JSON line to --out.
Run from the upstream work dir.
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath
from fxmodel import load_recipe_model
import pysrc.model as M
import pysrc.optimizer as O
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--no-ckpt', action='store_true')
p.add_argument('--compile', action='store_true')
p.add_argument('--pack', type=int, default=1)
p.add_argument('--quant-eager', action='store_true', help='run the fake-quantization Function outside the compiled graph')
p.add_argument('--backend', default='inductor', help='torch.compile backend (eager, aot_eager, inductor)')
p.add_argument('--steps', type=int, default=8)
p.add_argument('--warmup', type=int, default=4)
p.add_argument('--fix', default='', help='qat_compile_fix patches, e.g. bits (needed for compiled QAT to match eager)')
p.add_argument('--out', default='')
args = p.parse_args()
if args.fix:
    import qat_compile_fix
    qat_compile_fix.apply(args.fix.split(','))

dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
model.train()
kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
          micro_batch_tokens=131072, gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None,
          device=dev, rank=0, world_size=1)


def fwd(m, mb):
    return m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
             cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)


def loss_and_gradnorm(m, mb):
    model.zero_grad(set_to_none=True)
    l = fwd(m, mb); l.backward()
    g = torch.sqrt(sum((q.grad.float() ** 2).sum() for q in model.parameters() if q.grad is not None))
    model.zero_grad(set_to_none=True)
    return float(l), float(g)


# reference: eager, no checkpointing, pack 1, first micro batch of the first batch
ref_mb = next(iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=1, slots=1))).micro_batches[0]
saved_ckpt = M.Transformer.maybe_checkpoint
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
ref = loss_and_gradnorm(model, ref_mb)
if not args.no_ckpt:
    M.Transformer.maybe_checkpoint = saved_ckpt
cm = model
if args.compile:
    import torch._inductor.config as ic
    ic.emulate_precision_casts = True
    if args.quant_eager:
        import pysrc.quantization as Q
        Q.QuantizeFunction.apply = torch.compiler.disable(Q.QuantizeFunction.apply)
    cm = torch.compile(model, backend=args.backend)
var = loss_and_gradnorm(cm, ref_mb)
print(f'reference loss {ref[0]:.6f} grad norm {ref[1]:.6f}; variant loss {var[0]:.6f} grad norm {var[1]:.6f}', flush=True)

cfg = OptimizerConfig(learning_rate_multiplier_schedule=lambda f: 1.0,
                      second_order_config=MuonConfig(base_learning_rate=1e-6, weight_decay=0.1, momentum=0.95,
                                                     adjust_lr_fn='match_rms_adamw'),
                      adamw_config=AdamWConfig(base_learning_rate=1e-6, weight_decay=0.01, betas=(0.95, 0.99)))
opt = O.make_optimizers(model, cfg)
fastpath.use_batched_muon(opt)
data = fastloader.ProcessLoader(kw, dev, pack=args.pack, workers=4, slots=8)
torch.cuda.reset_peak_memory_stats()
times, toks = [], 0
for step, batch in enumerate(data):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    opt.update_learning_rate_schedule(fraction_done=batch.fraction_done)
    for mb in batch.micro_batches:
        (fwd(cm, mb) / 8).backward()
        if step >= args.warmup:
            toks += mb.input_tokens.numel()
    opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    if step >= args.warmup:
        times.append(time.perf_counter() - t0)
    if step + 1 >= args.warmup + args.steps:
        break
r = dict(variant=dict(no_ckpt=args.no_ckpt, compile=args.compile, backend=args.backend if args.compile else None, quant_eager=args.quant_eager, pack=args.pack, fix=args.fix), ref_loss=ref[0], ref_gradnorm=ref[1],
         loss=var[0], gradnorm=var[1], rel_loss_diff=(var[0] - ref[0]) / ref[0], rel_grad_diff=(var[1] - ref[1]) / ref[1],
         step_s=sum(times) / len(times), tokens_per_s=toks / sum(times), peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
         gpu=torch.cuda.get_device_name(), job=os.environ.get('SLURM_JOB_ID', ''))
print('QAT ' + json.dumps(r), flush=True)
if args.out:
    open(args.out, 'a').write(json.dumps(r) + '\n')
os._exit(0)
