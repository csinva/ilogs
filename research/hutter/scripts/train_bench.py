"""Throughput / MFU benchmark for fx2-cmix-T's transformer training recipes on one GPU.

Runs an upstream recipe module (default training_recipes.train_6m) unchanged, except that
  - its CollatedArticlesDataLoader gets the data files from --data (e.g. a prefix copy in /dev/shm) and, optionally,
    a different micro batch size / gradient accumulation (--micro-tokens, --accum; tokens per optimizer step stay 2^20),
  - its train() is replaced by the same inner loop as pysrc.train.train (forward, backward, optimizer step) timed
    over --steps steps after --warmup steps, without the wandb logger, and the script exits before the recipe saves.
Launch with torchrun --nproc_per_node 1 from the upstream work dir (needs flash-attn / fla, CUDA).
Prints one JSON line: tokens/s (padded and unmasked), step time, peak memory, analytic FLOPs/token and MFU
(H100 SXM dense bf16 peak 989.4 TFLOP/s).
"""
import argparse, importlib, json, os, sys, time
import torch

p = argparse.ArgumentParser()
p.add_argument('--recipe', default='training_recipes.train_6m')
p.add_argument('--data', required=True, help='dir with ppmd-bytes.uint8, ppmd-probs.float16, article-boundaries.int32')
p.add_argument('--micro-tokens', type=int, default=0, help='0 = recipe default (2^20 / world size)')
p.add_argument('--accum', type=int, default=0, help='0 = recipe default (1)')
p.add_argument('--steps', type=int, default=20)
p.add_argument('--warmup', type=int, default=5)
p.add_argument('--no-mmap', action='store_true', help='load the priors into RAM instead of memmapping them')
p.add_argument('--loader-only', action='store_true', help='time only the data loader (no model)')
p.add_argument('--out', default='')
p.add_argument('--pack', type=int, default=1, help='fastpath: concatenate this many 131k micro batches per forward')
p.add_argument('--batched-muon', action='store_true', help='fastpath: batched Newton-Schulz (bit-identical updates)')
p.add_argument('--reuse-batch', action='store_true', help='upper bound: reuse the first batch every step (no data loading)')
p.add_argument('--proc-loader', type=int, default=0, help='fastloader: build batches in this many worker processes (packs too)')
p.add_argument('--profile', default='', help='write a torch.profiler summary of 2 timed steps to this file')
args, _ = p.parse_known_args()
sys.argv = sys.argv[:1]
sys.path.insert(0, os.getcwd())  # run from the upstream work dir: training_recipes/, pysrc/

recipe = importlib.import_module(args.recipe)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastpath
if args.pack > 1:
    fastpath.tile_rope()
OrigLoader = recipe.CollatedArticlesDataLoader
result = {'recipe': args.recipe, 'data': args.data, 'pack': args.pack, 'batched_muon': args.batched_muon, 'reuse_batch': args.reuse_batch}


def Loader(**kw):
    kw.update(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
              article_boundaries_filename=f'{args.data}/article-boundaries.int32')
    if args.micro_tokens:
        kw['micro_batch_tokens'] = args.micro_tokens
    if args.accum:
        kw['gradient_accumulation_steps'] = args.accum
    if args.no_mmap:
        kw['mmap'] = False
    kw['epochs'] = min(kw['epochs'], 4)
    result.update(micro_batch_tokens=kw['micro_batch_tokens'], accum=kw['gradient_accumulation_steps'], mmap=kw['mmap'],
                  proc_loader=args.proc_loader)
    if args.proc_loader:
        import fastloader
        return fastloader.ProcessLoader(kw, kw['device'], pack=args.pack, workers=args.proc_loader,
                                        slots=2 * args.proc_loader)
    return OrigLoader(**kw)


def flops_per_token(raw_model, cfg):
    """6 x (weights used in matmuls) + softmax-attention score/value matmuls (x3 for fwd+bwd) per token.
    Embedding lookups are free; the prior embedding (vocab x d_model) is a real matmul on the prior vector."""
    n = 0
    for name, prm in raw_model.named_parameters():
        if prm.dim() >= 2 and not name.startswith(('embedding.', 'value_embeddings.')):
            n += prm.numel()
    attn_layers = sum(1 for k in cfg.kimi_linear if not k)
    # causal sliding window: on average each token attends to about min(window, article position) keys; use the window
    # as an upper bound (articles average ~2.4k tokens, so most positions see the full 1024 window)
    attn = attn_layers * 2 * 2 * cfg.window_size * cfg.n_query_heads * cfg.d_head * 3 / 2  # causal halves the average
    return 6 * n + attn, n


def bench_train(raw_model, model, data, cfg):
    from pysrc.optimizer import make_optimizers
    from pysrc.train import initialize_scales
    model.train()
    opt = make_optimizers(raw_model, cfg.optimizer_config)
    if args.batched_muon:
        fastpath.use_batched_muon(opt)
    initialize_scales(raw_model=raw_model, model=model, data=data, cfg=cfg)
    it = iter(data)
    times, toks, unmasked = [], 0, 0
    torch.cuda.reset_peak_memory_stats()
    for step in range(args.warmup + args.steps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        batch = first if args.reuse_batch and step > 0 else next(it)
        if step == 0:
            first = batch
        opt.update_learning_rate_schedule(fraction_done=batch.fraction_done)
        for mb in (batch.micro_batches if args.proc_loader else fastpath.pack_micro_batches(batch.micro_batches, args.pack)):
            loss = model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                         output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                         override_window_size=None)
            (loss / data.gradient_accumulation_steps).backward()
            if step >= args.warmup:
                toks += mb.input_tokens.numel(); unmasked += int(mb.loss_mask.sum())
        opt.step(); opt.zero_grad()
        torch.cuda.synchronize()
        if step >= args.warmup:
            times.append(time.perf_counter() - t0)
        if args.profile and step == args.warmup - 1:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__(); prof_t0 = time.perf_counter()
        if args.profile and step == args.warmup + 1:
            torch.cuda.synchronize(); wall = time.perf_counter() - prof_t0; prof.__exit__(None, None, None)
            ka = prof.key_averages()
            gpu_us = sum(e.self_device_time_total for e in ka)
            with open(args.profile, 'w') as f:
                f.write(f'wall {wall:.3f} s for 2 steps, summed GPU kernel time {gpu_us/1e6:.3f} s '
                        f'(GPU busy <= {gpu_us/1e6/wall:.1%})\n')
                f.write(ka.table(sort_by='self_device_time_total', row_limit=45, max_name_column_width=70))
                f.write('\n\nCPU self time\n' + ka.table(sort_by='self_cpu_time_total', row_limit=25, max_name_column_width=70))
    fpt, n_matmul = flops_per_token(raw_model, raw_model.cfg)
    tps = toks / sum(times)
    result.update(steps=args.steps, step_s=sum(times) / len(times), tokens_per_s=tps,
                  unmasked_tokens_per_s=unmasked / sum(times), peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
                  matmul_params=n_matmul, flops_per_token=fpt, mfu=tps * fpt / 989.4e12,
                  gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID", ""))
    emit()


def bench_loader(data):
    it = iter(data); next(it)
    t0 = time.perf_counter(); toks = 0
    for _ in range(args.steps):
        b = next(it); torch.cuda.synchronize(); toks += sum(mb.input_tokens.numel() for mb in b.micro_batches)
    dt = time.perf_counter() - t0
    result.update(loader_tokens_per_s=toks / dt, loader_step_s=dt / args.steps)
    emit()


def emit():
    line = json.dumps(result)
    print('BENCH ' + line, flush=True)
    if args.out:
        with open(args.out, 'a') as f:
            f.write(line + '\n')
    os._exit(0)


recipe.CollatedArticlesDataLoader = Loader
recipe.train = bench_train
if args.loader_only:
    def train_loader_only(raw_model, model, data, cfg):
        bench_loader(data)
    recipe.train = train_loader_only
recipe.load_dotenv()
recipe.main()
