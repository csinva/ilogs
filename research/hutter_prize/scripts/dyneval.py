"""Dynamic evaluation gate (notes/brainstorm_2026-12-06.md, direction g; sweeps/b01d.txt): how much does the transformer's
code shrink if part of it keeps learning during compression?

The contest allows it: the compressor and the decompressor can both take a gradient step on tokens that are already
coded, so the adapted weights cost CPU time, not bytes. This script measures the headroom on the GPU before any C++ work.

Protocol (prequential, so the number is a real code length): the stream is read once in file order (= cmix's order) as
micro batches of --micro-tokens positions (whole articles, as score_model.py). Each micro batch is first scored with the
current weights (these nats are the result), then its gradient updates the parameters whose name matches --adapt, and
the next micro batch is scored with the updated weights. A frozen copy of the model scores the same micro batches, so
static and online nats are paired per micro batch and a partial run (--max-micro) is already a valid comparison.
  --adapt REGEX     parameters that learn online ('.' = all: the ceiling, not affordable on one CPU core;
                    '^unembedding' = the output matrix only: 39k parameters, about 1% of the forward cost in C++;
                    'blocks\\.11\\.mlp|^unembedding' = last MLP + output matrix: no backward pass through attention)
  --opt adam|sgd    Adam (betas 0.9, 0.99; scale free, so --lr is the step per weight) or plain SGD on the mean loss
  --decay D         after every step pull the adapted weights back toward the checkpoint: w <- w + D (w0 - w)
                    (D = 0: none; D = 0.02: a memory of about 50 steps = 6.5M tokens)
  --update-every K  accumulate the gradient of K micro batches per step (default 1 = 131,072 tokens per step)
Model: a bf16 checkpoint built from --config (default training_recipes.train_6m, e.g. models/6m.tch, 0.8828 static).
The deployed version would add fp32 deltas on top of the int4 weights; the bf16 parent measures the same headroom
without straight-through gradients.
Outputs (ilhp02_sweep.sbatch conventions, SCRIPT=dyneval.py RUNS=dyneval RESULTS=dyneval): <out>/result.json and a
'RESULT {json}' line: nats_per_token (online), static_nats_per_token, gain_nats_per_token (static - online, positive =
online is better), gain_mb_076 (gain x tokens of the whole stream / ln 2 / 8e6 x 0.76), and the gain per tenth of the run.
Run from the upstream work dir:  python dyneval.py --data DIR --out DIR --adapt REGEX --lr LR
"""
import argparse, copy, dataclasses, importlib, json, math, os, re, sys, time


def decay_toward(params, anchors, d):
    """w <- w + d (w0 - w), in place"""
    for q, q0 in zip(params, anchors):
        q.data.lerp_(q0, d)


def select(named_params, regex):
    """(name, parameter) pairs whose name matches regex (re.search); every other parameter gets requires_grad False"""
    rx, out = re.compile(regex), []
    for n, q in named_params:
        hit = bool(rx.search(n))
        q.requires_grad_(hit)
        if hit:
            out.append((n, q))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', default='models/6m.tch')
    p.add_argument('--config', default='training_recipes.train_6m')
    p.add_argument('--set', action='append', default=[], help='TransformerConfig override k=python_expr')
    p.add_argument('--adapt', default='.', help='regex of the parameters that learn online')
    p.add_argument('--opt', default='adam', choices=['adam', 'sgd'])
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--decay', type=float, default=0.0)
    p.add_argument('--update-every', type=int, default=1)
    p.add_argument('--micro-tokens', type=int, default=131072)
    p.add_argument('--skip-batches', type=int, default=0, help='start after this many groups of 8 micro batches (a slice from the middle of the stream)')
    p.add_argument('--max-micro', type=int, default=0, help='stop after this many micro batches (0 = whole stream)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--stream-tokens', type=float, default=586215331, help='predicted tokens of the whole stream, for gain_mb_076')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fastloader
    from pysrc.model import Transformer

    class _Cfg(Exception):
        def __init__(self, cfg):
            self.cfg = cfg

    def recipe_config(recipe):  # as score_model.py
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

    dev = torch.device('cuda'); torch.cuda.set_device(0)
    cfg = dataclasses.replace(recipe_config(args.config), **{k: eval(v) for k, v in (kv.partition('=')[::2] for kv in args.set)})
    model = Transformer(cfg).to(dev)
    sd = torch.load(args.checkpoint, map_location=dev)
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in sd.items()}, strict=True)
    model.eval()
    static = copy.deepcopy(model).eval()
    for q in static.parameters():
        q.requires_grad_(False)
    sel = select(model.named_parameters(), args.adapt)
    assert sel, f'--adapt {args.adapt!r} matches no parameter'
    params = [q for _, q in sel]
    anchors = [q.detach().clone() for q in params]
    n_adapt = sum(q.numel() for q in params)
    print(f'adapting {len(params)} tensors, {n_adapt} parameters: {[n for n, _ in sel][:6]}...', flush=True)
    opt = (torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.99)) if args.opt == 'adam'
           else torch.optim.SGD(params, lr=args.lr))

    kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
              article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
              micro_batch_tokens=args.micro_tokens, gradient_accumulation_steps=8, max_article_tokens=2**17,
              max_merge_tokens=None, device=dev, rank=0, world_size=1)
    loader = fastloader.ProcessLoader(kw, dev, pack=1, workers=args.workers, slots=2 * args.workers, ordered=True,
                                      start=args.skip_batches)
    fw = lambda m, mb: m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                         cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    nats_on = nats_st = 0.0
    toks = n_micro = n_steps = pending = 0
    trace = []  # (tokens, static nats, online nats) per micro batch
    t0 = time.perf_counter(); done = False
    it = iter(loader)
    try:
        for batch in it:
            for mb in batch.micro_batches:
                n = int(mb.loss_mask.sum())
                if n == 0:  # padding micro batch of the last group
                    continue
                with torch.inference_mode():
                    ls = float(fw(static, mb))
                loss = fw(model, mb)  # sum of nats over the predicted tokens, scored before these tokens are learned
                (loss / n if args.opt == 'sgd' else loss).backward()
                lo = float(loss.detach())
                assert math.isfinite(lo), 'online loss is not finite: lower --lr'
                pending += 1
                if pending == args.update_every:
                    opt.step(); opt.zero_grad(set_to_none=True); pending = 0; n_steps += 1
                    if args.decay:
                        decay_toward(params, anchors, args.decay)
                nats_st += ls; nats_on += lo; toks += n; n_micro += 1
                trace.append((n, ls, lo))
                if n_micro % args.log_every == 0:
                    print(json.dumps(dict(micro=n_micro, tokens=toks, static=nats_st / toks, online=nats_on / toks,
                                          gain=(nats_st - nats_on) / toks, min=(time.perf_counter() - t0) / 60)), flush=True)
                if args.max_micro and n_micro >= args.max_micro:
                    done = True
                    break
            if done:
                break
    finally:
        try:
            it.close()
        except Exception as e:
            print('loader close:', repr(e), flush=True)
    dt = time.perf_counter() - t0
    k = max(1, len(trace) // 10)
    tenths = [dict(tokens=sum(t[0] for t in trace[i:i + k]),
                   gain=(sum(t[1] for t in trace[i:i + k]) - sum(t[2] for t in trace[i:i + k])) / sum(t[0] for t in trace[i:i + k]))
              for i in range(0, len(trace), k)]
    drift = math.sqrt(sum(float((q.detach() - q0).pow(2).sum()) for q, q0 in zip(params, anchors))
                      / max(1e-30, sum(float(q0.pow(2).sum()) for q0 in anchors)))
    gain = (nats_st - nats_on) / toks
    res = dict(vars(args), adapted_tensors=len(params), adapted_params=n_adapt, micro_batches=n_micro, steps=n_steps,
               predicted_tokens=toks, static_nats_per_token=nats_st / toks, nats_per_token=nats_on / toks,
               gain_nats_per_token=gain, gain_mb_076=gain * args.stream_tokens / math.log(2) / 8e6 * 0.76,
               gain_by_tenth=tenths, relative_drift=drift, seconds=dt, tokens_per_s=toks / dt,
               gpu=torch.cuda.get_device_name(), job=os.environ.get('SLURM_JOB_ID', ''))
    json.dump(res, open(f'{args.out}/result.json', 'w'), indent=1)
    print('RESULT ' + json.dumps(res), flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
