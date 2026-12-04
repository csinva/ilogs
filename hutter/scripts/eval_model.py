"""GPU scoring of an fx2-cmix-T transformer checkpoint: cross entropy of the transformer alone on a data dir.

Model: the config of --recipe (default training_recipes.cooldown = the shipped model's: int4 weights, 8-bit
activations, fp32, flex attention) built by fxmodel.load_recipe_model with --checkpoint loaded strictly; if
<checkpoint dir>/model.json lists loop_layers (finetune.py output), the gated second pass is added first.
Scoring: every article in file order (CollatedArticlesDataLoader.iter_ordered_micro_batches, micro batches of 131,072
positions packed as in training). Every article is its own document, so this parallel forward gives the per-token
predictions the compressor's sequential transformer computes (checked against cpp_infer, scripts/lphp01_cpp_check.sbatch).
Prints/appends one JSON line: predicted tokens, nats, nats/token, bits/token and the implied transformer-only code size.
Run from the upstream work dir:  python eval_model.py --data DIR [--checkpoint PATH] [--out results.jsonl] [--tag NAME]
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import load_recipe_model
from pysrc.data import CollatedArticlesDataLoader

p = argparse.ArgumentParser()
p.add_argument('--recipe', default='training_recipes.cooldown')
p.add_argument('--checkpoint', default='models/6m-q4-fp32.tch')
p.add_argument('--data', required=True)
p.add_argument('--micro-tokens', type=int, default=131072)
p.add_argument('--out', default='')
p.add_argument('--tag', default='')
args = p.parse_args()

dev = torch.device('cuda'); torch.cuda.set_device(0)
meta_path = os.path.join(os.path.dirname(args.checkpoint), 'model.json')
layers = json.load(open(meta_path)).get('loop_layers', []) if os.path.exists(meta_path) else []
on_build = None
if layers:
    import looped
    on_build = lambda m: looped.add_loop(m, layers)
model = load_recipe_model(args.recipe, args.checkpoint, dev, on_build=on_build, force_strict=True).eval()
data = CollatedArticlesDataLoader(
    tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
    article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
    micro_batch_tokens=args.micro_tokens, gradient_accumulation_steps=1, max_article_tokens=2**17,
    max_merge_tokens=None, device=dev, rank=0, world_size=1)
nats, toks, t0 = 0.0, 0, time.perf_counter()
with torch.inference_mode():
    for _, mb in data.iter_ordered_micro_batches():
        nats += float(model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                            output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                            override_window_size=None))
        toks += int(mb.loss_mask.sum())
dt = time.perf_counter() - t0
r = dict(tag=args.tag, checkpoint=args.checkpoint, loop_layers=layers, recipe=args.recipe, data=args.data,
         predicted_tokens=toks, nats=nats, nats_per_token=nats / toks, bits_per_token=nats / toks / math.log(2),
         transformer_only_code_bytes=nats / math.log(2) / 8, seconds=dt, tokens_per_s=toks / dt,
         gpu=torch.cuda.get_device_name())
print('EVAL ' + json.dumps(r), flush=True)
if args.out:
    with open(args.out, 'a') as f:
        f.write(json.dumps(r) + '\n')
os._exit(0)
