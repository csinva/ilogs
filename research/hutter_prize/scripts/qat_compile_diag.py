"""Which part of the quantized (QAT) fx2-cmix-T model does torch.compile (inductor) compute differently?

Loads the quantize recipe with the shipped weights (no gradient checkpointing), computes the loss of one fixed micro
batch in eager mode, then compiles one kind of submodule at a time (its forward wrapped in torch.compile) and prints
the relative change of the loss. Run from the upstream work dir:  python qat_compile_diag.py --data DIR
"""
import argparse, os, sys
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastloader, fastpath
from fxmodel import load_recipe_model
import pysrc.model as M
import torch._inductor.config as ic

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--fix', default='', help='comma list: cast (bitcast bf16 scale round trip), div (keep true division)')
args = p.parse_args()
ic.emulate_precision_casts = True
if args.fix:
    import qat_compile_fix
    qat_compile_fix.apply(args.fix.split(','))
dev = torch.device('cuda'); torch.cuda.set_device(0)
fastpath.tile_rope()
M.Transformer.maybe_checkpoint = lambda self, f, *a, **k: f(*a, **k)
model = load_recipe_model('training_recipes.quantize', 'models/6m-q4-fp32.tch', dev, force_strict=True)
model.train()
kw = dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
          article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
          micro_batch_tokens=131072, gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None,
          device=dev, rank=0, world_size=1)
it = iter(fastloader.ProcessLoader(kw, dev, pack=1, workers=1, slots=1))
mb = next(it).micro_batches[0]


def loss():
    with torch.no_grad():
        return float(model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                           output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                           override_window_size=None))


ref = loss()
print(f'eager loss {ref:.4f}', flush=True)
kinds = {
    'MLP': lambda m: isinstance(m, M.MLP),
    'Attention (softmax)': lambda m: type(m).__name__ == 'Attention',
    'KimiLinearAttention': lambda m: type(m).__name__ == 'KimiLinearAttention',
    'CastedLinear (all)': lambda m: type(m).__name__ == 'CastedLinear',
    'CastedEmbedding': lambda m: type(m).__name__ == 'CastedEmbedding',
    'Quantizer modules': lambda m: 'Quantiz' in type(m).__name__ and isinstance(m, torch.nn.Module),
    'Block (whole)': lambda m: isinstance(m, M.Block),
}
print('module types:', sorted({type(m).__name__ for m in model.modules()}), flush=True)
for name, sel in kinds.items():
    mods = [m for m in model.modules() if sel(m)]
    saved = [(m, m.forward) for m in mods]
    for m in mods:
        m.forward = torch.compile(m.forward)
    try:
        l = loss()
        print(f'{name:24s} ({len(mods):3d} modules): loss {l:.4f}  rel diff {(l - ref) / ref:+.3e}', flush=True)
    except Exception as e:
        print(f'{name:24s}: error {type(e).__name__}: {str(e)[:200]}', flush=True)
    for m, f in saved:
        m.forward = f
    torch._dynamo.reset()
os._exit(0)
