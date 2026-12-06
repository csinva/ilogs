"""GPU scoring of any fx2-cmix-T transformer checkpoint on a data dir, with the loss split by position in the article.

Model (one of):
  --recipe R            build with recipe R's main() and load the checkpoint strictly (fxmodel.load_recipe_model), e.g.
                        training_recipes.cooldown for the shipped int4 model models/6m-q4-fp32.tch
  --config R [--set k=v ...]   build R's TransformerConfig (captured at Transformer construction, as train_scratch.py)
                        with overrides, then load a plain bf16 state dict (a '_orig_mod.' prefix is stripped), e.g.
                        models/6m.tch (bf16 before QAT), models/8m.tch (--set n_layers=16 ...), models/10m.tch (d_model 256);
                        --mlp-widths SPEC (as train_scratch.py) or --mlp-widths auto (widths read from the checkpoint)
                        for a model trained with per-layer MLP widths (nas_arch)
Scoring: every article in file order, eval mode, packed micro batches (same per-token predictions as the sequential C++
inference). Output JSON line: nats/token overall and per position bucket (position = index of the predicted token in its
article), and per article length bucket. --save-token-nats PATH writes float32 nats per token of the stream (0 where the
transformer predicts nothing: the first token of every article) for later analyses. --save-probs PATH writes the
distribution cmix would receive for every token (row k = distribution of token k+1, cmix's convention; files written before 2026-12-05 were off by one row, see report 01 Sec. 3.6) (float16, the format of --save-ppmd-probs): the transformer's softmax,
and PPMd's row at the first token of every article (piece), for cmix -e --load-transformer-probs PATH.
Cluster experiments (off by default; report 01 clusters): --articles FILE scores only those articles (.npy of indices
into article-boundaries.int32; the other tokens stay 0 in --save-token-nats), --delta SPEC adds clus_delta deltas before
the checkpoint is loaded (for a model.tch trained with them), --save-article-feats PATH writes an .npz for clus_make.py:
feats [articles, len(--feat-layers) x d_model] = mean over the article's positions of rms_norm(residual stream after
block L), nats and tokens per article (rows follow article-boundaries.int32; pieces of a long article are pooled).
Run from the upstream work dir:  python score_model.py --data DIR --checkpoint PATH (--recipe R | --config R) [--tag T]
"""
import argparse, dataclasses, importlib, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import load_recipe_model
from pysrc.data import CollatedArticlesDataLoader
from pysrc.model import Transformer
from torch.nn.functional import cross_entropy

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--recipe', default='')
p.add_argument('--config', default='')
p.add_argument('--set', action='append', default=[])
p.add_argument('--mlp-widths', default='', help="with --config: per-layer MLP hidden units as train_scratch.py --mlp-widths, or 'auto' = the checkpoint's")
p.add_argument('--non-strict', action='store_true', help='load the checkpoint non-strictly (e.g. a variant without activation scales)')
p.add_argument('--cfg-set', action='append', default=[], help='with --recipe: fxmodel.quant_cfg_fn overrides (QAT variants)')
p.add_argument('--levels', action='append', default=[], help="with --recipe: qat_levels 'REGEX=L[:opts]' weight levels of the matching sites (the last level of a schedule)")
p.add_argument('--micro-tokens', type=int, default=131072)
p.add_argument('--pack', type=int, default=4, help='micro batches per forward (fastloader ordered mode)')
p.add_argument('--workers', type=int, default=6, help='processes building micro batches (the eval is loader-bound otherwise)')
p.add_argument('--save-token-nats', default='')
p.add_argument('--save-probs', default='', help='float16 [n_tokens, vocab] file for cmix --load-transformer-probs')
p.add_argument('--out', default='')
p.add_argument('--tag', default='')
p.add_argument('--articles', default='', help='clusters: score only these articles')
p.add_argument('--delta', action='append', default=[], help='clus_delta spec(s) the checkpoint was trained with')
p.add_argument('--save-article-feats', default='', help='clusters: .npz of mean-pooled activations, nats and tokens per article')
p.add_argument('--feat-layers', default='5,11', help='blocks whose output is pooled for --save-article-feats')
args = p.parse_args()
assert bool(args.recipe) != bool(args.config), 'give exactly one of --recipe / --config'
POS_EDGES = [1, 32, 128, 256, 512, 1024, 2048, 4096, 16384, 2**17 + 1]
LEN_EDGES = [2, 256, 1024, 4096, 16384, 2**17 + 1]


class _Cfg(Exception):
    def __init__(self, cfg):
        self.cfg = cfg


def recipe_config(recipe):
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
if args.recipe:
    from fxmodel import quant_cfg_fn
    on_build = None
    if args.levels or args.delta:
        def on_build(m):
            if args.levels:
                import qat_levels
                qat_levels.apply_final(m, args.levels)
            if args.delta:
                import clus_delta
                clus_delta.add(m, args.delta)
    model = load_recipe_model(args.recipe, args.checkpoint, dev, force_strict=not args.non_strict,
                              cfg_fn=quant_cfg_fn(args.cfg_set) if args.cfg_set else None, on_build=on_build)
else:
    cfg = recipe_config(args.config)
    cfg = dataclasses.replace(cfg, **{k: eval(v) for k, v in (kv.partition('=')[::2] for kv in args.set)})
    model = Transformer(cfg).to(dev)
    if args.delta:
        import clus_delta
        clus_delta.add(model, args.delta)
    sd = torch.load(args.checkpoint, map_location=dev)
    if args.mlp_widths:
        import nas_arch
        nas_arch.apply_mlp_widths(model, nas_arch.infer_mlp_widths(sd, cfg.n_layers) if args.mlp_widths == 'auto'
                                  else nas_arch.parse_mlp_widths(args.mlp_widths, cfg.n_layers))
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in sd.items()}, strict=True)
model.eval()
n_params = sum(q.numel() for q in model.parameters())
data = CollatedArticlesDataLoader(
    tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
    article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1,
    micro_batch_tokens=args.micro_tokens, gradient_accumulation_steps=1, max_article_tokens=2**17,
    max_merge_tokens=None, device=dev, rank=0, world_size=1)
starts = np.asarray(data.article_starts)
import fastloader
loader = fastloader.ProcessLoader(dict(tokens_filename=f'{args.data}/ppmd-bytes.uint8', priors_filename=f'{args.data}/ppmd-probs.float16',
    article_boundaries_filename=f'{args.data}/article-boundaries.int32', mmap=True, epochs=1, micro_batch_tokens=args.micro_tokens,
    gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None, device=dev, rank=0, world_size=1,
    **(dict(articles_file=args.articles) if args.articles else {})),
    dev, pack=args.pack, workers=args.workers, slots=2 * args.workers, ordered=True)
it = iter(loader)
feat_layers, feat_acts, feats = [int(x) for x in args.feat_layers.split(',')] if args.save_article_feats else [], {}, None
if feat_layers:
    from pysrc.model import rms_norm
    file_b = np.fromfile(f'{args.data}/article-boundaries.int32', dtype=np.int32).astype(np.int64)
    owner = torch.tensor(np.searchsorted(file_b, starts[:-1], side='right') - 1, device=dev)  # file article of every piece
    feats = torch.zeros(len(file_b) - 1, len(feat_layers) * model.cfg.d_model, dtype=torch.float64, device=dev)
    for l in feat_layers:
        model.blocks[l].register_forward_hook(lambda mod, a, out, l=l: feat_acts.__setitem__(l, out))
tok_nats = np.zeros(data.n_tokens, np.float32) if args.save_token_nats else None
probs_out = None
if args.save_probs:
    V = data.vocabulary_size
    probs_out = np.memmap(args.save_probs, np.float16, 'w+', shape=(data.n_tokens, V))
    pri = np.memmap(f'{args.data}/ppmd-probs.float16', np.float16, 'r', shape=(data.n_tokens, V))
    # cmix convention (--save-ppmd-probs / --load-transformer-probs): row k = the distribution of token k+1. Rows whose
    # next token starts an article (or loader piece) get the ppmd row, like cmix's transformer path; so does the last row.
    for a in starts[1:-1]:
        probs_out[a - 1] = pri[a - 1]
    probs_out[data.n_tokens - 1] = pri[data.n_tokens - 1]
pe = torch.tensor(POS_EDGES, device=dev)
pos_n = torch.zeros(len(POS_EDGES) - 1, dtype=torch.float64, device=dev); pos_c = torch.zeros_like(pos_n)
art_nats = np.zeros(data.n_articles); mism = 0; nats, toks, t0 = 0.0, 0, time.perf_counter()
with torch.inference_mode():
    for bi, batch in enumerate(it):
      G = args.pack
      for k, mb in enumerate(batch.micro_batches):
        ids = [a for g in loader.groups[bi][k * G:(k + 1) * G] for a in g]
        act = model.compute_last_activation(input_tokens=mb.input_tokens, priors=mb.priors,
                                            cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
        logits = model.last_activation_to_logits(act, priors=mb.priors)
        l = cross_entropy(logits.view(-1, logits.size(-1)).float(), mb.output_tokens.flatten(), reduction='none')
        m = mb.loss_mask.flatten()
        l = torch.where(m, l, 0.0)
        # position of each packed slot inside its document (rows packed back to back, cu_seqlens per row)
        P = mb.input_tokens.shape[1]
        pos = torch.empty(mb.input_tokens.shape, dtype=torch.long, device=dev)
        docs = []  # (row, start, end) in packed order
        for row in range(mb.input_tokens.shape[0]):
            cu = mb.cumulative_sequence_lengths[row].tolist()
            for a, b in zip(cu[:-1], cu[1:]):
                if b > a:
                    docs.append((row, a, b))
            ar = torch.arange(P, device=dev)
            cut = torch.tensor(cu, device=dev)
            pos[row] = ar - cut[torch.searchsorted(cut, ar, right=True) - 1]
        pos = pos.flatten()
        bk = torch.bucketize(pos + 1, pe, right=True) - 1  # predicted token index = slot position + 1
        bk = bk.clamp(0, len(POS_EDGES) - 2)
        pos_n.index_add_(0, bk[m], l[m].double()); pos_c.index_add_(0, bk[m], torch.ones_like(l[m], dtype=torch.float64))
        lr = l.view(mb.input_tokens.shape).cpu().numpy()
        pr = torch.softmax(logits.float(), -1).half().view(*mb.input_tokens.shape, -1).cpu().numpy() if probs_out is not None else None
        mk = mb.loss_mask.cpu().numpy()
        real = [d for d in docs if mk[d[0], d[1]]]  # article segments (padding segments have no loss positions)
        assert len(real) == len(ids), (len(real), len(ids))
        if feats is not None:  # sum of the normalised residual stream over each article's positions
            assert mb.input_tokens.shape[0] == 1
            seg = torch.full((P,), -1, dtype=torch.long, device=dev)
            for aid, (row, a, b) in zip(ids, real):
                seg[a:b] = owner[aid]
            x = torch.cat([rms_norm(feat_acts[l][0].float()) for l in feat_layers], -1)
            feats.index_add_(0, seg[seg >= 0], x[seg >= 0].double())
        for aid, (row, a, b) in zip(ids, real):
            s = lr[row, a:b]
            mism += int(b - a != starts[aid + 1] - starts[aid] - 1)
            art_nats[aid] += float(s.sum())
            if tok_nats is not None:
                n = min(b - a, starts[aid + 1] - starts[aid] - 1)
                tok_nats[starts[aid] + 1: starts[aid] + 1 + n] = s[:n]
            if pr is not None:
                n = min(b - a, starts[aid + 1] - starts[aid] - 1)
                probs_out[starts[aid]: starts[aid] + n] = pr[row, a:a + n]  # row k predicts token k+1
        nats += float(l.sum()); toks += int(m.sum())
dt = time.perf_counter() - t0
it.close()
lens = np.diff(starts)
lb = np.clip(np.searchsorted(LEN_EDGES, lens, side='right') - 1, 0, len(LEN_EDGES) - 2)
if args.articles:  # the length buckets cover the scored pieces only
    lb[~np.isin(np.arange(len(lens)), [a for g in loader.groups for mbg in g for a in mbg])] = -1
by_len = [dict(lo=LEN_EDGES[i], hi=LEN_EDGES[i + 1], articles=int((lb == i).sum()), tokens=int((lens - 1)[lb == i].sum()),
               nats_per_token=float(art_nats[lb == i].sum() / max(1, (lens - 1)[lb == i].sum()))) for i in range(len(LEN_EDGES) - 1)]
by_pos = [dict(lo=POS_EDGES[i], hi=POS_EDGES[i + 1], tokens=int(pos_c[i]), nats_per_token=float(pos_n[i] / max(1, pos_c[i])))
          for i in range(len(POS_EDGES) - 1)]
r = dict(tag=args.tag, checkpoint=args.checkpoint, recipe=args.recipe, config=args.config, overrides=args.set, data=args.data,
         params=n_params, predicted_tokens=toks, nats=nats, nats_per_token=nats / toks,
         transformer_only_code_bytes=nats / math.log(2) / 8, by_position=by_pos, by_article_length=by_len,
         article_nats_check=float(art_nats.sum() / nats), doc_length_mismatches=mism, seconds=dt, tokens_per_s=toks / dt, gpu=torch.cuda.get_device_name(),
         job=os.environ.get('SLURM_JOB_ID', ''))
if probs_out is not None:
    probs_out.flush(); r['probs_file'] = args.save_probs
if feats is not None:
    art_tokens = np.zeros(len(file_b) - 1); art_nats_file = np.zeros(len(file_b) - 1)
    ow = owner.cpu().numpy()
    np.add.at(art_tokens, ow, np.diff(starts) - 1); np.add.at(art_nats_file, ow, art_nats)
    np.savez(args.save_article_feats, feats=(feats.cpu().numpy() / np.maximum(art_tokens, 1)[:, None]).astype(np.float32),
             nats=art_nats_file, tokens=art_tokens.astype(np.int64), layers=np.array(feat_layers), checkpoint=args.checkpoint)
    r['article_feats_file'] = args.save_article_feats
if tok_nats is not None:
    tok_nats.tofile(args.save_token_nats)
    r['token_nats_file'] = args.save_token_nats
print('SCORE ' + json.dumps(r), flush=True)
if args.out:
    with open(args.out, 'a') as f:
        f.write(json.dumps(r) + '\n')
os._exit(0)
