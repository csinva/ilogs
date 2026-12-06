"""Article subsets and cluster assignments for the per-cluster delta experiments (report 01 clusters; CPU only).

Writes to --out (default /data20/chandan.singh/hutter/clus):
  <name>.npy                    article indices (into article-boundaries.int32) of one subset: the --articles /
                                --eval-articles files of train_scratch.py, qat_train.py and score_model.py
  assign_<method>.npy           int16 cluster id per article (-1 = none), and <method>_c<j>.npy per cluster
  manifest.json                 per subset / cluster: articles, tokens, share of the stream, nats/token of the shipped
                                int4 model (--base-nats), and per assignment the cost of telling the decoder the ids

Subsets (stage A):
  --contig NAME:FRAC:TOKENS     consecutive articles from the first one starting at or after FRAC of the stream
  --random NAME:TOKENS[:SEED]   random articles of at most 2^17 tokens (the control for specialization)
  --range NAME:A0:A1            articles A0..A1-1
Assignments (stage B):
  --segments K                  K runs of consecutive articles with equal token counts (ids are free: K boundaries)
  --kmeans K [K ...] --feats F  token-weighted k-means on the z-scored article features of score_model.py
                                --save-article-feats (--feat-cols a:b picks columns, e.g. 0:192 = the first layer)
  --reassign NAME F1 F2 ...     loss-based: each article goes to the model whose per-token nats file (score_model.py
                                --save-token-nats over the whole stream, one per cluster delta) codes it best
Id cost of an assignment, bytes: order 0 = articles x H(id); order 1 = articles x H(id | id of the previous article);
runs = one (id, length) pair per run of equal ids. The cheapest is what the archive would pay.
Run:  python clus_make.py [--data DIR] [options]
"""
import argparse, json, math, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--data', default='/data20/chandan.singh/hutter/train_data')
p.add_argument('--out', default='/data20/chandan.singh/hutter/clus')
p.add_argument('--base-nats', default='/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',
               help='float32 nats per token of a reference model (score_model.py --save-token-nats); "" = none')
p.add_argument('--contig', nargs='*', default=[])
p.add_argument('--random', nargs='*', default=[])
p.add_argument('--range', nargs='*', default=[])
p.add_argument('--segments', type=int, nargs='*', default=[])
p.add_argument('--kmeans', type=int, nargs='*', default=[])
p.add_argument('--feats', default='')
p.add_argument('--feat-cols', default='')
p.add_argument('--feat-tag', default='', help='suffix of the k-means assignment names (e.g. the layer)')
p.add_argument('--iters', type=int, default=60)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--reassign', nargs='*', default=[])
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

b = np.fromfile(f'{args.data}/article-boundaries.int32', dtype=np.int32).astype(np.int64)
lens = np.diff(b)
n_art, n_tok = len(lens), int(b[-1])
pred = lens - 1  # predicted tokens per article (a long article split into pieces loses one more per piece; ignored)
art_nats = None
if args.base_nats and os.path.exists(args.base_nats):
    nt = np.memmap(args.base_nats, np.float32, 'r')
    assert len(nt) == n_tok
    art_nats = np.add.reduceat(np.asarray(nt, dtype=np.float64), b[:-1])
MAN = f'{args.out}/manifest.json'
man = json.load(open(MAN)) if os.path.exists(MAN) else {}


def describe(arts):
    d = dict(articles=int(len(arts)), tokens=int(pred[arts].sum()), share=float(pred[arts].sum() / pred.sum()),
             first=int(arts.min()), last=int(arts.max()))
    if art_nats is not None:
        d['base_nats_per_token'] = float(art_nats[arts].sum() / max(1, pred[arts].sum()))
    return d


def save_subset(name, arts):
    arts = np.sort(np.asarray(arts, dtype=np.int64))
    np.save(f'{args.out}/{name}.npy', arts)
    man[name] = describe(arts)
    print(name, json.dumps(man[name]))


def id_cost(a):
    """bytes to send the cluster id of every article: order 0, order 1 (given the previous id), run lengths"""
    a = a[a >= 0]
    k = int(a.max()) + 1
    n = len(a)
    c0 = np.bincount(a, minlength=k).astype(float)
    h0 = -(c0[c0 > 0] / n * np.log2(c0[c0 > 0] / n)).sum()
    c1 = np.zeros((k, k))
    np.add.at(c1, (a[:-1], a[1:]), 1)
    row = c1.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        h1 = -np.nansum(c1 * np.log2(np.where(c1 > 0, c1 / row, 1))) / max(1, n - 1)
    runs = int(1 + (a[1:] != a[:-1]).sum())
    run_bits = runs * (math.log2(max(k, 2)) + 2 * math.log2(max(2.0, n / runs)) + 1)  # id + Elias-gamma-like length
    return dict(k=k, runs=runs, order0_bytes=h0 * n / 8, order1_bytes=h1 * n / 8, runs_bytes=run_bits / 8,
                best_bytes=min(h0 * n, h1 * n, run_bits) / 8)


def save_assign(name, a):
    a = a.astype(np.int16)
    np.save(f'{args.out}/assign_{name}.npy', a)
    info = dict(id_cost=id_cost(a), clusters={})
    for j in range(int(a.max()) + 1):
        arts = np.nonzero(a == j)[0]
        if not len(arts):  # e.g. an equal-token segment that falls inside one very long article
            continue
        np.save(f'{args.out}/{name}_c{j}.npy', arts)
        info['clusters'][f'{name}_c{j}'] = describe(arts)
    if art_nats is not None:  # spread of the reference loss between clusters (how different the clusters are)
        npt = np.array([c['base_nats_per_token'] for c in info['clusters'].values()])
        info['base_nats_min_max'] = [float(npt.min()), float(npt.max())]
    man['assign_' + name] = info
    print('assign_' + name, json.dumps(info['id_cost']), 'shares', [round(c['share'], 3) for c in info['clusters'].values()])


for spec in args.contig:
    name, frac, toks = spec.split(':')
    a0 = int(np.searchsorted(b[:-1], float(frac) * n_tok))
    a1 = int(np.searchsorted(np.cumsum(pred[a0:]), int(float(toks)))) + a0 + 1
    save_subset(name, np.arange(a0, min(a1, n_art)))
for spec in args.random:
    name, toks, *seed = spec.split(':')
    rng = np.random.default_rng(int(seed[0]) if seed else 0)
    cand = rng.permutation(np.nonzero(lens <= 2 ** 17)[0])
    save_subset(name, cand[:int(np.searchsorted(np.cumsum(pred[cand]), int(float(toks)))) + 1])
for spec in args.range:
    name, a0, a1 = spec.split(':')
    save_subset(name, np.arange(int(a0), int(a1)))
for k in args.segments:
    cut = np.searchsorted(np.cumsum(pred), np.arange(1, k) * pred.sum() / k)
    save_assign(f'seg{k}', np.searchsorted(cut, np.arange(n_art), side='right'))
if args.kmeans:
    import torch
    z = np.load(args.feats)
    x = z['feats'].astype(np.float32)
    if args.feat_cols:
        c0, c1 = (int(v) for v in args.feat_cols.split(':'))
        x = x[:, c0:c1]
    w = z['tokens'].astype(np.float64)
    ok = w > 0
    mu = (x[ok] * w[ok, None]).sum(0) / w[ok].sum()
    sd = np.sqrt(((x[ok] - mu) ** 2 * w[ok, None]).sum(0) / w[ok].sum()) + 1e-6
    X = torch.tensor((x - mu) / sd)
    W = torch.tensor(w, dtype=torch.float32)
    for k in args.kmeans:
        g = torch.Generator().manual_seed(args.seed)
        # k-means++ on the token weights, then Lloyd iterations with token-weighted centroids
        C = X[torch.multinomial(W, 1, generator=g)]
        for _ in range(k - 1):
            d = torch.cdist(X, C).min(1).values ** 2
            C = torch.cat([C, X[torch.multinomial(W * d + 1e-12, 1, generator=g)]])
        for it in range(args.iters):
            a = torch.cdist(X, C).argmin(1)
            new = torch.zeros_like(C).index_add_(0, a, X * W[:, None]) / torch.zeros(k).index_add_(0, a, W).clamp(min=1e-9)[:, None]
            moved = float((new - C).norm())
            C = new
            if moved < 1e-4:
                break
        a = a.numpy()
        a[~ok] = np.bincount(a[ok], minlength=k).argmax()  # articles without predicted tokens: the largest cluster
        order = np.argsort([np.average(np.nonzero(a == j)[0], weights=np.maximum(w[a == j], 1e-9)) if (a == j).any() else 0 for j in range(k)])
        save_assign(f'km{k}{args.feat_tag}', np.argsort(order)[a])  # clusters numbered by mean position in the stream
if args.reassign:
    name, files = args.reassign[0], args.reassign[1:]
    costs = np.stack([np.add.reduceat(np.asarray(np.memmap(f, np.float32, 'r'), dtype=np.float64), b[:-1]) for f in files])
    a = costs.argmin(0)
    save_assign(name, a)
    man['assign_' + name]['nats_per_token_best'] = float(costs.min(0).sum() / pred.sum())
    man['assign_' + name]['nats_per_token_each'] = [float(c.sum() / pred.sum()) for c in costs]
json.dump(man, open(MAN, 'w'), indent=1)
