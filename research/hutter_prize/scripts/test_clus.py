"""CPU checks of the cluster experiment code (fastloader.make_ds subsets, clus_delta deltas / freezing, a short LoRA
fit on a subset). No GPU: the model runs with attention_implementation='sdpa' and upstream's per-step PyTorch
reference of the KDA layers (pysrc/kda_reference.py) on short documents, so losses are close to, not equal to, the
GPU kernels'.
Run from the upstream work dir:  CUDA_VISIBLE_DEVICES= python test_clus.py [SUBSET.npy]
"""
import dataclasses, json, multiprocessing as mp, os, sys, tempfile, time
from multiprocessing import shared_memory
import numpy as np
import torch

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.cuda.set_device = lambda *a, **k: None  # the recipes select a GPU before they build the config
import clus_delta, fastloader, fastpath
from fxmodel import recipe_config
import pysrc.optimizer as O
from pysrc.model import Transformer
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig
import pysrc.model as M
import pysrc.kda_reference as KR

# the fla kernels are Triton (GPU only): swap in the reference forms
M.chunk_kda = lambda q, k, v, g, beta, A_log, dt_bias, cu_seqlens, **kw: (
    KR.kda_recurrent_reference(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, dtype=torch.float32).to(q.dtype), None)
M.causal_conv1d = lambda x, weight, activation, cu_seqlens: (KR.causal_conv1d_silu_reference(x, weight, cu_seqlens).to(x.dtype), None)
M.FusedRMSNormGated.forward = lambda self, x, g: KR.fused_rmsnorm_gated_reference(x, g, self.weight).to(x.dtype)

R = '/data20/chandan.singh/hutter'
D = f'{R}/train_data'
SUB = sys.argv[1] if len(sys.argv) > 1 else f'{R}/clus/c40s.npy'
cpu = torch.device('cpu')
torch.manual_seed(0)


def KW(**k):
    return dict(dict(tokens_filename=f'{D}/ppmd-bytes.uint8', priors_filename=f'{D}/ppmd-probs.float16',
                     article_boundaries_filename=f'{D}/article-boundaries.int32', mmap=True, epochs=2, micro_batch_tokens=131072,
                     gradient_accumulation_steps=8, max_article_tokens=2**17, max_merge_tokens=None, device=cpu, rank=0, world_size=1), **k)


# 1. subsets in the loader
b = np.fromfile(f'{D}/article-boundaries.int32', dtype=np.int32).astype(np.int64)
arts = np.load(SUB)
ds, pieces = fastloader.make_ds(KW(articles_file=SUB))
st = np.asarray(ds._article_starts)
owner = np.searchsorted(b, st[:-1], side='right') - 1
assert set(owner[pieces]) == set(arts.tolist()) and (np.diff(pieces) > 0).all()
tok = int((st[pieces + 1] - st[pieces] - 1).sum())
assert all(sorted(q.tolist()) == pieces.tolist() for q in ds._permutations) and not np.array_equal(*ds._permutations)
og = fastloader.ordered_groups(ds, 8, pieces)
assert [a for g in og for mbg in g for a in mbg] == pieces.tolist()
print(f'1. subset {os.path.basename(SUB)}: {len(arts)} articles = {len(pieces)} pieces, {tok} predicted tokens, '
      f'{ds._batches_per_epoch} batches per epoch (tokens / 2^20 = {tok / 2**20:.2f}), ordered pass {len(og)} groups: ok')
full, none = fastloader.make_ds(KW())
assert none is None and full._total_batches > 100 * ds._total_batches
if os.path.exists(f'{R}/clus/giant.npy'):
    g, gp = fastloader.make_ds(KW(articles_file=f'{R}/clus/giant.npy', epochs=1))
    print(f'   giant article: {len(gp)} pieces, {g._total_batches} batches per epoch')

# 2. the worker fills a slot with exactly the subset's tokens (one training batch and one ordered group)
for ordered in (False, True):
    M, L, V = 8, 131072, ds.vocabulary_size
    off, slot_bytes = fastloader._layout(L, V, M)
    shm = shared_memory.SharedMemory(create=True, size=slot_bytes)
    q, sem = mp.Queue(), [mp.Semaphore(1)]
    pr = mp.Process(target=fastloader._worker, args=(0, 1, KW(articles_file=SUB, epochs=1), shm.name, 1, sem, q, M, 1, os.getpid(), 0, ordered), daemon=True)
    pr.start()
    idx, slot, epoch, frac, last, cus = q.get(timeout=600)
    buf = np.frombuffer(shm.buf, dtype=np.uint8)
    groups = og[0] if ordered else next(iter(ds._iter_batch_article_groups(ds._permutations[0])))
    n_ok = 0
    for m, grp in enumerate(groups):
        pos = 0
        for a in grp:
            s, e = int(st[a]), int(st[a + 1])
            assert owner[a] in arts
            assert np.array_equal(buf[off['inp'] + m * L + pos: off['inp'] + m * L + pos + e - s - 1], ds._tokens[s:e - 1])
            assert np.array_equal(buf[off['out'] + m * L + pos: off['out'] + m * L + pos + e - s - 1], ds._tokens[s + 1:e])
            pos += e - s - 1; n_ok += 1
        assert buf[off['mask'] + m * L: off['mask'] + (m + 1) * L].sum() == pos
    pr.terminate(); del buf; shm.close(); shm.unlink()
    print(f'2. worker ({"ordered" if ordered else "training"}): first batch holds {n_ok} subset pieces, tokens and masks identical: ok')

# 3. deltas on the bf16 model (CPU, sdpa)
cfg = dataclasses.replace(recipe_config('training_recipes.train_6m'), attention_implementation='sdpa')
sd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load('models/6m.tch', map_location='cpu').items()}


def build(specs):
    m = Transformer(cfg)
    m.load_state_dict(sd)
    return m, (clus_delta.add(m, specs) if specs else [])


small = fastloader.make_ds(KW(articles_file=SUB, epochs=40, micro_batch_tokens=1024, gradient_accumulation_steps=1, max_article_tokens=512))[0]
fwd = lambda m, mb: m(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                      cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
it = small._iter_no_prefetch()
batches = [next(it) for _ in range(2)]
ntok = sum(int(bt.micro_batches[0].loss_mask.sum()) for bt in batches)
loss = lambda m: sum(float(fwd(m, bt.micro_batches[0])) for bt in batches) / ntok
base, _ = build([])
base.eval()
with torch.no_grad():
    l0 = loss(base)
SPECS = [r'mlp\.(up|down)$:lora=4', r'mlp\.up$:bias', r'^embedding$:bias', r'^unembedding$:bias']
m, dl = build(SPECS)
with torch.no_grad():
    l1 = loss(m)
assert l1 == l0, (l0, l1)
n_delta = sum(d[2] for d in dl)
assert n_delta == 12 * 2 * 4 * (192 + 768) + 12 * 768 + 192 + 205, n_delta
names = clus_delta.freeze(m, 'lora_|delta_bias')
stt = clus_delta.delta_stats(m)
assert stt['trainable_params'] == n_delta and not stt['all_trainable']
print(f'3. deltas: {len(dl)} modules, {n_delta} parameters, {stt["delta_bytes"] / 1e3:.1f} KB of S (both copies); loss at start {l1:.5f} = base {l0:.5f} '
      f'(512-token pieces, reference KDA): ok')

# 4. a short fit of the deltas only: loss falls, base weights do not move, checkpoint reloads
ocfg = OptimizerConfig(learning_rate_multiplier_schedule=lambda f: 1.0,
                       second_order_config=MuonConfig(base_learning_rate=2e-3, weight_decay=0.1, momentum=0.95, adjust_lr_fn='match_rms_adamw'),
                       adamw_config=AdamWConfig(base_learning_rate=2e-3, weight_decay=0.01, betas=(0.95, 0.99)))
opt = O.make_optimizers(m, ocfg)
fastpath.use_batched_muon(opt)
clus_delta.trim(opt)
assert sum(len(g['params']) for o in (opt.second_order, opt.adamw) for g in o.param_groups) == len(names)
m.train()
t0 = time.time()
for step in range(8):
    opt.update_learning_rate_schedule(fraction_done=0.0)
    for bt in batches:
        (fwd(m, bt.micro_batches[0]) / ntok).backward()
    opt.step(); opt.zero_grad()
m.eval()
with torch.no_grad():
    l2 = loss(m)
moved = max(float((m.state_dict()[k] - v).abs().max()) for k, v in sd.items())
assert l2 < l1 - 0.005 and moved == 0.0, (l1, l2, moved)
with tempfile.TemporaryDirectory() as td:
    torch.save(m.state_dict(), f'{td}/m.tch')
    m2 = Transformer(cfg); clus_delta.add(m2, SPECS); m2.load_state_dict(torch.load(f'{td}/m.tch'))
    with torch.no_grad():
        assert loss(m2.eval()) == l2
print(f'4. 8 steps on {ntok} tokens, deltas only: {l1:.5f} -> {l2:.5f} nats/token, base weights unchanged, reload exact ({time.time() - t0:.0f} s): ok')

# 5. --train-only on existing tensors, and the result summary
m, _ = build([])
names = clus_delta.freeze(m, r'blocks\.5\.mlp\.')
stt = clus_delta.delta_stats(m)
assert names == ['blocks.5.mlp.up.weight', 'blocks.5.mlp.down.weight'] and stt['trainable_params'] == 2 * 192 * 768
opt = O.make_optimizers(m, ocfg); fastpath.use_batched_muon(opt); clus_delta.trim(opt)
m.train()
(fwd(m, batches[0].micro_batches[0]) / ntok).backward(); opt.step(); opt.zero_grad()
ch = sorted(k for k, v in sd.items() if not torch.equal(m.state_dict()[k], v))
assert ch == sorted(names), ch
ev = {'c40s': dict(nats=1.19 * tok, tokens=tok, nats_per_token=1.19)}
ei = {'c40s': dict(nats=1.20 * tok, tokens=tok, nats_per_token=1.20)}
s = clus_delta.summary(ev, ei, stt)
print(f'5. one MLP as the delta: {stt["trainable_params"]} parameters = {stt["delta_bytes"] / 1e3:.0f} KB of S (both copies); a 0.010 gain on this subset '
      f'(share {tok / clus_delta.STREAM_TOKENS:.4f}) gives net_mb_tiled {s["net_mb_tiled"]:+.2f}: ok')
assert clus_delta.parse_sets(SUB, []) == [('c40s', SUB)] or len(sys.argv) > 1
assert clus_delta.parse_sets('', ['all', 'x=/a/b.npy', '/c/r25.npy']) == [('all', None), ('x', '/a/b.npy'), ('r25', '/c/r25.npy')]

# 6. the int4 QAT model with deltas (quantize recipe config on CPU): same start, only the deltas train
qp = next((q for q in (f'{R}/runs/v1/model.tch', f'{R}/runs/qat/q02_e16_lrh/model.tch') if os.path.exists(q)), '')  # baseline v1 once it exists
if qp:
    import qat_compile_fix
    qat_compile_fix.apply(['pre'])
    qcfg = dataclasses.replace(recipe_config('training_recipes.quantize'), attention_implementation='sdpa')
    qsd = {k.removeprefix('_orig_mod.'): v for k, v in torch.load(qp, map_location='cpu').items()}
    q = Transformer(qcfg); q.load_state_dict(qsd)
    q.eval()
    with torch.no_grad():
        q0 = loss(q)
    clus_delta.add(q, [r'mlp\.(up|down)$:lora=4', r'^embedding$:bias'])
    with torch.no_grad():
        assert loss(q) == q0
    names = clus_delta.freeze(q, 'lora_|delta_bias')
    opt = O.make_optimizers(q, ocfg); fastpath.use_batched_muon(opt); clus_delta.trim(opt)
    q.train()
    for step in range(4):
        opt.update_learning_rate_schedule(fraction_done=0.0)
        for bt in batches:
            (fwd(q, bt.micro_batches[0]) / ntok).backward()
        opt.step(); opt.zero_grad()
    q.eval()
    with torch.no_grad():
        q1 = loss(q)
    assert q1 < q0 and all(torch.equal(q.state_dict()[k], v) for k, v in qsd.items())
    print(f'6. int4 model {os.path.basename(os.path.dirname(qp))} + deltas: {q0:.5f} -> {q1:.5f} nats/token in 4 steps, quantized weights and scales unchanged: ok')
print('all ok')
