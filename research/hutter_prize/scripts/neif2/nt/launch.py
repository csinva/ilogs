#!/usr/bin/env python3
"""Run one of neif2's training scripts (train3/tree/rx7q.py, rx7r.py, rx3a.py, fisher_alloc_a.py) with our patches.

    torchrun --nproc_per_node 1 launch.py <script.py> <config.json>

The neif2 scripts are run unchanged (runpy); the patches are applied to the modules they import:
  NT_SUBSET=<docs.npy>   train and evaluate on these documents of the package only (doc indices).  The loader is built
                         for one epoch and its epoch permutations are replaced by seed-0 permutations of the subset, so
                         every script sees a smaller package; full_eval and the QAT probe use the subset too.
  NT_NO_SCALE_INIT=1     skip the QAT scale initialisation (continuing QAT from a checkpoint that already has its
                         weight and activation scales, e.g. the shipped container converted by np2_to_tch.py).
  NT_EVAL_EVERY_STEPS=k  (not used yet)
Everything else (resume, checkpoints, STOP file, logs) is the neif2 scripts' own behaviour.
"""
import os
import runpy
import sys

T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
sys.path.insert(0, T3 + "/tree")

import numpy as np  # noqa: E402

import rx3  # noqa: E402  (also puts TFT_TREE on sys.path)
import rx3a  # noqa: E402
from tft import runner as tftrun  # noqa: E402

SUB = os.environ.get("NT_SUBSET", "")
if SUB:
    _docs = np.sort(np.load(SUB).astype(np.int64))
    _orig_make = tftrun.make_data_loader

    def make_data_loader(epochs, device, rank, world_size):
        data = _orig_make(1, device, rank, world_size)
        assert _docs.max() < data.n_articles, "subset doc index beyond the package"
        rng = np.random.default_rng(seed=0)
        perms = [_docs[rng.permutation(len(_docs))] for _ in range(epochs)]
        bpe = [sum(1 for _ in data._iter_batch_article_groups(p)) for p in perms]
        object.__setattr__(data, "epochs", epochs)
        object.__setattr__(data, "_permutations", perms)
        object.__setattr__(data, "_batches_per_epoch", bpe)
        object.__setattr__(data, "_total_batches", sum(bpe))
        object.__setattr__(data, "_nt_docs", _docs)
        if rank == 0:
            print("NT_SUBSET %s: %d of %d documents, %d batches per epoch, %d epochs"
                  % (SUB, len(_docs), data.n_articles, bpe[0], epochs), flush=True)
        return data

    tftrun.make_data_loader = make_data_loader

    def _eval_groups(data):
        docs = getattr(data, "_nt_docs", None)
        it = range(data.n_articles) if docs is None else docs.tolist()
        return list(data._iter_micro_batch_articles(it, drop_last=False))

    import math
    import torch
    import torch.distributed as dist

    @torch.no_grad()
    def full_eval(raw, data, rank, world, device):
        raw.eval()
        groups = _eval_groups(data)
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        tok_sum = torch.zeros((), dtype=torch.float64, device=device)
        for gi in range(rank, len(groups), world):
            mb = data._make_micro_batch(groups[gi])
            loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                       output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                       override_window_size=None)
            loss_sum += loss.double()
            tok_sum += mb.loss_mask.sum().double()
        if world > 1:
            dist.all_reduce(loss_sum)
            dist.all_reduce(tok_sum)
        raw.train()
        nats = (loss_sum / tok_sum).item()
        return {"nats_per_tok": nats, "bits_per_tok": nats / math.log(2), "n_scored": int(tok_sum.item())}

    rx3.full_eval = full_eval
    rx3a.full_eval = full_eval

if os.environ.get("NT_NO_SCALE_INIT", "0") != "0":
    import pysrc.train as _pt

    def _no_scale_init(*a, **k):
        print("NT_NO_SCALE_INIT: QAT scale initialisation skipped (scales come from the init checkpoint)", flush=True)

    _pt.initialize_scales = _no_scale_init

script = sys.argv[1]
if not os.path.isabs(script):
    script = os.path.join(T3, "tree", script)
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
