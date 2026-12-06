#!/usr/bin/env python3
"""GPU scorer for neif2 transformer checkpoints on the training package (one GPU, no torchrun).

Builds the model exactly as neif2's trainer does (train3/tree/rx3a.build_model: tft config, paket head, value
embeddings, AttnRes), loads a state dict and reports nats/token over the scored positions of the package, on all
documents and on every subset file given.  Per-document loss sums are saved, so any other subset can be scored later
from the .npz without running the model again (nt/subsets.py score-npz).

  source nt/env.sh; PKG=<package dir> $NT_PY score.py --ckpt X.tch --phase fp32 --out R.json \
      [--mixed qrow.npz] [--subset name=file.npy ...] [--only file.npy] [--compile] [--dump-docs 3 --dump-dir D]

--phase fp32  : the strict numerics of neif2's evaluation (int4/2-bit weights q*bf16(scale), int8 activations,
                fp32 activations, flex attention) = rx3a.full_eval of the 'fp32' stage. Needs a strict checkpoint.
--phase bf16  : the bf16 training numerics (no quantization, flash-attn).
--phase qat   : the QAT forward (fake-quant, bf16 activations), e.g. a QAT checkpoint with --mixed.
--only        : score only these documents (doc indices into the package, .npy int64), e.g. a subset for speed.
--dump-docs k : also write the inputs (rows, channels, priors, targets) and per-row model probabilities of the first
                k scored documents to --dump-dir, for the C++ cross-check (nt/cpp_check).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time

T3 = os.environ.get("NT_TRAIN3", "/data20/chandan.singh/hutter/neif2/train3")
sys.path.insert(0, T3 + "/tree")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import rx3a  # noqa: E402  (puts TFT_TREE on sys.path, installs safe_prefetch)
from tft import runner as tftrun  # noqa: E402


def prefetch(it, n=3):
    q: queue.Queue = queue.Queue(maxsize=n)
    end = object()

    def run():
        try:
            for x in it:
                q.put(x)
        except BaseException as e:  # noqa: BLE001
            q.put(e)
            return
        q.put(end)

    threading.Thread(target=run, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise RuntimeError("loader failed") from x
        yield x


NOQUANT = ["mlp_quantization", "attention_full_rank_quantization", "attention_low_rank_quantization",
           "qkv_quantization", "kimi_linear_full_rank_quantization", "kimi_linear_low_rank_quantization",
           "embedding_quantization", "prior_embedding_quantization", "unembedding_quantization"]


def build(cfg_path, phase, ckpt, mixed, device, ov=None, noquant=False):
    cfgj = json.load(open(cfg_path))
    cfgj["overrides"].update(ov or {})
    if noquant:   # no fake quantization at all: weights as stored (q*s for a strict checkpoint), fp32 activations
        cfgj["overrides"].update({k: None for k in NOQUANT})
    raw, cfg = rx3a.build_model(cfgj, phase, device, True)
    rx3a.load_init(raw, ckpt, strict=(phase == "fp32" and not noquant and not ov), device=device, main=True)
    if mixed and phase in ("qat", "fp32"):
        rx3a.install_mixed(raw, mixed, True)
    raw.eval()
    return raw, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--phase", default="fp32", choices=["fp32", "bf16", "qat"])
    ap.add_argument("--cfg", default="/data20/chandan.singh/hutter/neif2/ckpt/arch_cfg.json")
    ap.add_argument("--mixed", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", action="append", default=[], help="name=docs.npy (aggregated from the per-doc sums)")
    ap.add_argument("--only", default="", help="docs.npy: run the model only on these documents")
    ap.add_argument("--compile", action="store_true", help="torch.compile compute_logits (bf16/qat phases)")
    ap.add_argument("--dump-docs", type=int, default=0)
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--ov", default="", help="JSON of TransformerConfig overrides")
    ap.add_argument("--noquant", action="store_true", help="fp32 phase without weight/activation fake-quant (gap anatomy)")
    ap.add_argument("--max-groups", type=int, default=0, help="debug: stop after this many micro-batches")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    t0 = time.time()
    raw, cfg = build(a.cfg, a.phase, a.ckpt, "" if a.noquant else a.mixed, device, json.loads(a.ov) if a.ov else None, a.noquant)
    data = tftrun.make_data_loader(1, device, 0, 1)
    n_docs = data.n_articles
    docs = np.arange(n_docs) if not a.only else np.sort(np.load(a.only).astype(np.int64))
    groups = list(data._iter_micro_batch_articles(docs.tolist(), drop_last=False))
    if a.max_groups:
        groups = groups[: a.max_groups]
    print("model + loader in %.0f s: %d documents in package, scoring %d in %d micro-batches of %d positions"
          % (time.time() - t0, n_docs, len(docs), len(groups), data.micro_batch_tokens), flush=True)

    logits_fn = raw.compute_logits
    if a.compile:
        logits_fn = torch.compile(raw.compute_logits)
    doc_loss = np.zeros(n_docs, np.float64)
    doc_cnt = np.zeros(n_docs, np.int64)
    dumped = 0
    if a.dump_docs:
        os.makedirs(a.dump_dir, exist_ok=True)
    t1 = time.time()
    n_pos = 0
    with torch.no_grad():
        for gi, (g, mb) in enumerate(prefetch((g, data._make_micro_batch(g)) for g in groups)):
            logits = logits_fn(input_tokens=mb.input_tokens, priors=mb.priors,
                               cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
            lp = torch.log_softmax(logits.float().view(-1, logits.size(-1)), -1)
            tgt = mb.output_tokens.flatten()
            nll = -lp.gather(1, tgt[:, None])[:, 0]
            m = mb.loss_mask.flatten()
            nll = torch.where(m, nll, torch.zeros_like(nll))
            cu = mb.cumulative_sequence_lengths.flatten().tolist()
            seg = torch.zeros(nll.numel(), dtype=torch.int64, device=device)
            for k, s in enumerate(cu[1:len(g)]):
                seg[s:] += 1
            sums = torch.zeros(len(g), dtype=torch.float64, device=device).index_add_(
                0, seg[: cu[len(g)]], nll[: cu[len(g)]].double())
            cnts = torch.zeros(len(g), dtype=torch.int64, device=device).index_add_(
                0, seg[: cu[len(g)]], m[: cu[len(g)]].long())
            doc_loss[g] = sums.cpu().numpy()
            doc_cnt[g] = cnts.cpu().numpy()
            n_pos += cu[len(g)]
            if dumped < a.dump_docs:
                for k, d in enumerate(g):
                    if dumped >= a.dump_docs or doc_cnt[d] == 0:
                        continue
                    s, e = cu[k], cu[k + 1]
                    eingabe, ziel, ziel_tok, bewerte, src, prior = data.zeilen(d)
                    np.savez(os.path.join(a.dump_dir, "doc%07d.npz" % d), doc=d, eingabe=eingabe,
                             ziel_tok=ziel_tok, bewerte=bewerte,
                             priors=mb.priors[0, s:e].cpu().numpy(),
                             probs=lp[s:e].exp().cpu().numpy().astype(np.float32),
                             nll=nll[s:e].cpu().numpy())
                    dumped += 1
            if gi % 200 == 0:
                el = time.time() - t1
                print("  %d/%d micro-batches, %.0f s, %.0f positions/s, running %.5f nats/token"
                      % (gi + 1, len(groups), el, n_pos / max(el, 1e-9), doc_loss.sum() / max(doc_cnt.sum(), 1)),
                      flush=True)
    el = time.time() - t1
    res = {"ckpt": a.ckpt, "phase": a.phase, "mixed": a.mixed, "pkg": os.environ.get("PKG"), "n_docs_scored": int(len(docs)),
           "positions": int(n_pos), "seconds": el, "positions_per_s": n_pos / el, "subsets": {}}

    def agg(idx):
        L, C = float(doc_loss[idx].sum()), int(doc_cnt[idx].sum())
        return {"nats_per_tok": L / max(C, 1), "bits_per_tok": L / max(C, 1) / math.log(2), "n_scored": C,
                "nats_sum": L, "n_docs": int(len(idx))}

    res["scored"] = agg(docs)
    for s in a.subset:
        name, path = s.split("=", 1)
        idx = np.load(path).astype(np.int64)
        miss = np.setdiff1d(idx, docs)
        res["subsets"][name] = agg(idx) if len(miss) == 0 else {"error": "%d docs not scored" % len(miss)}
    np.savez(os.path.splitext(a.out)[0] + ".perdoc.npz", loss=doc_loss, cnt=doc_cnt)
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
