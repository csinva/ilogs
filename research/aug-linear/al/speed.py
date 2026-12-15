"""Throughput of Luxical-Two vs Aug-Linear (raw strings -> per-document scores), on FineWeb-Edu test docs.

luxical : Luxical-Two embedding on CPU (native API), threads pinned via RAYON/NUMBA/OMP_NUM_THREADS.
v2      : Aug-Linear with cached n-grams on CPU: regex word tokenization, 1-2-grams, dict lookup into the
          table of train-seen n-grams, per-document sum of the cached rows. --width 1 is the linear
          model (one coefficient per n-gram, binary task); --width 1024 caches the n-gram embeddings
          instead (for a non-linear head). Workers = forked processes sharing the table.
v1      : Aug-Linear with the LM at test time on one GPU: per batch of documents, extract n-grams (CPU
          workers), embed every unique n-gram in the batch with the LM (al.embed_ngrams.embed_ids),
          sum per document. --cache keeps embeddings of train-seen n-grams on the GPU and runs the LM
          only on the rest.
Model loading, table building and compilation warm-up are excluded; timing covers text -> vectors/scores.

Usage: python -m al.speed luxical --threads 12
       python -m al.speed v2 --threads 12 --width 1
       python -m al.speed v1 --model voyage-4-nano [--cache]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results" / "speed"
TASK = "fineweb_edu"


def corpus(n=None):
    from al.tasks import load_split

    texts = load_split(TASK, "test")[0]
    return texts[:n] if n else texts


def report(name, texts, sec, extra=None):
    mib = sum(len(t.encode()) for t in texts) / 2**20
    r = {"method": name, "docs": len(texts), "MiB": mib, "sec": sec, "docs_s": len(texts) / sec, "MiB_s": mib / sec,
         "host": os.uname().nodename, "cpu": _cpu()} | (extra or {})
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


def _cpu():
    for l in open("/proc/cpuinfo"):
        if l.startswith("model name"):
            return l.split(":", 1)[1].strip()


def run_luxical(a):
    from huggingface_hub import snapshot_download

    import luxical

    texts = corpus(a.n)
    model = luxical.load_model(snapshot_download("DatologyAI/luxical-two"))
    model.batch_embed_texts(texts[:2000])  # warm-up (numba JIT)
    t0 = time.time()
    model.batch_embed_texts(texts)
    report(f"luxical-two_cpu{a.threads}", texts, time.time() - t0, {"threads": a.threads})


# ---- v2: cached n-gram table on CPU -------------------------------------------------------------
_V = None
_T = None


def _v2_work(texts):
    from al.ngrams import doc_ngrams

    out = np.zeros((len(texts), _T.shape[1]), np.float32)
    get = _V.get
    for i, t in enumerate(texts):
        rows = [j for j in map(get, doc_ngrams(t, 2)) if j is not None]
        if rows:
            out[i] = _T[rows].sum(0)
    return out


def run_v2(a):
    global _V, _T
    import pyarrow.parquet as pq
    from multiprocessing import get_context

    from al.tasks import WORK

    tab = pq.read_table(WORK / "ngrams" / f"{TASK}_n2" / "ngrams.parquet")
    seen = tab["train_df"].to_numpy() > 0
    grams = tab["ngram"].filter(seen).to_pylist()
    _V = {g: i for i, g in enumerate(grams)}
    _T = np.random.default_rng(0).standard_normal((len(grams), a.width), dtype=np.float32)
    texts = corpus(a.n)
    chunks = [texts[i : i + 256] for i in range(0, len(texts), 256)]
    with get_context("fork").Pool(a.threads) as p:
        p.map(_v2_work, chunks[: a.threads])  # warm-up
        t0 = time.time()
        p.map(_v2_work, chunks, chunksize=1)
        sec = time.time() - t0
    report(f"auglinear-v2_w{a.width}_cpu{a.threads}", texts, sec, {"threads": a.threads, "table_rows": len(grams),
                                                                  "width": a.width})


# ---- v1: LM at test time on GPU ------------------------------------------------------------------
def _v1_ngrams(texts):
    from al.ngrams import doc_ngrams

    return [doc_ngrams(t, 2) for t in texts]


def run_v1(a):
    import pyarrow.parquet as pq
    import scipy.sparse as sp
    import torch
    from multiprocessing import get_context

    from al.embed_ngrams import MODELS, embed_ids, load_model, tokenize
    from al.tasks import WORK

    device = torch.device("cuda")
    tok, model, pool, dim = load_model(a.model, a.ckpt, device)
    model = torch.compile(model, dynamic=True)
    pad_id = tok.pad_token_id or 0
    cache = None
    if a.cache:
        # Cached embeddings of every train-seen n-gram (as produced offline by al.embed_ngrams).
        tab = pq.read_table(WORK / "ngrams" / f"{TASK}_n2" / "ngrams.parquet")
        grams = tab["ngram"].filter(tab["train_df"].to_numpy() > 0).to_pylist()
        cache = {g: i for i, g in enumerate(grams)}
        d = dim or model.config.hidden_size
        cache_E = torch.randn(len(grams), d, dtype=torch.bfloat16, device=device)
    texts = corpus(a.n)
    batches = [texts[i : i + a.batch_docs] for i in range(0, len(texts), a.batch_docs)]
    ex = get_context("fork").Pool(a.workers)

    def one(batch_grams):
        vocab = {}
        rows, cols = [], []
        for r, gs in enumerate(batch_grams):
            for g in gs:
                rows.append(r)
                cols.append(vocab.setdefault(g, len(vocab)))
        uniq = list(vocab)
        D = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(batch_grams), len(uniq)))
        if cache is not None:
            hit = np.array([cache.get(g, -1) for g in uniq])
            miss = np.flatnonzero(hit < 0)
            E = torch.empty((len(uniq), cache_E.shape[1]), dtype=torch.bfloat16, device=device)
            hi = np.flatnonzero(hit >= 0)
            E[torch.from_numpy(hi).to(device)] = cache_E[torch.from_numpy(hit[hi]).to(device)]
            if len(miss):
                Em, _ = embed_ids(model, tokenize(tok, [uniq[i] for i in miss], pool), pool, dim, device, pad_id, a.token_budget)
                E[torch.from_numpy(miss).to(device)] = Em
            n_lm = len(miss)
        else:
            E, _ = embed_ids(model, tokenize(tok, uniq, pool), pool, dim, device, pad_id, a.token_budget)
            n_lm = len(uniq)
        Dt = torch.sparse_csr_tensor(torch.from_numpy(D.indptr).to(device), torch.from_numpy(D.indices).to(device),
                                     torch.from_numpy(D.data).to(device), size=D.shape)
        X = (Dt @ E.float()).cpu()
        return n_lm, len(uniq)

    def extract_async(batch):
        k = a.workers
        return ex.map_async(_v1_ngrams, [batch[i * len(batch) // k : (i + 1) * len(batch) // k] for i in range(k)])

    one(_v1_ngrams(batches[0][:512]))  # warm-up / compile
    torch.cuda.synchronize()
    t0 = time.time()
    n_lm = n_uniq = 0
    nxt = extract_async(batches[0])
    for bi in range(len(batches)):
        cur = [g for part in nxt.get() for g in part]
        if bi + 1 < len(batches):  # extract the next batch's n-grams while the GPU embeds this one
            nxt = extract_async(batches[bi + 1])
        a_, b_ = one(cur)
        n_lm += a_
        n_uniq += b_
    torch.cuda.synchronize()
    sec = time.time() - t0
    name = f"auglinear-v1_{a.model}{'_cache' if a.cache else ''}_gpu1"
    report(name, texts, sec, {"gpu": torch.cuda.get_device_name(), "batch_docs": a.batch_docs,
                              "lm_ngrams": n_lm, "unique_ngrams_per_batch_total": n_uniq})
    ex.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["luxical", "v2", "v1"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--width", type=int, default=1)
    ap.add_argument("--model", default="voyage-4-nano")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--batch-docs", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--token-budget", type=int, default=65536)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    {"luxical": run_luxical, "v2": run_v2, "v1": run_v1}[a.mode](a)
