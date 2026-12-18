"""Throughput (MiB/s of UTF-8 text, raw strings -> per-document outputs) on the Luxical 2.0 paper's speed corpus: the first
100,000 documents of FineWeb sample-10BT (al.fineweb_sample; the paper's Table 9 setup, as in the luxical repo's
projects/arrow_tokenize_benchmarks/bench_fineweb.py). Models are fit on FineWeb-Edu train (the dictionary holds its n-grams).

luxical : Luxical-Two embedding on CPU (native API), threads pinned via RAYON/NUMBA/OMP_NUM_THREADS.
dict    : Aug-Linear n-gram dictionary (imodelsx.auglinear.fastdict: Numba, hashed open-addressing tables, threads): per-document mean
          of the coefficients of the train n-grams found (one per n-gram: binary task).
tfidf   : sklearn TF-IDF + SGD log-loss baseline (al.baselines settings), fit on train first (fit not timed).
fasttext: fastText baseline (al.baselines settings, 1 epoch fit on train, not timed); prediction includes text cleaning.
qwen    : Qwen3-Embedding-0.6B on CPU (bf16, first 512 tokens, last-token pooling; al.embed_docs) on the first --n documents;
          the MLP head is not included (a few microseconds per document).
Model loading, table building and compilation warm-up are excluded; timing covers text -> scores.

Usage: python -m al.speed luxical --threads 12
       python -m al.speed dict --threads 12
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results" / "speed"
TASK = "fineweb_edu"


def corpus(n=None):
    from al.fineweb_sample import load

    return load(n)


def report(name, texts, sec, extra=None):
    mib = sum(len(t.encode()) for t in texts) / 2**20
    r = {"method": name, "docs": len(texts), "MiB": mib, "sec": sec, "docs_s": len(texts) / sec, "MiB_s": mib / sec,
         "host": os.uname().nodename, "cpu": _cpu(),
         "corpus": "FineWeb sample-10BT, first 100,000 documents" + (f" (first {len(texts):,} used)" if len(texts) < 100_000 else "")} | (extra or {})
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
    sec = []
    for _ in range(3):  # best of 3, batches of 4,096 documents (the API default, as in the paper)
        t0 = time.time()
        model.batch_embed_texts(texts)
        sec.append(time.time() - t0)
    report(f"luxical-two_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 3, "sec_all": sec})


# ---- dict: compiled n-gram dictionary (imodelsx.auglinear.fastdict) --------------------------------------------
def run_dict(a):
    import numba
    from imodelsx.auglinear.fast import count_ngrams
    from imodelsx.auglinear.fastdict import FastDict

    from al.tasks import load_split

    numba.set_num_threads(a.threads)

    grams = count_ngrams(load_split(TASK, "train")[0])[0]  # FineWeb-Edu train n-grams (the dictionary's rows)
    coef = np.random.default_rng(0).standard_normal((len(grams), 1), dtype=np.float32)  # binary task: one score per n-gram
    fd = FastDict(grams, coef)
    texts = corpus(a.n)
    from imodelsx.auglinear.fastdict import to_buffer

    fd.score(texts[:256])  # JIT warm-up
    sec, sec_b = [], []
    b = to_buffer(texts)
    for _ in range(3):  # best of 3 (the whole corpus takes about a second)
        t0 = time.time()
        fd.score(texts)  # raw text (list of str) -> scores, including the UTF-8 conversion
        sec.append(time.time() - t0)
        t0 = time.time()
        fd.score_bytes(*b)  # same documents already UTF-8 encoded (as when read from disk)
        sec_b.append(time.time() - t0)
    mib = len(b[0]) / 2**20
    report(f"auglinear-dict_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "table_rows": len(grams),
           "table_slots": len(fd.tu) + len(fd.tb), "width": 1, "repeats": 3, "sec_all": sec,
           "MiB_s_from_bytes": mib / min(sec_b), "sec_from_bytes_all": sec_b})


# ---- baselines of the Luxical 2.0 paper, timed on the same CPU cores ---------------------------------------------
def _train_xy():
    from al.run_api import targets
    from al.tasks import load_split

    X, y = load_split(TASK, "train")
    return X, targets(TASK, y)[0]


def run_tfidf(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier

    X, y = _train_xy()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, min_df=2, sublinear_tf=True)
    clf = SGDClassifier(loss="log_loss", alpha=2.5e-6, early_stopping=True, random_state=0).fit(vec.fit_transform(X), y.astype(int))
    texts = corpus(a.n)
    sec = []
    for _ in range(2):  # best of 2 (each pass takes tens of seconds)
        t0 = time.time()
        clf.decision_function(vec.transform(texts))
        sec.append(time.time() - t0)
    report(f"sklearn-tfidf_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 2, "sec_all": sec,
           "note": "sklearn's transform and predict run on one thread"})


def run_fasttext(a):
    import os
    import tempfile

    import fasttext

    from al.baselines import _clean

    X, y = _train_xy()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        f = os.path.join(td, "train.txt")
        with open(f, "w") as fh:
            for t, v in zip(X, y):
                fh.write(f"__label__{int(v)} {_clean(t)}\n")
        m = fasttext.train_supervised(f, epoch=1, lr=1.0, wordNgrams=2, bucket=500_000, minCount=5, thread=a.threads, seed=0, verbose=0)
    texts = corpus(a.n)
    sec = []
    for _ in range(2):
        t0 = time.time()
        m.predict([_clean(t) for t in texts], k=-1, threshold=0.0)
        sec.append(time.time() - t0)
    report(f"fasttext_cpu{a.threads}", texts, min(sec), {"threads": a.threads, "repeats": 2, "sec_all": sec,
           "note": "fastText's Python predict runs on one thread"})


def run_qwen(a):
    import torch
    from transformers import AutoModel, AutoTokenizer

    import al.embed_docs as ed

    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")
    enc = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B", torch_dtype=torch.bfloat16).eval()
    texts = corpus(a.n)
    real_cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *x, **k: self  # al.embed_docs.embed on CPU
    _t = torch.tensor
    torch.tensor = lambda *x, device=None, **k: _t(*x, **k)
    _ar = torch.arange
    torch.arange = lambda *x, device=None, **k: _ar(*x, **k)
    try:
        ed.embed(enc, tok, texts[:8], 512, budget=8192)  # warm-up
        t0 = time.time()
        _, ntok = ed.embed(enc, tok, texts, 512, budget=8192)
        sec = time.time() - t0
    finally:
        torch.Tensor.cuda, torch.tensor, torch.arange = real_cuda, _t, _ar
    report(f"qwen3-emb-0.6b_cpu{a.threads}", texts, sec, {"threads": a.threads, "repeats": 1, "tokens": ntok,
           "dtype": "bfloat16", "max_len": 512, "note": "first --n test documents; MLP head not included"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["luxical", "dict", "tfidf", "fasttext", "qwen"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    {"luxical": run_luxical, "dict": run_dict, "tfidf": run_tfidf, "fasttext": run_fasttext, "qwen": run_qwen}[a.mode](a)
