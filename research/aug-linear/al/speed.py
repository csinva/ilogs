"""Throughput of Luxical-Two vs Aug-Linear (raw strings -> per-document scores), on FineWeb-Edu test docs.

luxical : Luxical-Two embedding on CPU (native API), threads pinned via RAYON/NUMBA/OMP_NUM_THREADS.
dict_py : Aug-Linear n-gram dictionary in plain Python: regex word tokenization, 1-2-grams, dict lookup into
          the table of train n-grams, per-document mean of the looked-up coefficients (one per n-gram: binary
          task). Workers = forked processes sharing the table.
dict    : the same dictionary compiled (al.fastdict: Numba, hashed open-addressing table, threads).
Model loading, table building and compilation warm-up are excluded; timing covers text -> scores.

Usage: python -m al.speed luxical --threads 12
       python -m al.speed dict_py --threads 12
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


# ---- dict_py: n-gram dictionary in Python ------------------------------------------------------------
_V = None
_T = None


def _dict_py_work(texts):
    from al.ngrams import doc_ngrams

    out = np.zeros((len(texts), _T.shape[1]), np.float32)
    get = _V.get
    for i, t in enumerate(texts):
        rows = [j for j in map(get, doc_ngrams(t, 2)) if j is not None]
        if rows:
            out[i] = _T[rows].sum(0) / len(rows)
    return out


def run_dict_py(a):
    global _V, _T
    import pyarrow.parquet as pq
    from multiprocessing import get_context

    from al.tasks import WORK

    tab = pq.read_table(WORK / "ngrams" / f"{TASK}_n2" / "ngrams.parquet")
    seen = tab["train_df"].to_numpy() > 0
    grams = tab["ngram"].filter(seen).to_pylist()
    _V = {g: i for i, g in enumerate(grams)}
    _T = np.random.default_rng(0).standard_normal((len(grams), 1), dtype=np.float32)
    texts = corpus(a.n)
    chunks = [texts[i : i + 256] for i in range(0, len(texts), 256)]
    with get_context("fork").Pool(a.threads) as p:
        p.map(_dict_py_work, chunks[: a.threads])  # warm-up
        t0 = time.time()
        p.map(_dict_py_work, chunks, chunksize=1)
        sec = time.time() - t0
    report(f"auglinear-dict-py_cpu{a.threads}", texts, sec, {"threads": a.threads, "table_rows": len(grams), "width": 1})


# ---- dict: compiled n-gram dictionary (al.fastdict) --------------------------------------------
def run_dict(a):
    import numba
    import pyarrow.parquet as pq

    from al.fastdict import FastDict
    from al.tasks import WORK

    numba.set_num_threads(a.threads)
    tab = pq.read_table(WORK / "ngrams" / f"{TASK}_n2" / "ngrams.parquet")
    grams = tab["ngram"].filter(tab["train_df"].to_numpy() > 0).to_pylist()
    coef = np.random.default_rng(0).standard_normal((len(grams), 1), dtype=np.float32)  # binary task: one score per n-gram
    fd = FastDict(grams, coef)
    texts = corpus(a.n)
    from al.fastdict import to_buffer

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["luxical", "dict_py", "dict"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    {"luxical": run_luxical, "dict_py": run_dict_py, "dict": run_dict}[a.mode](a)
