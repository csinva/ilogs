"""Throughput of Luxical-Two vs Aug-Linear (raw strings -> per-document scores), on FineWeb-Edu test docs.

luxical : Luxical-Two embedding on CPU (native API), threads pinned via RAYON/NUMBA/OMP_NUM_THREADS.
dict    : Aug-Linear n-gram dictionary (imodelsx.auglinear.fastdict: Numba, hashed open-addressing tables, threads): per-document mean
          of the coefficients of the train n-grams found (one per n-gram: binary task).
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["luxical", "dict"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    {"luxical": run_luxical, "dict": run_dict}[a.mode](a)
