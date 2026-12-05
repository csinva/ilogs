"""Tokenize the agent-log corpus (report 03) for fine-tuning: /data20/chandan.singh/data/agent_logs/sessions/<source>/part-*.parquet
-> /data20/chandan.singh/data/agent_logs/tokens/<tokenizer>/<source>/part-NNNNN.{bin,docs.npy}
  .bin       uint32 token ids of every document of the shard, concatenated (tokenizer.encode(text, add_special_tokens=False),
             exactly as logpile/vllm_coder.py encodes a text; documents over 4 MB are encoded in newline-aligned pieces)
  .docs.npy  one record per document: offset, ntok, nbytes, sha1 (first 8 bytes, int64), secret (bool), split (0 train, 1 val:
             sha1 of the text mod 1000 < 5, i.e. 0.5%), row (row in the parquet shard)
Duplicates (same sha1 across all sources) and secret-flagged documents are dropped at train time (logpile/finetune/data.py).
Run: .venv/bin/python -m logpile.finetune.prepare [--sources a b] [--procs 64] [--model DIR]
"""
import argparse, glob, hashlib, os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/data20/chandan.singh/data/agent_logs")
MODEL = "/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots"
DOC = np.dtype([("offset", "i8"), ("ntok", "i8"), ("nbytes", "i8"), ("sha1", "i8"), ("secret", "?"), ("split", "i1"), ("row", "i4")])
PIECE = 4 << 20
_tok = None


def tokenizer(model):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(model)
    return _tok


def pieces(text):
    """Newline-aligned pieces of at most ~PIECE chars (tokenization of a huge single string is slow and memory hungry)."""
    if len(text) <= PIECE:
        return [text]
    out, s = [], 0
    while s < len(text):
        e = min(len(text), s + PIECE)
        if e < len(text):
            nl = text.rfind("\n", s + PIECE // 2, e)
            e = nl + 1 if nl > 0 else e
        out.append(text[s:e]); s = e
    return out


def work(args):
    src_file, out_base, model = args
    if os.path.exists(out_base + ".docs.npy") and os.path.getmtime(out_base + ".docs.npy") > os.path.getmtime(src_file):
        return out_base, 0  # up to date (a rebuilt session shard is newer and gets re-tokenized)
    tok = tokenizer(model)
    t = pq.read_table(src_file, columns=["text", "secrets", "n_bytes"])
    texts, secrets, nbytes = t.column("text").to_pylist(), t.column("secrets").to_pylist(), t.column("n_bytes").to_pylist()
    docs = np.zeros(len(texts), DOC)
    chunks, off = [], 0
    for i, text in enumerate(texts):
        ps = pieces(text)
        ids = [x for p in tok(ps, add_special_tokens=False)["input_ids"] for x in p] if len(ps) > 1 else \
            tok(text, add_special_tokens=False)["input_ids"]
        a = np.asarray(ids, dtype=np.uint32)
        h = hashlib.sha1(text.encode("utf-8", "replace")).digest()
        docs[i] = (off, len(a), nbytes[i], int.from_bytes(h[:8], "little", signed=True), bool(secrets[i]),
                   1 if int.from_bytes(h[8:12], "little") % 1000 < 5 else 0, i)
        chunks.append(a); off += len(a)
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    (np.concatenate(chunks) if chunks else np.zeros(0, np.uint32)).tofile(out_base + ".bin.part")
    os.replace(out_base + ".bin.part", out_base + ".bin")
    np.save(out_base + ".docs.tmp.npy", docs)
    os.replace(out_base + ".docs.tmp.npy", out_base + ".docs.npy")
    return out_base, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    model = a.model or sorted(glob.glob(MODEL + "/*/"))[0]
    name = "qwen3"  # Qwen3 family shares one tokenizer
    sources = a.sources or sorted(p.name for p in (ROOT / "sessions").iterdir() if p.is_dir())
    jobs = []
    for s in sources:
        for f in sorted((ROOT / "sessions" / s).glob("part-*.parquet")):
            jobs.append((str(f), str(ROOT / "tokens" / name / s / f.stem), model))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    with Pool(min(a.procs, len(jobs))) as p:
        for base, n in p.imap_unordered(work, jobs):
            if n:
                print(f"{base}: {n:,} tokens", flush=True)


if __name__ == "__main__":
    main()
