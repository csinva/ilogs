"""Real (not ideal) compression of the gpt2_small.py generations.

1. logpile arithmetic coding with GPT-2 (CPU, lossless): for N samples per variant, bytes(prompt + continuation)
   minus bytes(prompt) = what the continuation costs given the prompt; every full text is round-trip verified.
2. Classical compressors on each variant's continuations concatenated as one file (a "log" of 389 agent outputs).

Usage: python research/congruent_decoding/code_check.py --runs /data20/chandan.singh/runs/gpt2_small --n 10 --procs 32 --out results/x.json
"""
import argparse, bz2, gzip, json, lzma, os
from concurrent.futures import ProcessPoolExecutor

PROMPT_TOKENS = 192
_coder = None


def _init():
    global _coder
    import torch
    torch.set_num_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import logpile
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32).eval()
    _coder = logpile.ArithmeticCoder(lm, tok)


def _code(job):
    prompt, text = job
    full = _coder.compress(prompt + text)
    ok = _coder.decompress(full) == prompt + text
    return len(_coder.compress(prompt)), len(full), ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True); p.add_argument("--n", type=int, default=10)
    p.add_argument("--procs", type=int, default=32); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    import brotli, zstandard
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    prompts = [tok.decode(t[:PROMPT_TOKENS]) for t in (tok(r["problem_statement"])["input_ids"] for r in ds)
               if len(t) >= PROMPT_TOKENS]
    variants = ["base", "poe1", "poe2", "poe4", "argmax", "small"]
    texts = {v: json.load(open(f"{a.runs}/gen_{v}_s{a.seed}.json"))["all_texts"] for v in variants}
    jobs = [(v, i) for v in variants for i in range(a.n)]
    with ProcessPoolExecutor(a.procs, initializer=_init) as ex:
        coded = list(ex.map(_code, [(prompts[i], texts[v][i]) for v, i in jobs]))
    res = {}
    for v in variants:
        rows = [c for (vv, _), c in zip(jobs, coded) if vv == v]
        cont_bytes = [full - pr for pr, full, _ in rows]
        raw = [len(texts[v][i].encode()) for i in range(a.n)]
        blob = "\n".join(texts[v]).encode()
        res[v] = {"lm_gpt2_continuation_bytes_mean": sum(cont_bytes) / a.n,
                  "lm_gpt2_ratio": sum(raw) / max(1, sum(cont_bytes)), "raw_bytes_mean": sum(raw) / a.n,
                  "roundtrip_ok": all(ok for *_, ok in rows),
                  "concat_raw_bytes": len(blob), "gzip9": len(gzip.compress(blob, 9)), "bzip2": len(bz2.compress(blob, 9)),
                  "xz9e": len(lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME)),
                  "zstd19": len(zstandard.ZstdCompressor(level=19).compress(blob)),
                  "brotli11": len(brotli.compress(blob, quality=11))}
        print(v, res[v], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
