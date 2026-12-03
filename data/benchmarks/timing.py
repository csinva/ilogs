"""Compression (zip) and decompression (unzip) wall time for every Table 3 method of report 01, on the same inputs.

For each file (first 8,000 bytes of each Loghub sample, the README) and method: compressed size, zip seconds, unzip seconds and a
round-trip check. In-process compressors (gzip, xz, brotli, PPMd) report the median of 5 runs; command-line ones (zstd, paq8px)
and the llm-zip coders one run, process start included for the CLIs. llm-zip times exclude model loading (recorded separately)
and follow one warm-up compress; they are sequential, one stream, CPU (the codec is CPU-only), torch threads = --threads.
Usage: .venv/bin/python data/benchmarks/timing.py [--only classical|llm] [--threads 4] [--out data/benchmarks/results/timing.json]
"""
import argparse, gzip, json, lzma, os, platform, statistics, subprocess, tempfile, time
from pathlib import Path

N = 8000
PAQ = os.environ.get("PAQ8PX", "/data20/chandan.singh/tools/paq8px/build/paq8px")  # v217, built from hxim/paq8px
LLM = [("GPT-2", "openai-community/gpt2", False), ("GPT-2 + match", "openai-community/gpt2", True),
       ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M", False), ("SmolLM2-135M + match", "HuggingFaceTB/SmolLM2-135M", True)]


def files():
    fs = sorted(Path("data/sample_texts").glob("*.log")) + [Path("data/sample_texts/gptzip_README.md")]
    return [(f, f.read_bytes()[:N].decode("utf-8", "ignore").encode()) for f in fs]


def timed(fn, reps):
    ts, out = [], None
    for _ in range(reps):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return out, statistics.median(ts)


def inproc(comp, decomp, raw, reps=5):
    data, tz = timed(lambda: comp(raw), reps)
    back, tu = timed(lambda: decomp(data), reps)
    return {"bytes": len(data), "zip_s": tz, "unzip_s": tu, "roundtrip": back == raw}


def cli(comp, decomp, raw, suffix, d):
    """comp(src, out) / decomp(out, dst) return argv; times include process start."""
    src, out, dst = Path(d, "in.txt"), Path(d, "out" + suffix), Path(d, "back.txt")
    for p in (out, dst):
        p.unlink(missing_ok=True)
    src.write_bytes(raw)
    t = time.perf_counter(); subprocess.run(comp(src, out), cwd=d, check=True, capture_output=True); tz = time.perf_counter() - t
    t = time.perf_counter(); subprocess.run(decomp(out, dst), cwd=d, check=True, capture_output=True); tu = time.perf_counter() - t
    return {"bytes": out.stat().st_size, "zip_s": tz, "unzip_s": tu, "roundtrip": dst.read_bytes() == raw}


def zstd_dict(f, d):
    """16 KB dictionary trained on the same log after the benchmarked prefix (as data/benchmarks/classical.py); not timed."""
    held = f.read_bytes()[N:]
    if f.suffix != ".log" or len(held) <= 20000:
        return None
    lines = held.splitlines(keepends=True)
    paths = []
    for i in range(0, len(lines), 20):
        p = Path(d, f"s{i}"); p.write_bytes(b"".join(lines[i:i + 20])); paths.append(str(p))
    dic = Path(d, "dict")
    subprocess.run(["zstd", "-q", "--train", *paths, "-o", str(dic), "--maxdict=16384"], check=True, capture_output=True)
    return dic


def classical(f, raw):
    import brotli, pyppmd
    r = {"gzip -9": inproc(lambda x: gzip.compress(x, 9, mtime=0), gzip.decompress, raw),
         "xz -9e": inproc(lambda x: lzma.compress(x, preset=9 | lzma.PRESET_EXTREME), lzma.decompress, raw),
         "brotli -q11": inproc(lambda x: brotli.compress(x, quality=11, lgwin=24), brotli.decompress, raw),
         "PPMd o32": inproc(lambda x: pyppmd.compress(x, max_order=32, mem_size=192 << 20),
                            lambda x: pyppmd.decompress(x, max_order=32, mem_size=192 << 20), raw)}
    with tempfile.TemporaryDirectory() as d:
        dic = zstd_dict(f, d)
        r["zstd -19 + dict"] = None if dic is None else cli(
            lambda i, o: ["zstd", "-q", "-19", "--no-check", "-D", str(dic), str(i), "-o", str(o)],
            lambda o, b: ["zstd", "-q", "-d", "-D", str(dic), str(o), "-o", str(b)], raw, ".zst", d)
        for flags in ("-8L", "-8LT"):
            r[f"paq8px {flags}"] = cli(lambda i, o: [PAQ, flags, str(i), str(o)],
                                       lambda o, b: [PAQ, "-d", str(o), str(b)], raw, ".paq8px217", d)
    return r


def llm(rows, threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from logpile import ArithmeticCoder
    torch.set_num_threads(threads)
    load = {}
    for name, repo, match in LLM:
        t = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        coder = ArithmeticCoder(model, AutoTokenizer.from_pretrained(repo), match=match)
        coder.compress("warm-up line 1\nwarm-up line 2\n")
        load[name] = time.perf_counter() - t
        for f, raw, row in rows:
            text = raw.decode()
            t = time.perf_counter(); data = coder.compress(text); tz = time.perf_counter() - t
            t = time.perf_counter(); ok = coder.decompress(data) == text; tu = time.perf_counter() - t
            row[name] = {"bytes": len(data), "zip_s": tz, "unzip_s": tu, "roundtrip": ok}
            print(name, f.name, row[name], flush=True)
    return load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["classical", "llm"]); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="data/benchmarks/results/timing.json")
    a = ap.parse_args()
    rows = [(f, raw, {}) for f, raw in files()]
    if a.only != "llm":
        for f, raw, row in rows:
            row.update(classical(f, raw)); print(f.name, json.dumps(row), flush=True)
    load = llm(rows, a.threads) if a.only != "classical" else {}
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    out = {"env": {"host": platform.node(), "cpu": cpu, "cores_allowed": len(os.sched_getaffinity(0)), "torch_threads": a.threads,
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "llm_load_s": load, "rows": [{"file": f.name, "bytes": len(raw), **row} for f, raw, row in rows]}
    Path(a.out).write_text(json.dumps(out, indent=1))
    bad = [(r["file"], k) for r in out["rows"] for k, v in r.items() if isinstance(v, dict) and not v["roundtrip"]]
    print("wrote", a.out, "round-trip failures:", bad)


if __name__ == "__main__":
    main()
