"""Which small LMs work with the GPU coder (logpile/vllm_coder.py: vLLM 0.31, VLLM_BATCH_INVARIANT=1, one H100)?

For each model, in a fresh process (one engine per process): start the engine, zip the nine 8 KB inputs of report 01
Table 1 in one batch, unzip them, and record whether every input round-trips, the zipped size and the zip / unzip wall
time (model load excluded, after a warm-up round trip). A model "works" when the engine starts and every input
round-trips; otherwise the error (engine refusal, missing weights, tokenizer that does not round-trip, decode mismatch)
is recorded. Results are merged per model into data/benchmarks/results/vllm_models.json.

Run inside the vLLM 0.31 container (reports/slurm_scripts/lp01_vllm_models.sbatch):
  python data/benchmarks/vllm_models.py Qwen/Qwen3-0.6B HuggingFaceTB/SmolLM2-135M ...
"""
import json, os, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/vllm_models.json"
TIMEOUT = 1200


def one(repo):
    """Run one model; print one JSON line prefixed with RESULT."""
    res = dict(model=repo, slurm_job=os.environ.get("SLURM_JOB_ID"))
    try:
        import torch
        from transformers import AutoConfig
        from vllm_zip import sets
        from logpile.vllm_coder import VllmCoder
        cfg = AutoConfig.from_pretrained(repo)
        ctx = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None) or 8194
        res.update(arch=(cfg.architectures or ["?"])[0], model_type=cfg.model_type)
        segment = min(8192, ctx - 2)
        t = time.time()
        coder = VllmCoder(repo, segment=segment, budget=8192)
        res.update(segment=segment, load_s=time.time() - t, config=coder.config, stage="engine")
        warm = ["", "a", "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n" * 20]
        res["stage"] = "warm-up round trip"
        if coder.decompress_many(coder.compress_many(warm)) != warm:
            raise RuntimeError("warm-up round trip mismatch")
        texts = sets(["8k"], None)["8k"]
        res["stage"] = "tokenize"
        toks = {f: len(coder.encode_text(x)) for f, x in texts.items()}
        res["stage"] = "zip"
        names = list(texts)
        torch.cuda.synchronize(); t = time.time(); blobs = coder.compress_many([texts[f] for f in names]); zs = time.time() - t
        res["stage"] = "unzip"
        t = time.time(); backs = coder.decompress_many(blobs); us = time.time() - t
        files = {f: dict(bytes=len(texts[f].encode()), tokens=toks[f], zipped=len(b), roundtrip=x == texts[f])
                 for f, b, x in zip(names, blobs, backs)}
        ok = all(v["roundtrip"] for v in files.values())
        res.update(stage="done", works=ok, files=files, zipped=sum(map(len, blobs)), bytes=sum(v["bytes"] for v in files.values()),
                   tokens=sum(toks.values()), zip_s=zs, unzip_s=us)
        if not ok:
            res["error"] = "round trip mismatch on " + ", ".join(f for f, v in files.items() if not v["roundtrip"])
    except BaseException as e:  # recorded, not raised: the point is the list of what fails
        res.update(works=False, error=f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300] if str(e).strip() else ''}",
                   trace=traceback.format_exc()[-3000:])
    print("RESULT " + json.dumps(res), flush=True)


def main(repos):
    allres = json.loads(OUT.read_text()) if OUT.exists() else {}
    for repo in repos:
        print(f"== {repo} {time.strftime('%H:%M:%S')}", flush=True)
        try:
            p = subprocess.run([sys.executable, __file__, "--one", repo], capture_output=True, text=True, timeout=TIMEOUT)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line else dict(model=repo, works=False,
                                                            error="process died: " + (p.stderr.strip().splitlines() or ["?"])[-1][:300],
                                                            trace=p.stderr[-3000:])
        except subprocess.TimeoutExpired:
            r = dict(model=repo, works=False, error=f"timeout after {TIMEOUT} s")
        r["slurm_job"] = os.environ.get("SLURM_JOB_ID")
        print({k: v for k, v in r.items() if k not in ("trace", "files", "config")}, flush=True)
        allres[repo] = r
        OUT.write_text(json.dumps(allres, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        one(sys.argv[2])
    else:
        main(sys.argv[1:])
