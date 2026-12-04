"""Parallel-forward zip on GPU (logpile/vllm_coder.py): size, zip and unzip wall time and round trip with vLLM.

Run inside the vLLM 0.31 container (reports/slurm_scripts/lp01_vllm_zip.sbatch):
  python data/benchmarks/vllm_zip.py --model PATH --name qwen3-0.6b [--segment 8192] [--sets 8k,full]
Sets: 8k = first 8,000 bytes of each sample file, including the four chat sessions (as report 01 Tables 1-2), full = the whole files (Loghub 2k-line logs,
README); extra sets come from --extra DIR (every file in DIR, e.g. the chat-session samples).
For each set: every file alone (zip, then unzip), then all files of the set in one batch. Wall times exclude model load
and include tokenization, the vLLM calls and the arithmetic coding. One repeat (the runs take seconds) after a warm-up.
Writes data/benchmarks/results/vllm_zip/{name}_seg{segment}.json.
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "sample_texts"
FILES = ["Apache_2k.log", "HDFS_2k.log", "Linux_2k.log", "OpenSSH_2k.log", "gptzip_README.md"]  # whole-file set
CHAT8K = sorted(p.name for p in DATA.glob("swe_chat_*.jsonl")) + sorted(p.name for p in DATA.glob("pairlogs_*.jsonl"))


def sets(names, extra):
    out = {}
    for s in names:
        if s == "8k":
            out[s] = {f: (DATA / f).read_bytes()[:8000].decode("utf-8", "ignore") for f in FILES + CHAT8K}  # as timing.py
        elif s == "full":
            out[s] = {f: (DATA / f).read_bytes().decode("utf-8", "ignore") for f in FILES}  # raw bytes (CRLF kept)
    for d in extra or []:
        d = Path(d)
        out[d.parent.name if d.name == "sample" else d.name] = {p.name: p.read_bytes().decode("utf-8", "ignore") for p in sorted(d.iterdir()) if p.is_file() and p.suffix in (".txt", ".jsonl", ".md", ".log")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--segment", type=int, default=8192); ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--sets", default="8k,full"); ap.add_argument("--extra", nargs="*")
    ap.add_argument("--tag", default="", help="suffix for the results file name")
    ap.add_argument("--out", default=str(ROOT / "data/benchmarks/results/vllm_zip"))
    a = ap.parse_args()
    import torch
    from logpile.vllm_coder import VllmCoder
    t = time.time()
    coder = VllmCoder(a.model, segment=a.segment, budget=a.budget)
    load_s = time.time() - t

    # warm-up and a tiny round trip (also covers an empty text and a one-token text)
    warm = ["", "a", "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186\n" * 20]
    assert coder.decompress_many(coder.compress_many(warm)) == warm

    res = dict(model=a.model, name=a.name, config=coder.config, load_s=load_s, slurm_job=os.environ.get("SLURM_JOB_ID"), sets={})
    for sname, texts in sets(a.sets.split(","), a.extra).items():
        rows = []
        for f, text in texts.items():
            try:
                ntok = len(coder.encode_text(text))
            except ValueError as e:  # text that does not survive tokenization: recorded, not coded
                rows.append(dict(file=f, bytes=len(text.encode()), error=str(e), roundtrip=False)); print(sname, rows[-1], flush=True)
                continue
            torch.cuda.synchronize(); t = time.time(); blob = coder.compress_many([text])[0]; zs = time.time() - t
            t = time.time(); back = coder.decompress_many([blob])[0]; us = time.time() - t
            rows.append(dict(file=f, bytes=len(text.encode()), tokens=ntok, zipped=len(blob), zip_s=zs, unzip_s=us,
                             roundtrip=back == text, bits_per_byte=8 * len(blob) / max(1, len(text.encode()))))
            print(sname, rows[-1], flush=True)
        names = [r["file"] for r in rows if "error" not in r]
        t = time.time(); blobs = coder.compress_many([texts[f] for f in names]); zs = time.time() - t
        t = time.time(); backs = coder.decompress_many(blobs); us = time.time() - t
        ok = [r for r in rows if "error" not in r]
        batch = dict(files=len(names), bytes=sum(r["bytes"] for r in ok), tokens=sum(r["tokens"] for r in ok),
                     zipped=sum(map(len, blobs)), zip_s=zs, unzip_s=us,
                     roundtrip=all(b == texts[f] for b, f in zip(backs, names)))
        batch.update(zip_tok_per_s=batch["tokens"] / zs, unzip_tok_per_s=batch["tokens"] / us)
        print(sname, "batch", batch, flush=True)
        res["sets"][sname] = dict(files=rows, batch=batch)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f"{a.name}_seg{a.segment}{'_' + a.tag if a.tag else ''}.json"
    fn.write_text(json.dumps(res, indent=1))
    print("wrote", fn)


if __name__ == "__main__":
    main()
