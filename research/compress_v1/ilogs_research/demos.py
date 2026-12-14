"""Two demos of ilogs (2026-12-14), one page: research/compress_v1/demos.html.

(1) Books & other texts: four short Project Gutenberg books, the text of our blog post (written after the model was
    trained, so it cannot be memorized) and one coding-agent session from the PairLogs benchmark sample, each compressed
    with gzip -9, xz -9e, zstd -19, paq8px -8 and both ilogs models (the API, ilogs.compress / ilogs.decompress), with zip
    and unzip wall time measured separately (ilogs: model loaded beforehand by a warm-up call) and every round trip checked.
(2) Bits per token: three passages (the opening of Alice in Wonderland, a paragraph of the blog post, part of the agent
    session) scored by the released model in its exact integer form (ilogs/engine/intv3_ref.IntV3 on the GPU): the bits
    the arithmetic coder spends on each token given the tokens before it, -log2 of the token's share of the 2^30 interval,
    over the plain-token distribution (no token pairs, copies or side streams, which the archive adds on top).

    python -m ilogs_research.demos run      # on one GPU (slurm_scripts/il00_demos.sh): writes RES
    python -m ilogs_research.demos page     # writes demos.html from RES
Run from research/compress_v1.
"""
import html
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GUT = Path("/data20/chandan.singh/data/gutenberg")  # pg<n>.txt downloads from gutenberg.org/cache/epub/<n>/ (2026-12-14)
BOOKS = (("alice", "Alice's Adventures in Wonderland", "Lewis Carroll, 1865", 11),
         ("metamorphosis", "Metamorphosis", "Franz Kafka, 1915 (English, 2002)", 5200),
         ("pride_and_prejudice", "Pride and Prejudice", "Jane Austen, 1813", 1342),
         ("moby_dick", "Moby-Dick", "Herman Melville, 1851", 2701))
AGENT = Path("data/pairlogs/sample/entire-16081664a17650a2.jsonl")  # a PairLogs session (benchmark sample, never trained on)
POST = Path("index.html")  # the blog post; its text, written in December 2026, is newer than the model's training data
RES = Path("data/benchmarks/results/demos/demos.json")
OUT = Path("demos.html")
PAQ = os.environ.get("PAQ8PX", "/data20/chandan.singh/tools/paq8px/build/paq8px")
MODEL = Path("/data20/chandan.singh/models/ilogs-lm/model.safetensors")  # the released default model (imodels/ilogs-lm, int format)
BLOG_URL = "https://voyage-ai.github.io/ilogs/research/compress_v1/"


def post_text():
    """The blog post's reader-visible prose (figures, tables, scripts and styles removed), as plain text."""
    s = POST.read_text()
    s = re.sub(r"<(script|style|svg|figure|table|nav)\b[\s\S]*?</\1>", " ", s)
    s = re.sub(r"<(p|li|h[1-6]|div|br)\b[^>]*>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    lines = [re.sub(r"[ \t]+", " ", x).strip() for x in s.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def texts():
    """[(key, title, note, bytes)]: the books as downloaded (Gutenberg header and licence included), the post, the session."""
    out = [(k, t, n, (GUT / f"{k}.txt").read_bytes()) for k, t, n, _ in BOOKS]
    out.append(("post", "Our blog post", "December 2026, after the model was trained", post_text().encode()))
    out.append(("agent", "A coding-agent session", "PairLogs benchmark sample (JSONL)", AGENT.read_bytes()))
    return out


CLASSICAL = (("gzip -9", ["gzip", "-9", "-c"], ["gzip", "-d", "-c"]),
             ("xz -9e", ["xz", "-9e", "-c", "-T1"], ["xz", "-d", "-c"]),
             ("zstd -19", ["zstd", "-19", "-c", "-q"], ["zstd", "-d", "-c", "-q"]))


def run_classical(data, tmp):
    out = {}
    for name, z, u in CLASSICAL:
        t0 = time.perf_counter(); c = subprocess.run(z, input=data, capture_output=True, check=True).stdout; tz = time.perf_counter() - t0
        t0 = time.perf_counter(); d = subprocess.run(u, input=c, capture_output=True, check=True).stdout; tu = time.perf_counter() - t0
        out[name] = dict(bytes=len(c), zip_s=tz, unzip_s=tu, exact=d == data)
    src = Path(tmp) / "in.txt"; src.write_bytes(data)  # paq8px works on files: in.txt -> in.txt.paq8px -> in.txt.out
    arc, back = Path(tmp) / "in.txt.paq8px", Path(tmp) / "back.txt"
    for f in (arc, back):
        f.unlink(missing_ok=True)
    t0 = time.perf_counter(); subprocess.run([PAQ, "-8", str(src), str(arc)], capture_output=True, check=True); tz = time.perf_counter() - t0
    t0 = time.perf_counter(); subprocess.run([PAQ, "-d", str(arc), str(back)], capture_output=True, check=True); tu = time.perf_counter() - t0
    out["paq8px -8"] = dict(bytes=arc.stat().st_size, zip_s=tz, unzip_s=tu, exact=back.read_bytes() == data)
    return out


def run_ilogs(items):
    import ilogs
    out = {}
    for coder, name in ((ilogs.api.DEFAULT_CODER, "ilogs"), (ilogs.api.LONG_CODER, "ilogs --long")):
        ilogs.decompress(ilogs.compress(items[0][3][:20000], coder=coder))  # warm-up: model load and kernel compilation
        for key, _, _, data in items:
            t0 = time.perf_counter(); blob = ilogs.compress(data, coder=coder); tz = time.perf_counter() - t0
            t0 = time.perf_counter(); back = ilogs.decompress(blob); tu = time.perf_counter() - t0
            out.setdefault(key, {})[name] = dict(bytes=len(blob), zip_s=tz, unzip_s=tu, exact=back == data)
            print(name, key, f"{len(data) / len(blob):.2f}x", f"zip {tz:.1f}s unzip {tu:.1f}s", back == data, flush=True)
    return out


def passages(items):
    """The three heatmap passages: Alice's first paragraphs, one paragraph of the post, a slice of the agent session."""
    by = {k: d.decode("utf-8", "replace") for k, _, _, d in items}
    a = by["alice"]
    i = a.index("Alice was beginning to get very tired")
    p = by["post"]
    j = p.index("LM inference takes almost all")
    s = by["agent"]
    k = s.index("\n", len(s) // 3) + 1  # a whole JSONL line from a third of the way in
    return [("alice", "Alice's Adventures in Wonderland (1865)", a[i:i + 1400]),
            ("post", "Our blog post (December 2026)", p[j:j + 1400]),
            ("agent", "A coding-agent session (PairLogs)", s[k:k + 1400])]


def bits_per_token(ps):
    """[(key, title, [(token text, bits or None)])]: each passage coded from position 0 by the integer reference model."""
    import torch
    from tokenizers import Tokenizer
    from ilogs.engine.intv3_ref import IntV3
    tok = Tokenizer.from_file(str(next(Path(os.path.expanduser("~/.cache/ilogs/tok")).glob("*.json"))))
    m = IntV3(str(MODEL), device="cuda")
    out = []
    for key, title, text in ps:
        enc = tok.encode(text, add_special_tokens=False)
        ids = torch.tensor([enc.ids], dtype=torch.int64)
        x = m.forward(ids)[0]
        lg = m.logits(x)[:, :m.V]  # plain tokens: the V token columns (no pair columns)
        lo, hi = m.bounds(lg[:-1], ids[0, 1:].to(lg.device))
        b = [None] + [math.log2((1 << 30) / int(h - l)) for l, h in zip(lo.tolist(), hi.tolist())]
        pieces = [text[s:e] for s, e in enc.offsets]
        out.append((key, title, list(zip(pieces, b))))
        print(key, len(enc.ids), "tokens", f"{sum(v for v in b if v) / (len(b) - 1):.2f} bits/token", flush=True)
    return out


def run():
    items = texts()
    res = dict(texts=[dict(key=k, title=t, note=n, bytes=len(d)) for k, t, n, d in items], results={},
               host=os.uname().nodename, cpu=subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | cut -d: -f2"], capture_output=True, text=True).stdout.strip(),
               job=os.environ.get("SLURM_JOB_ID"), date=time.strftime("%Y-%m-%d"))
    try:
        import torch
        res["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        res["gpu"] = None
    with tempfile.TemporaryDirectory() as tmp:
        for k, _, _, d in items:
            res["results"][k] = run_classical(d, tmp)
            print("classical", k, {n: round(len(d) / v["bytes"], 2) for n, v in res["results"][k].items()}, flush=True)
    for k, v in run_ilogs(items).items():
        res["results"][k].update(v)
    res["heatmap"] = bits_per_token(passages(items))
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=1))
    print("wrote", RES)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "page"
    if cmd == "run":
        run()
    else:
        from ilogs_research.demos_page import page
        page()
