"""A short video for social posts (2026-12-14): "How short can Alice in Wonderland be?"

Scenes: the title; the model reading Alice's opening token by token (its five top guesses with their probabilities, the
token colored by the bits the coder spends, a running count of bits against the raw text's 8 bits per character); the
whole book's size under gzip, paq8px and ilogs (data/benchmarks/results/demos/demos.json, ilogs_research.demos); an end
card. Every number is measured: the guesses and bits come from the released model in its exact integer form
(ilogs/engine/intv3_ref.IntV3), the sizes from the demo job.

    python -m ilogs_research.demo_video data     # one GPU (slurm_scripts/il00_demo_video.sh): writes DATA
    python -m ilogs_research.demo_video render   # Playwright frames + ffmpeg: writes OUT (1080p H.264, about 27 s)
Run from research/compress_v1.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from ilogs_research.demos import GUT, MODEL, RES

DATA = Path("data/benchmarks/results/demos/alice_video.json")
OUTDIR = Path("/data20/chandan.singh/demos")  # videos are large: kept on /data20
OUT = OUTDIR / "alice_ilogs.mp4"
N_TOK = 72  # tokens of the opening shown in the reading scene
TOPK = 5


def data():
    import torch
    from tokenizers import Tokenizer
    from ilogs.engine.intv3_ref import IntV3
    text = (GUT / "alice.txt").read_bytes().decode("utf-8")
    i = text.index("Alice was beginning to get very tired")
    passage = text[i:i + 2000].replace("\r\n", "\n")
    tok = Tokenizer.from_file(str(next(Path(os.path.expanduser("~/.cache/ilogs/tok")).glob("*.json"))))
    enc = tok.encode(passage, add_special_tokens=False)
    ids = torch.tensor([enc.ids], dtype=torch.int64)
    m = IntV3(str(MODEL), device="cuda")
    lg = m.logits(m.forward(ids)[0])[:, :m.V]  # Q.10 nats, plain tokens
    lo, hi = m.bounds(lg[:-1], ids[0, 1:].to(lg.device))
    bits = [None] + [math.log2((1 << 30) / int(h - l)) for l, h in zip(lo.tolist(), hi.tolist())]
    pieces = [passage[s:e] for s, e in enc.offsets]
    rows = []
    for j in range(min(N_TOK, len(pieces))):
        guess = []
        if j > 0:  # the model's top guesses for position j, from position j - 1 (probabilities of the coded distribution)
            p = torch.softmax(lg[j - 1].double() / 1024, 0)
            pv, pi = p.topk(TOPK)
            guess = [(tok.decode([int(t)]), float(q)) for t, q in zip(pi.tolist(), pv.tolist())]
        rows.append(dict(t=pieces[j], bits=bits[j], p=None if bits[j] is None else 2 ** -bits[j], guess=guess))
    allb = [b for b in bits if b is not None]
    d = dict(tokens=rows, chars=len("".join(r["t"] for r in rows)), passage_bits_per_char=sum(allb) / len(passage),
             passage_chars=len(passage), passage_tokens=len(pieces))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(d, indent=1))
    print("wrote", DATA, len(rows), "tokens;", f"{d['passage_bits_per_char']:.2f} bits per char over {len(passage)} chars")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "render"
    if cmd == "data":
        data()
    else:
        from ilogs_research.demo_video_render import render
        render()
