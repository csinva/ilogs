"""Make ilogs-gpu-v12 containers on the H100 for the Mac decoder (xplat/iv2_unzip.py): EngineCoder from ilogs/versions.py
(main checkout, used read-only), compress_many on the test inputs, the round trip on the GPU, and the blobs + original sha256
written to --out. Inputs: data/sample_texts files cut to --kb KB (minify_exact applied first, as the v12 bench does).
Other versions (e.g. the v14 probe: v13's coder with an int-v3 model): --base ilogs-gpu-v13 --model-dir <dir> --int-model <file>
--segment S --label v14-probe.

    PYTHONPATH=<main> <main>/.venv/bin/python xplat/iv2_make_v12.py --out xplat/results/iv2/v12_blobs --kb 10 100
"""
import argparse, hashlib, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--kb", type=int, nargs="+", default=[10])
ap.add_argument("--files", nargs="+", default=["HDFS_2k.log", "Apache_2k.log", "pairlogs_cursor.jsonl", "swe_chat_codex.jsonl", "enwik8_0.xml"])
ap.add_argument("--base", default="ilogs-gpu-v12", help="version in ilogs/versions.py whose coder settings are used")
ap.add_argument("--model-dir", default=None, help="model directory (default: the version's)")
ap.add_argument("--int-model", default=None)
ap.add_argument("--segment", type=int, default=None)
ap.add_argument("--label", default=None, help="version label written to index.json (default: --base)")
a = ap.parse_args()
from ilogs import versions as VS
from ilogs.minify import minify_exact
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(VS.__file__)))
v = VS.VERSIONS[a.base]
t0 = time.time()
if a.model_dir or a.int_model or a.segment:
    from ilogs.engine_coder import EngineCoder
    kw = dict(v["coder"])
    kw.update({k: x for k, x in (("int_model", a.int_model), ("segment", a.segment)) if x})
    coder = EngineCoder(a.model_dir or v["model"], **kw)
else:
    coder = VS.build(a.base)
print("build", round(time.time() - t0, 1), "s; config", coder.config, flush=True)
os.makedirs(a.out, exist_ok=True)
names, texts, meta = [], [], []
for kb in a.kb:
    for f in a.files:
        raw = open(os.path.join(ROOT, "data", "sample_texts", f), "rb").read()[:kb * 1000]
        raw = raw[:len(raw.decode("utf-8", "ignore").encode())]          # whole UTF-8 characters
        coded, mini = minify_exact(raw) if v.get("minify") else (raw, False)
        names.append(f"{f}.{kb}k"); texts.append(coded.decode("utf-8"))
        meta.append(dict(name=names[-1], raw_bytes=len(raw), coded_bytes=len(coded), minified=mini,
                         coded_sha256=hashlib.sha256(coded).hexdigest()))
t0 = time.time(); blobs = coder.compress_many(texts); tz = time.time() - t0
t0 = time.time(); back = coder.decompress_many(blobs); tu = time.time() - t0
for m, b, t, bk, n in zip(meta, blobs, texts, back, names):
    m.update(blob_bytes=len(b), ratio=round(m["coded_bytes"] / len(b), 4), gpu_roundtrip=bk == t)
    open(os.path.join(a.out, n + ".lpv1"), "wb").write(b)
import torch
json.dump(dict(version=a.label or a.base, base=a.base, model_dir=a.model_dir, int_model=a.int_model, config={k: str(x) for k, x in coder.config.items()}, fp=coder.fp.hex(),
               segment=coder.segment, start=coder.start, zip_s=round(tz, 2), unzip_s=round(tu, 2),
               gpu=torch.cuda.get_device_name(0), files=meta), open(os.path.join(a.out, "index.json"), "w"), indent=1)
print(json.dumps(meta, indent=0), "zip", round(tz, 1), "s unzip", round(tu, 1), "s", flush=True)
