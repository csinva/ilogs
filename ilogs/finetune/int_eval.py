"""E2 of the v11 plan: the integer model built by xplat/build_int_model.py --src (format ilogs-int-v1w) against its float
checkpoint, on a subset of the frozen held-out sets, plus a hash test vector for other implementations of the integer
program (ilogs-main's CUDA kernels, the Mac kernels).

    python -m ilogs.finetune.int_eval --xplat <export of branch xplat with data/agent_logs/results/v11/xplat_builder_v2.patch applied>
        --int-model <dir>/model.safetensors --float-model <merged dir> [--docs 3 --segs 2] --out <json> --vector <json>

Subset: per held-out set, the first --docs documents (frozen order), the first --segs coder segments (S 8,192) of each.
Integer bits are the coded ones: -log2((hi - lo) / 2^30) from intcdf.bounds_rows; float bits are the fp32 log-softmax of
the bf16 model (as heldout_eval). Test vector: 3 rows x 96 tokens of a public sample text; sha256 of the int64 output of
forward() after the first n layers (n = 1..L), of the int32 logits and of the coder bounds, on cuda and on the CPU path.
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

from ilogs.finetune import qwen3 as Q
from ilogs.finetune import heldout_eval as H
from ilogs.finetune import prepare as P


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def vector(IM, IC, path, dev, ids, per_layer=True):
    m = IM.IntModel(dev, path)
    tok = torch.tensor(ids, device=m.dev)
    full, per = m.layers, []
    for n in range(1, len(full) + 1 if per_layer else 1):
        m.layers = full[:n]
        per.append(sha(m._forward(tok, m.new_cache(tok.shape[0], tok.shape[1])).to(torch.int64)))
    m.layers = full
    hid = m.forward(tok, m.new_cache(tok.shape[0], tok.shape[1]))
    lg = m.logits(hid.reshape(-1, hid.shape[-1])).to(torch.int32)
    nxt = torch.roll(tok, -1, 1).reshape(-1)
    lo, hi = IC.bounds_rows(lg, nxt, m.exp_cdf, m.generic)
    return dict(device=str(m.dev), attn=m.attn, hidden_after_layers=per, hidden=sha(hid.to(torch.int64)), logits=sha(lg),
                bounds=sha(torch.stack([lo, hi]).to(torch.int64)), logits_row0_first8=lg[0, :8].tolist(),
                bounds_row0=[int(lo[0]), int(hi[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xplat", required=True)
    ap.add_argument("--int-model", required=True)
    ap.add_argument("--float-model", required=True)
    ap.add_argument("--docs", type=int, default=3)
    ap.add_argument("--segs", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vector", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.xplat) / "xplat"))
    import intmodel as IM, intcdf as IC  # noqa: E401
    dev = torch.device("cuda")
    tok = P.tokenizer(a.float_model)
    eos = tok.eos_token_id
    # ---- test vector (public text: data/sample_texts/HDFS_2k.log)
    text = open(H.REPO / "data" / "sample_texts" / "HDFS_2k.log", encoding="utf-8", errors="replace").read()[:60000]
    t = tok(text, add_special_tokens=False)["input_ids"]
    ids = [[eos] + t[i * 95:(i + 1) * 95] for i in range(3)]
    meta = json.loads(__import__("safetensors").safe_open(a.int_model, "pt").metadata()["ilogs"])
    vec = dict(model=a.int_model, model_sha256=IM.file_sha256(a.int_model), format=meta["format"], layers=meta.get("layers"),
               kept_layers=meta.get("kept_layers"), window=meta.get("window"), tokens=ids, positions="0..95 per row (row = one segment, [EOS] first)",
               note="hidden_after_layers[n-1] = sha256 of forward()'s int64 output [3, 96, 1024] with only the first n layers; logits int32 "
                    "[288, 151936] (Q.10); bounds = int64 [2, 288] (lo, hi) of the next token of the row (the last position wraps to the row's first token)",
               cuda=vector(IM, IC, a.int_model, "cuda", ids), cpu=vector(IM, IC, a.int_model, "cpu", ids))
    keys = ("hidden_after_layers", "hidden", "logits", "bounds")
    if meta.get("window"):  # one row longer than the window, so the window rule and the sinks decide what a query sees
        n = meta["window"]["window"] + 512
        long = [[eos] + t[:n - 1]]
        vec["long"] = dict(tokens=long, note=f"1 row of {n} tokens (window {meta['window']['window']} + 512); no per-layer hashes",
                           cuda=vector(IM, IC, a.int_model, "cuda", long, False), cpu=vector(IM, IC, a.int_model, "cpu", long, False))
        vec["long"]["cuda_equals_cpu"] = all(vec["long"]["cuda"][k] == vec["long"]["cpu"][k] for k in keys)
        print("long test vector: cuda == cpu:", vec["long"]["cuda_equals_cpu"], "logits", vec["long"]["cuda"]["logits"][:16], flush=True)
    vec["cuda_equals_cpu"] = all(vec["cuda"][k] == vec["cpu"][k] for k in keys)
    json.dump(vec, open(a.vector, "w"), indent=1)
    print("test vector: cuda == cpu:", vec["cuda_equals_cpu"], "logits", vec["cuda"]["logits"][:16], flush=True)
    # ---- held-out subset
    sets = json.loads(H.SETS.read_text())["sets"]
    segs = {}
    for name, v in sets.items():
        segs[name] = []
        for _, tx in H.read_docs(v["docs"][:a.docs]):
            segs[name] += H.units_of(tok, [tx])[0][:a.segs]
    m = IM.IntModel("cuda", a.int_model)
    fm = Q.load(a.float_model, 0, 0, dev, attn="fa4")
    res = dict(int_model=a.int_model, int_sha256=vec["model_sha256"], float_model=a.float_model, docs_per_set=a.docs, segs_per_doc=a.segs, sets={})
    with torch.no_grad():
        for name, ss in segs.items():
            bi = bf = n = 0.0
            t0 = time.time()
            for s in ss:
                s = np.asarray(s, np.int64)
                ids = torch.from_numpy(np.concatenate([[eos], s])).to(dev)
                cache = m.new_cache(1, len(ids))
                for c in range(0, len(s), 1024):  # prefill in chunks (the cache carries the context); the last token predicts nothing
                    hid = m.forward(ids[None, c:min(c + 1024, len(s))], cache)
                    lg = m.logits(hid.reshape(-1, hid.shape[-1]))
                    lo, hi = IC.bounds_rows(lg, ids[c + 1:c + 1 + lg.shape[0]], m.exp_cdf, m.generic)
                    bi += float(-(torch.log2((hi - lo).double()) - 30).sum())
                pos = torch.arange(len(s), device=dev)[None]
                h = fm.hidden(ids[None, :len(s)], pos, fm.make_mask(torch.zeros(1, len(s), dtype=torch.int32, device=dev), len(s), pos))[0]
                for c in range(0, len(s), 1024):
                    lp = torch.log_softmax(h[c:c + 1024].float() @ fm.embed.float().T, -1)
                    bf += float(-lp.gather(1, ids[c + 1:c + 1 + lp.shape[0], None]).sum()) / math.log(2)
                n += len(s)
            res["sets"][name] = dict(tokens=int(n), segments=len(ss), int_bits_per_token=round(bi / n, 5), float_bits_per_token=round(bf / n, 5),
                                     int_vs_float_pct=round(100 * (bi / bf - 1), 4), seconds=round(time.time() - t0))
            print(name, res["sets"][name], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
