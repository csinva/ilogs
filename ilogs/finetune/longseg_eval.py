"""v15 exploration (eval only): the coder LM at long segments (S = 32K / 64K / 128K) with capped global attention.

Unzip cost per token grows with the KV each layer reads; with every layer windowed (fixed KV per slot) it stops growing
with S, which would allow longer segments. This module scores v12 (float weights, unquantized forward) and v11 with
per-layer attention layouts ("arms", ARMS below) on documents of at least S residual tokens.

Attention rule of a windowed layer with window W and n sinks (positions 0-based per unit, [EOS] at 0):
    k <= p and (k >= p - W + 1 or k < n)                      (kernels.window_visible with other W / n)
sinks="fixed" (ilogs-main, 2026-12-08): a sink i outside the window (i < p - W + 1) is scored as if it sat at distance
W + i from the query (key position p - W - i), so a capped layer never sees a q-k distance above W + n - 1 at any S.
Exact per row: score = q_rope(p) . k_rope(p - W - i) = q_norm . R(-(W + i)) k_norm (RoPE depends only on the distance),
so the sink keys are rotated once by -(W + i) and dotted with the unrotated queries. A sink inside the window keeps its
true position. The windowed part runs flex_attention (return_lse) and the outside-window sinks a dense [H, T, n] block;
the two are merged by log-sum-exp (selftest checks the merge against a single flex call with true positions).

Documents (frozen in data/agent_logs/results/longseg_sets.json; never written into heldout_sets.json):
  heldout_agent / heldout_syslog / fineweb_val / heldout_code2 / heldout_json: the frozen held-out documents, cut at
      2 x MAX_BYTES (512 KB, the by_position view of heldout_eval)
  code_py_concat: the 4 frozen heldout_code Python files (512 KB each), concatenated in sorted file order (one document)
  enwik8_long (8 x 1 MB slices) and pairlogs_long (6 sessions, 1.3-3.4 MB): report 01 benchmarks (not held out)
Each document goes through the coder input (minify, hoist 64, tokenize, dedup 48/192 at S) once per S; it is kept when
it has at least 32,768 residual tokens at S = 32K, and qualifies for length S when it has at least S residual tokens.
Segments: uniform cuts of S residual tokens; each segment is one row [EOS] + segment (positions 0..n).

Output: data/agent_logs/results/longseg/<arm>_S<S>[_<model>].json, per document bits, bytes, copy bytes, tokens and
bits / tokens per position bucket. --table aggregates them.
Run: .venv/bin/python -m ilogs.finetune.longseg_eval --build              (CPU, freezes the docs and caches tokens)
     .venv/bin/python -m ilogs.finetune.longseg_eval --arm a --S 131072   (1 GPU)
     .venv/bin/python -m ilogs.finetune.longseg_eval --selftest           (1 GPU, mask / merge parity)
"""
import argparse, datetime, glob, hashlib, json, math, os, time, warnings
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from ilogs.finetune import qwen3 as Q
from ilogs.finetune import heldout_eval as H
from ilogs.finetune import prepare as P

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "data" / "agent_logs" / "results"
SETS = RES / "longseg_sets.json"
OUT = RES / "longseg"
CACHE = Path("/data20/chandan.singh/cache/longseg")
MODELS = {"v12": "/data20/chandan.singh/runs/lp03_ft/v12_intqat/merged", "v11": "/data20/chandan.singh/runs/lp03_ft/s2_l20h/merged"}
LENGTHS = (32768, 65536, 131072)
MIN_RES = 32768
BUCKETS = [0, 1024, 4096, 16384, 32768, 65536, 131072]
BNAMES = ["0-1K", "1-4K", "4-16K", "16-32K", "32-64K", "64-128K"]
BENCH = {"enwik8_long": [f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml" for k in range(8)],
         "pairlogs_long": None}  # None: train.BENCH["bench_pairlogs_long"]
GLOBAL_BASE = [1, 6, 11, 21]  # v11 / v12 global layers (base-model index)
LOCAL = (1024, 4)

# arm -> (per-global-base-layer (W, sinks) or None = uncapped causal, sink mode). Layers outside GLOBAL_BASE keep LOCAL.
ARMS = {"a": ({b: None for b in GLOBAL_BASE}, "true")}
for W in (8192, 16384):
    for n in (4, 64):
        ARMS[f"b_g{W // 1024}k_s{n}"] = ({b: (W, n) for b in GLOBAL_BASE}, "true")
# (c): only some of the global layers keep a long window, the rest drop to the local 1K window (set after the drop-one probe)
ARMS["c_6_21_16k"] = ({1: LOCAL, 6: (16384, 4), 11: LOCAL, 21: (16384, 4)}, "true")
ARMS["c_6_21_8k"] = ({1: LOCAL, 6: (8192, 4), 11: LOCAL, 21: (8192, 4)}, "true")
ARMS["c_6_11_21_16k"] = ({1: LOCAL, 6: (16384, 4), 11: (16384, 4), 21: (16384, 4)}, "true")
for k in [k for k in ARMS if k != "a"]:  # sinks at a fixed distance W + i (all windowed layers, the 1K ones included)
    ARMS[k + "_fd"] = (ARMS[k][0], "fixed")
# second round (after the first results): base 1 matters, so (c) variants that keep it; RoPE controls with the globals capped
# at 32K (never a q-k distance above the trained range except through sinks); sink modes "fdg" (fixed-distance sinks in the
# capped global layers only, the 1K layers keep true positions) and "fdl" (fixed-distance sinks in the 1K layers only)
ARMS["c_1_6_21_16k"] = ({1: (16384, 4), 6: (16384, 4), 11: LOCAL, 21: (16384, 4)}, "true")
ARMS["c_1_6_11_16k"] = ({1: (16384, 4), 6: (16384, 4), 11: (16384, 4), 21: LOCAL}, "true")
ARMS["c_1_21_16k"] = ({1: (16384, 4), 6: LOCAL, 11: LOCAL, 21: (16384, 4)}, "true")
ARMS["a_fdl"] = ({b: None for b in GLOBAL_BASE}, "fdl")
ARMS["b_g16k_s64_fdg"] = (ARMS["b_g16k_s64"][0], "fdg")
ARMS["b_g32k_s4"] = ({b: (32768, 4) for b in GLOBAL_BASE}, "true")
ARMS["b_g32k_s4_fdg"] = (ARMS["b_g32k_s4"][0], "fdg")
ARMS["b_g32k_s4_fd"] = (ARMS["b_g32k_s4"][0], "fixed")


def now():
    return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S ET")


def sha(text):
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:16]


# ------------------------------------------------------------------ documents
def collect():
    """[(set, name, minified text)] of every candidate document (text never printed)."""
    from ilogs.minify import minify_exact
    from ilogs.finetune.train import BENCH as TB
    hs = json.loads(H.SETS.read_text())["sets"]
    out = []
    for name in ("heldout_agent", "heldout_syslog", "fineweb_val", "heldout_code2", "heldout_json"):
        docs = hs[name]["docs"]
        for d, (s, t) in zip(docs, H.read_docs(docs, 2)):
            ref = d.get("file") and Path(d["file"]).name or f"{d['source']}/{d['shard']}/{d['row']}"
            out.append((name, ref, t))
    code = sorted(zip(hs["heldout_code"]["docs"], H.read_docs(hs["heldout_code"]["docs"], 2)), key=lambda x: x[0]["file"])
    out.append(("code_py_concat", "+".join(Path(d["file"]).name for d, _ in code), "".join(t for _, (_, t) in code)))
    for name, files in BENCH.items():
        for f in files or TB["bench_pairlogs_long"]:
            out.append((name, Path(f).name, minify_exact(open(f, "rb").read())[0].decode("utf-8")))
    return out


def _zip(args):
    text, = args
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    from ilogs.finetune.prepare_zip import zip_tokens
    r = {}
    for S in LENGTHS:
        ids, n_full, _, _, cb = zip_tokens(tok, text, S, 48, 192)
        r[S] = (np.asarray(ids, np.uint32), int(n_full), int(cb))
    return r


def build(procs):
    docs = collect()
    print(f"{len(docs)} candidate documents", flush=True)
    with Pool(procs) as p:
        zs = p.map(_zip, [(t,) for *_, t in docs], chunksize=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    kept, arrays = [], {S: [] for S in LENGTHS}
    for (sname, ref, t), z in zip(docs, zs):
        if len(z[LENGTHS[0]][0]) < MIN_RES:
            continue
        kept.append(dict(set=sname, ref=ref, sha1=sha(t), bytes=len(t.encode("utf-8")), tokens_before_dedup=z[LENGTHS[0]][1],
                         **{f"res_{S}": int(len(z[S][0])) for S in LENGTHS}, **{f"copy_bytes_{S}": z[S][2] for S in LENGTHS},
                         qualifies=[S for S in LENGTHS if len(z[S][0]) >= S]))
        for S in LENGTHS:
            arrays[S].append(z[S][0])
    for S in LENGTHS:
        np.savez(CACHE / f"tokens_S{S}.npz", *arrays[S])
    summ = {}
    for d in kept:
        for S in d["qualifies"]:
            x = summ.setdefault(d["set"], {}).setdefault(str(S), dict(docs=0, tokens=0, bytes=0))
            x["docs"] += 1; x["tokens"] += d[f"res_{S}"]; x["bytes"] += d["bytes"]
    out = dict(built=now(), candidates=len(docs), lengths=LENGTHS, min_residual_tokens=MIN_RES,
               pipeline="minify, hoist 64, tokenize, dedup 48/192 at S, uniform cuts of S; held-out docs cut at 512 KB (heldout_eval by_position)",
               heldout_sets_sha1=hashlib.sha1(H.SETS.read_bytes()).hexdigest()[:12], token_cache=str(CACHE),
               qualifying=summ, docs=kept)
    SETS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


def load_docs(S):
    sets = json.loads(SETS.read_text())
    z = np.load(CACHE / f"tokens_S{S}.npz")
    arrs = [z[f"arr_{i}"] for i in range(len(sets["docs"]))]
    for d, a in zip(sets["docs"], arrs):
        assert len(a) == d[f"res_{S}"], d["ref"]
    return sets["docs"], arrs


# ------------------------------------------------------------------ model with per-layer layouts
def layouts(model, arm):
    """Per stored layer: None (causal) or (W, sinks)."""
    spec, _ = ARMS[arm]
    return [spec.get(b, LOCAL) if b in GLOBAL_BASE else LOCAL for b in model.config["base_layers"]]


_MASKS = {}


def block_mask(T, cfg, with_sinks, dev):
    from torch.nn.attention.flex_attention import create_block_mask
    key = (T, cfg, with_sinks)
    if key not in _MASKS:
        if cfg is None:
            fn = lambda b, h, q, k: k <= q
        else:
            W, n = cfg
            if with_sinks:
                fn = lambda b, h, q, k: (k <= q) & ((k >= q - (W - 1)) | (k < n))
            else:
                fn = lambda b, h, q, k: (k <= q) & (k >= q - (W - 1))
        _MASKS[key] = create_block_mask(fn, None, None, T, T, device=dev, _compile=True)
    return _MASKS[key]


_FLEX = []


def flex(*a, **k):
    import torch
    from torch.nn.attention.flex_attention import flex_attention
    if not _FLEX:
        _FLEX.append(torch.compile(flex_attention, dynamic=False))
    return _FLEX[0](*a, **k)


def attend(layer, x, cos, sin, inv_freq, cfg, mode, check_true_merge=False):
    """Attention of one Layer (non-QAT path of qwen3.Layer.forward) with layout cfg: [1, T, nh * hd]."""
    import torch
    B, T, _ = x.shape
    nh, nkv, hd = layer.nh, layer.nkv, layer.hd
    h = layer.input_layernorm(x)
    q, k, v = layer.qkv(h).split([nh * hd, nkv * hd, nkv * hd], -1)
    qn, kn = layer.q_norm(q.view(B, T, nh, hd)), layer.k_norm(k.view(B, T, nkv, hd))
    q, k, v = Q.rope(qn, cos, sin), Q.rope(kn, cos, sin), v.view(B, T, nkv, hd)
    t = lambda z: z.transpose(1, 2)
    scale = hd ** -0.5
    if cfg is None or (mode == "true" and not check_true_merge):
        a = flex(t(q), t(k), t(v), block_mask=block_mask(T, cfg, True, x.device), enable_gqa=True, scale=scale)
        return t(a).reshape(B, T, nh * hd)
    W, n = cfg
    oa, lse = flex(t(q), t(k), t(v), block_mask=block_mask(T, cfg, False, x.device), enable_gqa=True, scale=scale, return_lse=True)
    # sinks outside the window: i < p - W + 1
    g = nh // nkv
    if mode == "fixed":  # key at position -(W + i) relative to an unrotated query
        f = (-(W + torch.arange(n, device=x.device, dtype=torch.float32)))[:, None] * inv_freq[None, :]
        emb = torch.cat((f, f), -1)
        ks = Q.rope(kn[0, :n].float(), emb.cos()[:, None, :], emb.sin()[:, None, :])  # [n, nkv, hd]
        qs = qn[0].float()
    else:  # true positions (merge check only)
        ks, qs = k[0, :n].float(), q[0].float()
    ks = ks.repeat_interleave(g, 1)  # [n, nh, hd]
    s = torch.einsum("thd,nhd->htn", qs, ks) * scale  # [nh, T, n]
    p = torch.arange(T, device=x.device)
    out_win = torch.arange(n, device=x.device)[None, :] < (p[:, None] - W + 1)  # [T, n]
    s = s.masked_fill(~out_win[None], float("-inf"))
    m = torch.maximum(lse[0], s.amax(-1))  # [nh, T]
    wa = torch.exp(lse[0] - m)
    ws = torch.exp(s - m[..., None])  # [nh, T, n]
    vs = v[0, :n].float().repeat_interleave(g, 1)  # [n, nh, hd]
    num = oa[0].float() * wa[..., None] + torch.einsum("htn,nhd->htd", ws, vs)
    a = num / (wa + ws.sum(-1))[..., None]
    return a.to(x.dtype).transpose(0, 1).reshape(B, T, nh * hd)


def hidden(model, ids, pos, lay, mode, check_true_merge=False):
    import torch
    import torch.nn.functional as F
    x = F.embedding(ids, model.embed)
    cos, sin = Q.rope_tables.__wrapped__(pos, model.inv_freq, x.dtype)
    for layer, cfg in zip(model.layers, lay):
        m = mode if mode in ("true", "fixed") else "fixed" if cfg is not None and (cfg[0] > LOCAL[0]) == (mode == "fdg") else "true"
        x = x + layer.o(attend(layer, x, cos, sin, model.inv_freq, cfg, m, check_true_merge))
        hh = layer.post_attention_layernorm(x)
        g_, u = layer.gate_up(hh).chunk(2, dim=-1)
        x = x + layer.down(F.silu(g_) * u)
    return model.norm(x)


def token_nats(h, W, lab, chunk=8192):
    """Per-position cross-entropy (nats, float64 numpy) of h [T, d] against labels [T] (-100 = none)."""
    import torch
    out = torch.zeros(len(lab), dtype=torch.float64, device=h.device)
    for i in range(0, len(lab), chunk):
        y = lab[i:i + chunk]
        ok = y >= 0
        if not ok.any():
            continue
        lg = (h[i:i + chunk] @ W.t()).float()
        nll = torch.logsumexp(lg, -1) - lg.gather(1, y.clamp(min=0)[:, None])[:, 0]
        out[i:i + chunk] = torch.where(ok, nll, 0).double()
    return out.cpu().numpy()


def row(seg, T, eos):
    """[EOS] + segment, padded with [EOS] to T (pad positions continue; causal masks keep them away from real tokens)."""
    ids = np.full(T, eos, np.int64); ids[1:len(seg) + 1] = seg
    lab = np.full(T, -100, np.int64); lab[:len(seg)] = seg
    return ids, np.arange(T, dtype=np.int64), lab


def evaluate(arm, S, mname):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    eos = tok.eos_token_id
    Q.set_qat(None)
    model = Q.load(MODELS[mname], 0, 0, dev, attn="fa4")
    lay = layouts(model, arm)
    mode = ARMS[arm][1]
    docs, arrs = load_docs(S)
    T = S + 128
    t0, res = time.time(), []
    edges = np.array(BUCKETS[1:-1])
    with torch.no_grad():
        for d, a in zip(docs, arrs):
            bits, bb, bt = 0.0, np.zeros(len(BNAMES)), np.zeros(len(BNAMES), np.int64)
            for s0 in range(0, len(a), S):
                seg = a[s0:s0 + S]
                ids, pos, lab = row(seg, T, eos)
                ids, pos, lab = (torch.from_numpy(z).to(dev)[None] for z in (ids, pos, lab))
                h = hidden(model, ids, pos, lay, mode)
                nat = token_nats(h[0], model.embed, lab[0])[:len(seg)] / math.log(2)
                bk = np.searchsorted(edges, np.arange(len(seg)), side="right")
                bits += nat.sum()
                bb += np.bincount(bk, nat, len(BNAMES)); bt += np.bincount(bk, None, len(BNAMES)).astype(np.int64)
            res.append(dict(set=d["set"], ref=d["ref"], sha1=d["sha1"], bits=round(float(bits), 3), bytes=d["bytes"],
                            copy_bytes=d[f"copy_bytes_{S}"], tokens=int(len(a)), qualifies=S in d["qualifies"],
                            bucket_bits=[round(float(x), 3) for x in bb], bucket_tokens=bt.tolist()))
    OUT.mkdir(exist_ok=True)
    f = OUT / f"{arm}_S{S}{'' if mname == 'v12' else '_' + mname}.json"
    f.write_text(json.dumps(dict(arm=arm, S=S, model=MODELS[mname], model_name=mname, mode=mode,
                                 layouts={str(b): c for b, c in zip(model.config["base_layers"], lay)}, evaluated=now(),
                                 seconds=round(time.time() - t0), sets_sha1=hashlib.sha1(SETS.read_bytes()).hexdigest()[:12],
                                 buckets=BNAMES, docs=res), indent=1) + "\n")
    tb = sum(r["bits"] for r in res); nb = sum(r["bytes"] for r in res)
    print(f"{f.name}: {len(res)} docs, bpb {tb / nb:.5f}, {time.time() - t0:.0f} s", flush=True)


def selftest():
    """(1) arm a through this module vs qwen3 (fa4 kernels) on one 16K segment; (2) the LSE merge with true-position
    sinks vs one flex call with the window+sinks mask; (3) fixed sinks equal true sinks below S = W."""
    import torch
    dev = torch.device("cuda")
    tok = P.tokenizer(sorted(glob.glob(P.MODEL + "/*/"))[0])
    model = Q.load(MODELS["v12"], 0, 0, dev, attn="fa4")
    docs, arrs = load_docs(LENGTHS[0])
    T = 16384 + 128
    seg = arrs[0][:16384]
    ids, pos, lab = (torch.from_numpy(z).to(dev)[None] for z in row(seg, T, tok.eos_token_id))
    out = {}
    with torch.no_grad():
        doc = torch.zeros_like(ids, dtype=torch.int32); doc[0, len(seg) + 1:] = 1
        Q.MAX_UNIT = T
        ref = token_nats(model.hidden(ids, pos, model.make_mask(doc, T, pos))[0], model.embed, lab[0])[:len(seg)].mean()
        mine = token_nats(hidden(model, ids, pos, layouts(model, "a"), "true")[0], model.embed, lab[0])[:len(seg)].mean()
        out["a_vs_qwen3_nats"] = (float(ref), float(mine))
        lay = layouts(model, "b_g8k_s64")
        x1 = token_nats(hidden(model, ids, pos, lay, "true")[0], model.embed, lab[0])[:len(seg)].mean()
        x2 = token_nats(hidden(model, ids, pos, lay, "true", check_true_merge=True)[0], model.embed, lab[0])[:len(seg)].mean()
        out["merge_true_single_vs_lse"] = (float(x1), float(x2))
        lay = layouts(model, "c_6_21_8k")
        x3 = token_nats(hidden(model, ids, pos, lay, "true")[0], model.embed, lab[0])[:len(seg)].mean()
        x4 = token_nats(hidden(model, ids, pos, lay, "fixed")[0], model.embed, lab[0])[:len(seg)].mean()
        out["c_6_21_8k_true_vs_fixed"] = (float(x3), float(x4))
    print(json.dumps(out, indent=1))


def table():
    """Summary JSON (data/agent_logs/results/longseg_summary.json) and a printed table. For each length L, the documents
    qualifying at L (at least L residual tokens): pooled bpb / bpb_copies per arm at S = L and of v12 arm a at S = 32K on
    the same documents (the reference); per set and over all sets ("all") and over the held-out sets ("heldout", without the
    enwik8 / PairLogs benchmarks). By position: bits per token per bucket of every arm at every S on the 128K documents."""
    sets = json.loads(SETS.read_text())
    R = {}
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        R[(r["model_name"], r["arm"], r["S"])] = {x["sha1"]: x for x in r["docs"]}
    docs = sets["docs"]
    groups = lambda ds: dict({s: [d for d in ds if d["set"] == s] for s in dict.fromkeys(d["set"] for d in ds)},
                             all=ds, heldout=[d for d in ds if d["set"].startswith(("heldout", "code_py", "fineweb"))])

    def pool(key, ds):
        if key not in R or not ds:
            return None
        xs = [R[key][d["sha1"]] for d in ds]
        b, nb, cb = (sum(x[k] for x in xs) for k in ("bits", "bytes", "copy_bytes"))
        return dict(bpb=round(b / nb, 5), bpb_copies=round((b + 8 * cb) / nb, 5))

    out = dict(built=now(), note="bpb = LM bits / minified bytes; bpb_copies adds 8 x copy-list bytes", by_length={}, same_docs_128k={}, by_position={})
    for L in LENGTHS:
        ds = [d for d in docs if L in d["qualifies"]]
        G = groups(ds)
        out["by_length"][str(L)] = {g: dict(docs=len(v), tokens=sum(d[f"res_{L}"] for d in v),
                                            ref=pool(("v12", "a", 32768), v),
                                            arms={f"{m}:{arm}": pool((m, arm, L), v) for (m, arm, S) in sorted(R) if S == L})
                                    for g, v in G.items()}
    ds = [d for d in docs if 131072 in d["qualifies"]]
    for g, v in groups(ds).items():
        out["same_docs_128k"][g] = {f"{m}:{arm}:{S}": pool((m, arm, S), v) for (m, arm, S) in sorted(R)}
    for key in sorted(R):
        xs = [R[key][d["sha1"]] for d in ds]
        bb, bt = np.sum([x["bucket_bits"] for x in xs], 0), np.sum([x["bucket_tokens"] for x in xs], 0)
        out["by_position"][":".join(map(str, key))] = {n: (round(float(b / t), 4) if t else None) for n, b, t in zip(BNAMES, bb, bt)}
    (RES / "longseg_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for L, v in out["by_length"].items():
        print(f"== S {L}")
        for g, x in v.items():
            r = x["ref"]
            print(f"  {g:16s} docs {x['docs']:3d} tok {x['tokens']:9,d} ref(a@32K) {r['bpb']:.4f}/{r['bpb_copies']:.4f}")
            for arm, y in x["arms"].items():
                if y:
                    print(f"      {arm:24s} {y['bpb']:.4f} ({100 * (y['bpb'] / r['bpb'] - 1):+.2f}%)  copies {y['bpb_copies']:.4f} ({100 * (y['bpb_copies'] / r['bpb_copies'] - 1):+.2f}%)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--arm", nargs="*", default=[])
    ap.add_argument("--S", type=int, nargs="*", default=list(LENGTHS))
    ap.add_argument("--model", default="v12", choices=list(MODELS))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    if a.build:
        return build(a.procs)
    if a.selftest:
        return selftest()
    if a.table:
        return table()
    for arm in a.arm:
        for S in a.S:
            evaluate(arm, S, a.model)


if __name__ == "__main__":
    main()
