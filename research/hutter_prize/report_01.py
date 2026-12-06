#!/usr/bin/env python3
"""Generate research/hutter_prize/reports/01_runs_hutter.html (never hand-edit the HTML): handoff writeup of the Hutter Prize
work on fx2-cmix-T (reproduction, every idea tried to shrink S and its measured effect, the tooling, and what to do next).

Inputs, all in research/hutter_prize/results/: scratch.jsonl (train_scratch.py; data-5 runs and the whole-stream s06 runs W16_*),
score.jsonl (score_model.py: whole-stream / data-5 scores of upstream checkpoints and of the qat_train.py runs), qat.jsonl
(qat_train.py), eval.jsonl (eval_model.py), cpp_check.json, bench.jsonl, qat_bench.jsonl, profile_*.txt, prize_rules.json,
replay.jsonl (cmix replays); plus the data-5 fine-tunes in /data20/chandan.singh/hutter/runs/data-5/*/ and the build in
/data20/chandan.singh/hutter/build/fx2-cmix-T/run.  Reruns reports/make_index.py.
Run:  python3 research/hutter_prize/report_01.py
"""
import glob, hashlib, json, math, os, re, statistics, subprocess, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports"))
import arch_figure  # noqa: E402  (reports/arch_figure.py)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root
RES = os.path.join(HERE, "results")
H = "/data20/chandan.singh/hutter"
OUT = os.path.join(HERE, "reports/01_runs_hutter.html")
UP_COMMIT = "83f2603f3f7751da5f429fd32669807eb8510494"
REC = dict(S=100_424_672, archive=96_996_198, hours=37, writeup_loss=0.911)
FULL_TOKENS, FULL_ARTICLES, FULL_PRED = 586_459_020, 243_427, 586_215_331
LN2 = math.log(2)
MB = FULL_PRED / LN2 / 8 / 1e6  # MB of code per nat/token over the whole stream
CPU_LIMIT = 1.4
GROUPS = [
    ("Weight sharing", ["u6x2", "u6x2i", "u4x3", "u8x2"]),
    ("Extra loop compute, no new weights", ["u12p2", "u12p4", "u12p4m", "u12p4f", "u12x2"]),
    ("Per-pass adapters", ["u12p4_a64", "u12p4_a256", "u12x2_a64", "base12_a64"]),
    ("More distinct layers", ["base16"]),
]
DESC = {
    "base12": "12 blocks (record)", "u6x2": "6 blocks x2 (0-5, 0-5)", "u6x2i": "6 blocks, each twice (0,0,1,1,..)",
    "u4x3": "4 blocks x3", "u8x2": "8 blocks x2", "u12p2": "12, then 10-11 again", "u12p4": "12, then 8-11 again",
    "u12p4m": "0-7, 4-7 again, 8-11", "u12p4f": "0-3, then all 12", "u12x2": "12 blocks x2",
    "u12p4_a64": "u12p4 + rank-64 adapters", "u12p4_a256": "u12p4 + rank-256 adapters",
    "u12x2_a64": "u12x2 + rank-64 adapters", "base12_a64": "12 blocks + rank-64 adapters", "base16": "16 blocks",
    "base12_e32": "12 blocks, 32 epochs", "base12_e128": "12 blocks, 128 epochs", "base12_e256": "12 blocks, 256 epochs",
    "W16_u12p4": "12, then 8-11 again", "W16_u12p4_a256": "12, then 8-11 again + rank-256 adapters",
    "W16_u12p3k_a64": "12, then 8-10 again + rank-64 adapters (15 evaluations)", "W16_base12_a64": "12 blocks + rank-64 adapters",
    "W16_base16": "16 blocks", "W16_mlp1536": "MLP 1536 hidden units (no pruning)",
    "W16_mlp1536_p1": "MLP 1536, pruned to 768 at 50% of training", "W16_mlp1536_p8": "MLP 1536, pruned to 768 in 8 rounds (25% to 62.5%)",
}
QAT_DESC = {
    "q03_ctrl": "from q02_e16_lrh, 4 epochs, 15 levels (control)", "q03_mlp11": "MLP 11 levels", "q03_mlp9": "MLP 9 levels",
    "q03_mlp7": "MLP 7 levels (3-bit)", "q03_all11": "all 11 levels", "q03_all9": "all 9 levels", "q03_all7": "all 7 levels (3-bit)", "q03_all31": "all 31 levels (wider)", "q03_all31c": "all 31 levels, latents clamped to the 15-level range first",
    "q01_ctrl": "4 epochs", "q01_ctrl_e8": "8 epochs", "q02_e16": "16 epochs", "q02_e8_lrh": "8 epochs, lr / 2",
    "q02_e16_lrh": "16 epochs, lr / 2", "q01_lr4x": "4 epochs, lr x 4", "q02_e8_lr2x": "8 epochs, lr x 2",
    "q01_d05": "4 epochs, distill 0.5", "q01_d10": "4 epochs, distill 1.0", "q01_d05_lr4x": "4 epochs, distill 0.5, lr x 4",
    "q02_e8_d025": "8 epochs, distill 0.25", "q02_e8_d05": "8 epochs, distill 0.5", "q02_e16_d025": "16 epochs, distill 0.25",
    "q02_e16_d05": "16 epochs, distill 0.5", "q01_emb8": "4 epochs, 8-bit embeddings", "q01_emb8_d05": "4 epochs, 8-bit embeddings, distill 0.5",
}
QAT_GROUPS = [("Training length and learning rate", ["q01_ctrl", "q01_ctrl_e8", "q02_e16", "q02_e8_lrh", "q02_e16_lrh", "q01_lr4x", "q02_e8_lr2x"]),
              ("Distillation from the bf16 model (loss = (1 - a) CE + a KL)", ["q01_d05", "q01_d10", "q01_d05_lr4x", "q02_e8_d025", "q02_e8_d05", "q02_e16_d025", "q02_e16_d05"]),
              ("8-bit embedding and unembedding (more weight bytes)", ["q01_emb8", "q01_emb8_d05"]),
              ("Fewer weight levels: 4 more epochs from the best checkpoint (q02_e16_lrh) with 11, 9 or 7 levels, MLP only or all int4 sites",
               ["q03_ctrl", "q03_mlp11", "q03_mlp9", "q03_mlp7", "q03_all11", "q03_all9", "q03_all7", "q03_all31", "q03_all31c"])]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                          env={**os.environ, "TZ": "America/New_York"}).stdout.strip()


def dd(x, fmt="{:+.4f}", good_low=True):
    cls = "pos" if (x < 0) == good_low and x != 0 else ("neg" if x != 0 else "")
    return f'<span class="dd {cls}">({fmt.format(x)})</span>'


def col(x, fmt="{:+.2f}", good_low=True):
    cls = "posb" if (x < 0) == good_low and x != 0 else ("negb" if x != 0 else "")
    return f'<b class="{cls}">{fmt.format(x)}</b>'


def net(r, b):
    """change of S at the contest's scale (MB): code + weights (int4 = 0.5 B per parameter, in compressor and archive)"""
    dn = r["nats_per_token"] - b["nats_per_token"]
    w = (r.get("params_total_final", r["params_total"]) - b.get("params_total_final", b["params_total"])) / 1e6  # pruned runs: final size
    return dn, dn * MB, w, dn * MB + w


def cpu(r, b):
    """transformer CPU time relative to the record: matrix weights used per token (every layer evaluation)"""
    return r["matmul_weights_used_per_token"] / b["matmul_weights_used_per_token"]


def build_info():
    d = f"{H}/build/fx2-cmix-T/run"
    parts = {f: os.path.getsize(f"{d}/{f}") for f in ["cmix_orig", "comp_dict", "comp_order", "comp_tfweights", "header.dat"]}
    return os.path.getsize(f"{d}/cmix"), hashlib.md5(open(f"{d}/cmix", "rb").read()).hexdigest(), parts


def profile_breakdown(path):
    cats = {"KDA": r"chunk_kda|chunk_gated_delta|recompute_w_u|l2norm|chunk_gla|kda", "matmuls": r"nvjet|gemm|cutlass|xmma|splitK",
            "conv1d": r"causal_conv1d", "flash-attn": r"flash::|flash_fwd|flash_bwd",
            "elementwise": r"triton_|elementwise|vectorized|reduce"}
    tot = {k: 0.0 for k in cats}; allk = 0.0
    for line in open(path):
        if line.startswith("CPU self time"):
            break
        p = re.split(r"\s{2,}", line.strip())
        if len(p) < 10 or p[2] != "0.000us" or re.search(r"DistributedDataParallel|Compiled Region|ProfilerStep", p[0]):
            continue
        t = p[6]
        v = float(re.sub(r"[a-z]+$", "", t)) * (1e-3 if t.endswith("us") else 1.0 if t.endswith("ms") else 1e3)
        allk += v
        for k, rx in cats.items():
            if re.search(rx, p[0]):
                tot[k] += v; break
    tot["other"] = allk - sum(tot.values())
    return allk / 2, {k: v / 2 for k, v in tot.items()}


def finetune_runs():
    out = []
    for mj in sorted(glob.glob(f"{H}/runs/data-5/loop_*/model.json")):
        m = json.load(open(mj))
        tr = jl(os.path.join(os.path.dirname(mj), "train.jsonl"))
        m["name"] = os.path.basename(os.path.dirname(mj))
        m["gate"] = tr[-1].get("gate_abs_mean") if tr else None
        out.append(m)
    return out


def same_math(r):
    d = r["rel_loss_diff"]
    return "yes" if abs(d) < 2e-4 else f"<b class=negb>no</b> (loss {100*d:+.1f}%)"


def render():
    allR = {os.path.basename(r["out"]): r for r in jl(f"{RES}/scratch.jsonl")}
    R = {k: v for k, v in allR.items() if not k.startswith(("smoke", "W16"))}  # data-5 runs
    W = {k: v for k, v in allR.items() if k.startswith("W16")}                 # whole-stream s06 runs
    b = R["base12"]
    ev = {r.get("tag"): r for r in jl(f"{RES}/eval.jsonl")}
    d5, full = ev["base-data5"], ev["base-full"]
    cpp = json.load(open(f"{RES}/cpp_check.json"))
    size, md5, parts = build_info()
    sc = {r["tag"]: r for r in jl(f"{RES}/score.jsonl")}
    Q = {os.path.basename(r["out"]): r for r in jl(f"{RES}/qat.jsonl")}
    for f in glob.glob(f"{H}/runs/qat/q0*/result.json"):  # runs whose RESULT line was lost to a preemption during scoring
        Q.setdefault(os.path.basename(os.path.dirname(f)), json.load(open(f)))
    pr = json.load(open(f"{RES}/prize_rules.json"))
    L, Zp = pr["record"]["S"], pr["Z_eur"]
    ship = sc["w_6mq4"]["nats_per_token"]
    bf16 = sc["w_6m"]["nats_per_token"]
    gap = ship - bf16

    # ---- whole-stream s06: seeds and looping
    seeds = [W[f"W16_base12_s{i}"] for i in range(3) if f"W16_base12_s{i}" in W]
    wb = dict(seeds[0]); wb["nats_per_token"] = statistics.mean(s["nats_per_token"] for s in seeds)
    sd = statistics.stdev(s["nats_per_token"] for s in seeds)
    s06 = {n: net(W[n], wb) for n in W if not n.startswith("W16_base12_s")}

    # ---- QAT
    def qrow(n):
        r = sc[f"qat_{n}"]; q = Q[n]
        dn = r["nats_per_token"] - ship
        wmb = (q["weight_bytes"] - Q["q01_ctrl"]["weight_bytes"]) * 2 / 1e6
        return dn, dn * MB, wmb, dn * MB + wmb
    qn = {n: qrow(n) for g in QAT_GROUPS for n in g[1] if f"qat_{n}" in sc and n in Q}
    qbest = min(qn, key=lambda n: qn[n][3])
    qd = min((n for n in qn if "_d0" in n or "_d1" in n), key=lambda n: qn[n][3])

    # ---- bigger upstream checkpoints (bf16, against the 6m bf16)
    big = {t: (sc[f"w_{t}"]["nats_per_token"] - bf16, (sc[f"w_{t}"]["params"] - sc["w_6m"]["params"]) / 1e6) for t in ("8m", "10m")}

    # ---- data-5 results used in the summary table
    def rng_net(names):
        v = [net(R[n], b)[3] for n in names if n in R]
        return min(v), max(v)
    share = rng_net(["u6x2", "u6x2i", "u4x3", "u8x2"])
    F = finetune_runs()
    ctrl = next((m for m in F if not m["loop_layers"]), None)
    c_n = ev[ctrl["name"]]["nats_per_token"]
    ft_best = min(ev[m["name"]]["nats_per_token"] - c_n for m in F if m["loop_layers"] and m["name"] in ev)
    e128 = net(R["base12_e128"], b)

    # ---- replay (pass-through)
    rp = {r["tag"]: r for r in jl(f"{RES}/replay.jsonl") if not r.get("invalid")}
    passthru = None
    if "6mq4_v2" in rp and "6m_v2" in rp:
        da = (rp["6mq4_v2"]["archive_bytes"] - rp["6m_v2"]["archive_bytes"]) / 1e6
        passthru = (da, gap * MB, da / (gap * MB))

    rw = json.load(open(f"{RES}/rewrite.json"))
    rw_mb = rw["net_per_copy_bytes"] * 2 / 1e6  # two copies of the weights in S, decoder growth included

    # ---- throughput of concurrent runs on one H100 (results/conc_bench.jsonl)
    cb = jl(f"{RES}/conc_bench.jsonl")
    cb1 = {r["kind"]: r["agg_tokens_per_s"] for r in cb if r["n"] == 1}
    t8 = "".join(f"<tr><td>{r['kind']}</td><td class=r>{r['n']}</td><td class=r>{r['pack']}</td><td>{'yes' if r['mps'] else 'no'}</td>"
                 f"<td class=r>{r['agg_tokens_per_s'] / 1e6:.2f}M</td><td class=r>{col(100 * (r['agg_tokens_per_s'] / cb1[r['kind']] - 1), good_low=False) if r['n'] > 1 else ''}</td></tr>" for r in cb)

    # ---- Table 1: every idea, one line each
    def t1row(idea, why, where, code, w, tot, verdict, ref):
        f = (lambda x: "&ndash;" if x is None else f"{x:+.2f}")
        return (f"<tr><td>{idea}</td><td>{why}</td><td>{where}</td><td class=r>{f(code)}</td><td class=r>{f(w)}</td>"
                f"<td class=r>{'&ndash;' if tot is None else col(tot)}</td><td>{verdict} <a href='#{ref}'>&rarr;</a></td></tr>")
    rows = [
        ("Continue QAT from the shipped int4 checkpoint", "the int4 model codes 0.029 nats/token (3.0 MB) worse than its bf16 parent",
         "whole stream / whole stream", qn[qbest][1], qn[qbest][2], qn[qbest][3], f"<b>works</b>: best is {QAT_DESC[qbest]}; gains flatten (4 / 8 / 16 epochs: "
         f"{qn['q01_ctrl'][3]:+.2f} / {qn['q01_ctrl_e8'][3]:+.2f} / {qn['q02_e16'][3]:+.2f} MB)", "sec-3-4"),
        ("+ distillation from the bf16 model", "a teacher with the unquantized function", "whole stream / whole stream", qn[qd][1], 0.0, qn[qd][3],
         f"no gain over plain QAT at 8-16 epochs ({qn['q02_e16'][3]:+.2f} MB at 16)", "sec-3-4"),
        ("+ exact weight rewrite (sort units, delta-code scales)", "hidden-unit order is arbitrary, so a canonical order need not be stored",
         "no training / C++ inference on 737k tokens", qn[qbest][1], qn[qbest][2] + rw_mb, qn[qbest][3] + rw_mb,
         f"<b>works, small</b>: {-rw['net_per_copy_bytes']:,} B per copy, {rw_mb:+.3f} MB of S; predictions bit-identical", "sec-5-3"),
        ("Fewer weight levels (11, 9 or 7 = 3-bit), MLP only or all", "an entropy-coded grid with fewer levels saves 0.4-1.6 MB of weights",
         "whole stream (4 ep from the best) / whole stream", qn["q03_mlp11"][1] - qn["q03_ctrl"][1], qn["q03_mlp11"][2] - qn["q03_ctrl"][2],
         qn["q03_mlp11"][3] - qn["q03_ctrl"][3], f"<b>fails</b>: best arm (MLP 11 levels, shown, against its 15-level control) loses {qn['q03_mlp11'][3] - qn['q03_ctrl'][3]:+.2f} MB; "
         f"3-bit MLP {qn['q03_mlp7'][3] - qn['q03_ctrl'][3]:+.2f}, 3-bit all {qn['q03_all7'][3] - qn['q03_ctrl'][3]:+.2f} MB", "tab-4"),
        ("8-bit embedding and unembedding", "most of the quantization error might sit in the embeddings", "whole stream / whole stream",
         qn["q01_emb8"][1], qn["q01_emb8"][2], qn["q01_emb8"][3], f"worse than plain QAT for the same 4 epochs ({qn['q01_ctrl'][3]:+.2f} MB)", "sec-3-4"),
        ("Loop the last 4 layers (no new weights)", "more compute per token for free weights", "whole stream (16 ep) / whole stream",
         s06["W16_u12p4"][1], s06["W16_u12p4"][2], s06["W16_u12p4"][3], f"no effect (seed sd {sd * MB:.2f} MB)", "sec-3-1"),
        ("Loop + per-pass rank-256 adapters", "let each pass specialise", "whole stream (16 ep) / whole stream", s06["W16_u12p4_a256"][1], s06["W16_u12p4_a256"][2],
         s06["W16_u12p4_a256"][3], "code gain cancelled by adapter bytes", "sec-3-1"),
        ("16 distinct layers (+1.93M params)", "plain extra capacity, the comparison for looping", "whole stream (16 ep) / whole stream",
         s06["W16_base16"][1], s06["W16_base16"][2], s06["W16_base16"][3], "code gain cancelled by weight bytes (and 1.33x CPU)", "sec-3-3"),
        ("Train with 1536 MLP units, prune to 768", "a larger model may find better features, then be cut to the shipped size",
         "whole stream (16 ep) / whole stream", min(s06["W16_mlp1536_p1"][1], s06["W16_mlp1536_p8"][1]), 0.0, min(s06["W16_mlp1536_p1"][3], s06["W16_mlp1536_p8"][3]),
         f"<b>fails</b>: pruned models code worse than training at 768 directly (one shot {s06['W16_mlp1536_p1'][3]:+.2f}, 8 rounds {s06['W16_mlp1536_p8'][3]:+.2f} MB; seed sd {sd * MB:.2f}); "
         f"unpruned 1536 is {s06['W16_mlp1536'][3]:+.2f} MB net", "tab-3"),
        ("Upstream's 10M checkpoint instead of 6M", "the record's authors trained larger models", "upstream's training / whole stream (bf16)",
         big["10m"][0] * MB, big["10m"][1], big["10m"][0] * MB + big["10m"][1], "weights cost 10x the code gain", "sec-3-3"),
        ("Share blocks to save weights (6x2, 4x3, 8x2)", "halve weight bytes", "data-5 (64 ep) / data-5", None, None, share[0],
         f"loses {share[0]:.1f} to {share[1]:.1f} MB", "sec-3-1"),
        ("Gated second pass fine-tuned onto the shipped model", "cheapest way to test looping", "data-5 (4 ep fine-tune) / data-5",
         ft_best * MB, None, None, "gates stay near 0; no gain", "sec-3-2"),
        ("Train the record's model 2x longer (128 epochs)", "training length was the largest lever on data-5", "data-5 (128 ep) / data-5",
         None, 0.0, None, f"data-5 loss {e128[0]:+.3f} nats/token, but data-5 is memorised (scores below the shipped model); "
         "not checked on the whole stream", "sec-3-3"),
        ("Longer context across articles", "articles are independent sequences in the record", "no training / whole stream (loss by position)",
         None, None, None, "not run: early positions are already the easiest", "sec-3-5"),
    ]
    t1 = "".join(t1row(*r) for r in rows)
    t1 += f"<tr class=sep><td colspan=7>Contest thresholds (record S = {L:,} B; award = {Zp:,} &euro; &times; (record &minus; S) / record, minimum 1%)</td></tr>"
    t1 += "".join(f"<tr><td>{p}% prize ({p * Zp // 100:,} &euro;)</td><td></td><td></td><td></td><td></td><td class=r><b>{-p / 100 * L / 1e6:+.2f}</b></td><td>S &le; {int(L * (1 - p / 100)):,} B</td></tr>" for p in (1, 2, 3))

    # ---- Table 2: reproduction and scores of the shipped and upstream models
    t2 = (f"<tr class=ref><td>writeup: shipped model, whole stream (training loss)</td><td class=r>{FULL_PRED:,}</td><td class=r>{REC['writeup_loss']:.3f}</td><td></td></tr>"
          f"<tr><td>shipped model (int4), whole stream</td><td class=r>{full['predicted_tokens']:,}</td><td class=r>{ship:.4f} {dd(ship - REC['writeup_loss'])}</td><td class=r>5.92M</td></tr>"
          f"<tr><td>shipped model, data-5 (first 5%)</td><td class=r>{d5['predicted_tokens']:,}</td><td class=r>{d5['nats_per_token']:.4f} {dd(d5['nats_per_token'] - REC['writeup_loss'])}</td><td></td></tr>"
          f"<tr><td>shipped weights, activation quantization off, data-5</td><td></td><td class=r>{sc['d5_6mq4_noact']['nats_per_token']:.4f} {dd(sc['d5_6mq4_noact']['nats_per_token'] - d5['nats_per_token'])}</td><td></td></tr>"
          f"<tr class=sep><td colspan=4>upstream bf16 checkpoints, whole stream (diffs against the shipped int4 model)</td></tr>")
    for t, lab in (("6m", "6m.tch (the shipped model before QAT)"), ("8m", "8m.tch (16 layers)"), ("10m", "10m.tch (d_model 256)")):
        r = sc[f"w_{t}"]
        t2 += f"<tr><td>{lab}</td><td></td><td class=r>{r['nats_per_token']:.4f} {dd(r['nats_per_token'] - ship)}</td><td class=r>{r['params']/1e6:.2f}M</td></tr>"
    t2 += (f"<tr class=sep><td colspan=4>256 random data-5 articles: GPU parallel vs the compressor's own C++ inference</td></tr>"
           f"<tr><td>GPU parallel (packed micro batches)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['gpu_nats_per_token']:.6f}</td><td></td></tr>"
           f"<tr><td>C++ sequential, 1 core</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['cpp_nats_per_token']:.6f} {dd(cpp['cpp_nats_per_token'] - cpp['gpu_nats_per_token'], '{:+.6f}')}</td><td></td></tr>")

    # ---- Table 3: whole-stream s06
    t3 = "".join(f"<tr class=ref><td>{n}</td><td>12 blocks, seed {i}</td><td class=r>{W[n]['params_total']/1e6:.2f}M</td><td class=r>1.00x</td>"
                 f"<td class=r>{W[n]['nats_per_token']:.4f}</td><td></td><td></td><td></td></tr>" for i, n in enumerate(f"W16_base12_s{j}" for j in range(3)))
    for n in ["W16_u12p4", "W16_u12p3k_a64", "W16_u12p4_a256", "W16_base12_a64", "W16_base16", "W16_mlp1536", "W16_mlp1536_p1", "W16_mlp1536_p8"]:
        dn, code, w, tot = s06[n]
        pf = W[n].get("params_total_final", W[n]["params_total"])  # pruned runs: size and CPU after pruning (same as the 12-block baseline)
        cp = cpu(W[n], wb) if pf == W[n]["params_total"] else 1.0
        t3 += (f"<tr><td>{n}</td><td>{DESC[n]}</td><td class=r>{pf/1e6:.2f}M</td><td class=r>{cp:.2f}x</td>"
               f"<td class=r>{W[n]['nats_per_token']:.4f} {dd(dn)}</td><td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{col(tot)}</td></tr>")

    # ---- Table 4: QAT
    t4 = (f"<tr class=ref><td>shipped int4 model</td><td class=r>{ship:.5f}</td><td></td><td></td><td></td><td></td></tr>"
          f"<tr class=ref><td>its bf16 parent (6m.tch), for reference</td><td class=r>{bf16:.5f} {dd(bf16 - ship, '{:+.5f}')}</td><td class=r>{gap * -MB:+.2f}</td><td></td><td></td><td></td></tr>")
    for title, names in QAT_GROUPS:
        t4 += f"<tr class=sep><td colspan=6>{title}</td></tr>"
        for n in names:
            if n not in qn:
                continue
            dn, code, w, tot = qn[n]
            t4 += (f"<tr><td>{QAT_DESC[n]}</td><td class=r>{sc['qat_' + n]['nats_per_token']:.5f} {dd(dn, '{:+.5f}')}</td><td class=r>{code:+.3f}</td>"
                   f"<td class=r>{w:+.2f}</td><td class=r>{col(tot, '{:+.3f}')}</td><td class=r>{Q[n]['train_wall_s']/3600:.1f}</td></tr>")

    # ---- Table 5: position
    w6 = sc["w_6mq4"]
    t5 = "".join(f"<tr><td>{p['lo']:,}-{min(p['hi'], 131072):,}</td><td class=r>{p['tokens']/1e6:.1f}M</td><td class=r>{p['nats_per_token']:.3f}</td></tr>" for p in w6["by_position"])

    # ---- Table 6: speed
    B = {r.get("job"): r for r in jl(f"{RES}/bench.jsonl") if r.get("job")}
    up = [r for r in jl(f"{RES}/bench.jsonl") if r.get("job") == "2649888" and r["pack"] == 1][0]
    bfs = [("upstream loop (fla 0.5.1)", up), ("pack 4 + batched Muon + 6 loader processes", B["2650639"]),
           ("+ fla 0.6.1", B["2650692"]), ("+ inductor autotuning", B["2650773"])]
    qb = jl(f"{RES}/qat_bench.jsonl")

    def qname(v):
        s = ["checkpointing (upstream)" if not v["no_ckpt"] else "no checkpointing"]
        if v["compile"]:
            s.append("torch.compile" + (", fix " + v["fix"] if v.get("fix") else "") + (" (aot_eager)" if v.get("backend") == "aot_eager" else "")
                     + (", quantizer eager" if v.get("quant_eager") else ""))
        s.append(f"pack {v['pack']}")
        return ", ".join(s)
    t6 = "<tr class=sep><td colspan=4>bf16 training (train_6m recipe)</td></tr>"
    t6 += "".join(f"<tr{' class=ref' if i == 0 else ''}><td>{n}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if i == 0 else ' ' + dd(100*(r['tokens_per_s']/up['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td>"
                  f"<td class=r>{100*r['mfu']:.1f}</td><td>yes</td></tr>" for i, (n, r) in enumerate(bfs))
    t6 += "<tr class=sep><td colspan=4>quantization-aware training (quantize recipe)</td></tr>"
    keep = [r for r in qb if r["variant"].get("fix") in (None, "pre") and r["variant"].get("backend") != "aot_eager" and not r["variant"].get("quant_eager")]
    t6 += "".join(f"<tr{' class=ref' if r is keep[0] else ''}><td>{qname(r['variant'])}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if r is keep[0] else ' ' + dd(100*(r['tokens_per_s']/keep[0]['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td><td></td>"
                  f"<td>{same_math(r)}</td></tr>" for r in keep)
    pre2 = [r for r in qb if r["variant"].get("fix") == "pre" and r["variant"]["pack"] == 2][0]
    kern, cats = profile_breakdown(f"{RES}/profile_pack4_bm_proc6_fla061.txt")
    prof = ", ".join(f"{k} {100*v/kern:.0f}%" for k, v in cats.items())
    qc, qe = ev["qatcheck_compiled"], ev["qatcheck_eager"]
    arch_svg, t7, arch = arch_figure.render(arch_figure.load(RES))

    # ---- Table A1: all data-5 runs; Table A2: gated fine-tune
    def row(n, r, ref=False):
        dn, code, w, tot = net(r, b)
        cells = "<td></td>" * 3 if ref else f"<td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{col(tot)}</td>"
        return (f"<tr{' class=ref' if ref else ''}><td>{n}</td><td>{DESC.get(n, '')}</td><td class=r>{r['params_total']/1e6:.2f}M</td>"
                f"<td class=r>{cpu(r, b):.2f}x</td><td class=r>{r['nats_per_token']:.4f}{'' if ref else ' ' + dd(dn)}</td>{cells}"
                f"<td class=r>{r['tokens_per_s']/1e6:.2f}</td><td class=r>{r['train_wall_s']/60:.0f}</td></tr>")
    ta1 = row("base12", b, ref=True)
    for title, names in GROUPS:
        ta1 += f"<tr class=sep><td colspan=10>{title}</td></tr>" + "".join(row(n, R[n]) for n in names if n in R)
    ta1 += "<tr class=sep><td colspan=10>Training length (record's layout)</td></tr>" + "".join(
        row(n, R[n]) for n in ["base12_e32", "base12_e128", "base12_e256"] if n in R)
    ep = {R[n]["epochs"]: R[n]["nats_per_token"] for n in ["base12_e32", "base12", "base12_e128", "base12_e256"] if n in R}
    ta2 = ""
    for m in sorted(F, key=lambda m: (len(m["loop_layers"]) > 0, m["gate_lr_mult"], -len(m["loop_layers"]))):
        e = ev.get(m["name"])
        if not e:
            continue
        Ls = m["loop_layers"]
        vs = "" if m is ctrl else dd(e["nats_per_token"] - c_n, "{:+.5f}")
        ta2 += (f"<tr{' class=ref' if m is ctrl else ''}><td>{'none (control)' if not Ls else f'{Ls[0]}-{Ls[-1]}'}</td>"
                f"<td class=r>{'' if not Ls else format(m['gate_lr_mult'], 'g')}</td><td class=r>{len(Ls)*192:,}</td>"
                f"<td class=r>{e['nats_per_token']:.4f} {dd(e['nats_per_token'] - d5['nats_per_token'])}</td>"
                f"<td class=r>{vs}</td><td class=r>{'' if m['gate'] is None else format(m['gate'], '.3f')}</td></tr>")

    # ---- replay section text
    if passthru:
        da, dc, ratio = passthru
        rp_txt = (f"<li><b>Result</b>: archive {rp['6mq4_v2']['archive_bytes']:,} B with the int4 distributions vs {rp['6m_v2']['archive_bytes']:,} B with "
                  f"the bf16 ones: {da:+.2f} MB of archive for {dc:+.2f} MB of transformer code, a pass-through of <b>{ratio:.2f}</b>. "
                  f"Multiply the code columns of <a href='#tab-1'>Table 1</a> by this to get archive bytes.</li>")
        pt_sum = f"cmix passes {ratio:.2f} of a transformer gain into the archive"
    else:
        rp_txt = ("<li><b>Result</b>: pending. The two replays on the corrected files were submitted 2026-12-05 08:27 ET "
                  "(about 15-21 h each on one core); results append to <code>results/replay.jsonl</code> (tags 6mq4_v2, 6m_v2), "
                  "and rerunning this script fills this line in.</li>")
        pt_sum = "how much of a transformer gain cmix passes into the archive is still being measured"

    # ---- cost
    gpu_s = (sum(r["train_wall_s"] + r.get("eval_s", 0) for r in allR.values() if r.get("train_wall_s"))
             + sum(m["wall_s"] for m in F) + sum(q["train_wall_s"] for q in Q.values() if q.get("train_wall_s"))
             + sum(r.get("seconds", 0) for r in sc.values()))
    gpu_h = gpu_s / 3600
    cpu_h = 15.4 + 15.9 + 8  # replays (one finished invalid, one preempted) + PPMd pass

    summary = (f"<ul><li><b>Goal</b>: cut the Hutter Prize record fx2-cmix-T (S = {REC['S']:,} B) by 2-3% (&minus;2.0 to &minus;3.0 MB). "
               f"<b>Status: not reached.</b> The best measured change is <b>{qn[qbest][3]:+.2f} MB</b> of transformer code ({100 * qn[qbest][3] * 1e6 / L:+.2f}% of S), "
               f"from continuing the record's quantization-aware training for {QAT_DESC[qbest]} (trained and scored on the whole stream, all {FULL_TOKENS:,} tokens; a full cmix compression with it was not run); that is below the 1% minimum award "
               f"({-L / 1e8:.2f} MB), and {pt_sum}.</li>"
               f"<li><b>Reproduced</b>: the shipped transformer scores {ship:.4f} nats/token on the whole stream (writeup 0.911) on one H100, "
               f"and the GPU scorer agrees with the compressor's C++ inference to {100*cpp['rel_delta']:+.3f}%.</li>"
               f"<li><b>Did not work</b> (whole stream unless noted in <a href='#tab-1'>Table 1</a>): looped layers, per-pass adapters, more layers and larger upstream checkpoints all net "
               f"between {min(s06['W16_base16'][3], s06['W16_u12p4_a256'][3]):+.2f} and {big['10m'][0] * MB + big['10m'][1]:+.1f} MB, because the "
               f"int4 weights count twice in S; distillation and 8-bit embeddings did not improve QAT.</li>"
               f"<li><b>Tooling left behind</b>: exact compiled QAT ({pre2['tokens_per_s']/keep[0]['tokens_per_s']:.1f}x upstream), "
               f"bf16 training at {bfs[2][1]['tokens_per_s']/up['tokens_per_s']:.1f}x upstream, resumable sweeps, and a whole-stream scorer "
               f"(about {sc['w_6mq4']['seconds']/60:.0f} min per int4 model on one H100). Generated {now()} ET.</li></ul>")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize 01: fx2-cmix-T, what we tried and what to do next</title><link rel=stylesheet href="../../../reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td,th{{text-align:left}} td.r{{text-align:right;font-variant-numeric:tabular-nums}} .posb{{color:var(--accent)}} .negb{{color:var(--bad)}}
ul{{margin:.3em 0 .6em}} li{{margin:.1em 0}} h2{{margin-top:1.1em}} h3{{margin-top:.9em}}</style>
<script>addEventListener('DOMContentLoaded',()=>{{const o=()=>{{const t=document.getElementById(location.hash.slice(1));
if(t){{let d=t.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}}}}};o();addEventListener('hashchange',o);}});</script>
</head><body>
<nav class=topnav><a href="../../../reports/index.html">&larr; All reports</a></nav>
<h1>01. Hutter Prize: fx2-cmix-T reproduced, every idea we tried, and what to do next</h1>
<div class=box><b>Summary.</b> {summary}</div>

<table id=tab-1><caption><b>Table 1.</b> Every idea tried, one line each. Change of S in MB at the contest's scale, <b>negative = smaller S = better</b> (blue):
code = &Delta;nats/token &times; {FULL_PRED:,} tokens / ln 2 / 8 (the transformer's coding cost; how much of it reaches the archive is
<a href="#sec-3-6">Sec. 3.6</a>), weights = &Delta;params &times; 0.5 B &times; 2 copies (int4 weights sit in the compressor and count again in S).
<b>Data</b> (column 3, training / scoring): "whole stream" = all {FULL_TOKENS:,} tokens of enwik9's token stream; "data-5" = its first 5% (29.3M tokens), whose differences are scaled to the whole stream's token count and overstate gains.
Scores are the transformer's loss on an H100; no row is a full cmix compression of enwik9 (<a href="#sec-3-6">Sec. 3.6</a>). &rarr; links to the section.</caption>
<tr><th>idea</th><th>why</th><th>trained / scored on</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th><th>verdict</th></tr>{t1}</table>
<ul>
<li><b>The quantization gap is the one pocket that paid</b>: the int4 model codes {gap:.4f} nats/token ({gap * MB:.1f} MB) worse than its bf16 parent; continued QAT recovered {100 * qn[qbest][0] / -gap:.0f}% of it.</li>
<li><b>Capacity does not pay at this size</b>: every extra parameter costs 1 B of S, and a model that is better by 1 MB of code needs no more than 1M extra parameters to win; none came close.</li>
<li><b>Noise</b>: three seeds of the record's layout trained for 16 epochs on the whole stream differ by sd {sd:.4f} nats/token ({sd * MB:.2f} MB), as large as most architecture effects here.</li>
</ul>

<h2 id=sec-1>1. Setup</h2>
<ul>
<li><b>Contest</b>: S = compressor + self-extracting archive of enwik9; 1 CPU core, &lt;10 GB RAM, about 50 h, no GPU. Record fx2-cmix-T: S = {REC['S']:,} B, archive {REC['archive']:,} B, about {REC['hours']} h each way.</li>
<li><b>Model</b>: cmix (PPMd + about 460 models) with a 6M-parameter transformer (12 layers, d_model 192, KDA + sliding-window attention, PPMd prior embedding), int4 weights and 8-bit activations, weights embedded in the binary; every part and its size: <a href="#fig-1">Fig. 1</a>, <a href="#tab-7">Table 7</a> (<a href="https://github.com/astOwOlfo/fx2-cmix-transformer-v1/tree/{UP_COMMIT}">upstream @ {UP_COMMIT[:8]}</a>). The transformer alone codes about {ship * MB:.1f} MB; the rest of cmix brings the archive to {REC['archive']/1e6:.1f} MB.</li>
<li><b>Data</b>: the compressor's own token stream of enwik9 ({FULL_TOKENS:,} tokens, {FULL_ARTICLES:,} articles, 205 PPMd probabilities per token). data-5 = the first 9,286 articles (29.3M tokens). Training and scoring use the same data, as in the contest.</li>
<li><b>Upstream recipes</b>: train_6m (320 epochs bf16, lr 5e-4), then quantize (QAT from 6m.tch, lr 2.5e-6, 128 epochs), then cooldown (fp32 numerics with flex attention, the deployed numerics). All scores here use the cooldown numerics for int4 models.</li>
</ul>

<h2 id=sec-2>2. Reproduction and checks</h2>
<ul>
<li><b>Build</b>: <code>setup.sh</code> + <code>build_fx2_cmix_T.sh</code> (LLVM 17.0.6, UPX 3.96, upstream script unchanged): run/cmix {size:,} B ({parts['comp_tfweights']:,} B of int4 weights), md5 {md5[:12]}...; record compressor = S &minus; archive = {REC['S'] - REC['archive']:,} B.</li>
<li><b>Not run</b>: a full encode + decode of enwik9 under contest rules (<code>roundtrip.sh</code>, about 57 h each way on our Xeon 8468V, over the 24 h P4 limit; the attempt was killed).</li>
<li><b>Scoring</b>: the GPU scores the transformer in one parallel pass; it matches the writeup and the compressor's sequential C++ inference (<a href="#tab-2">Table 2</a>). data-5 is harder than the whole stream ({d5['nats_per_token']:.4f} vs {ship:.4f}).</li>
<li><b>Quantization gap</b>: switching the shipped weights' activation quantization off makes data-5 worse, so the gap to bf16 sits in the int4 weights, not the 8-bit activations.</li>
</ul>
<table id=tab-2><caption><b>Table 2.</b> Shipped and upstream transformers, nats per predicted token. <b>Data:</b> no training (upstream's checkpoints); each row names its scoring data: whole stream = all of enwik9's token stream, data-5 = its first 5%, C++ rows = 256 random data-5 articles. Diffs against the writeup, the shipped model, or the GPU (C++ row).</caption>
<tr><th>model and data</th><th>predicted tokens</th><th>nats/token</th><th>params</th></tr>{t2}</table>

<h2 id=sec-3>3. What we tried, why, and what happened</h2>

<h3 id=sec-3-1>3.1 Looped transformers</h3>
<ul>
<li><b>Why</b>: reusing layers adds compute per token without adding weight bytes, and weights count twice in S. The user's hypothesis was that a careful form of parameter looping could help.</li>
<li><b>Step 1, data-5 from scratch</b> (64 epochs, 15 layouts, <a href="#tab-a1">Table A1</a>): sharing blocks to halve the weights loses {share[0]:.1f} to {share[1]:.1f} MB; repeating 2-4 layers or the full stack gains at most a few tenths of a MB, and per-pass adapters gave the same gain with or without a loop.</li>
<li><b>Step 2, whole stream with seeds</b> (s06, 16 epochs each, <a href="#tab-3">Table 3</a>): with three seeds of the baseline, the loop alone is within noise and the adapters' code gain is paid back in adapter bytes.</li>
<li><b>Verdict</b>: looping does not help this model. The loop adds no capacity that a few more distinct layers or adapters would not add, and the CPU budget (about {CPU_LIMIT}x the record's transformer time) caps the number of extra passes.</li>
</ul>
<table id=tab-3><caption><b>Table 3.</b> Runs from scratch, 16 epochs, bf16, one H100 each. <b>Data:</b> trained and scored on the whole stream (all {FULL_TOKENS:,} tokens). Diffs and change of S against the mean of the three baseline seeds ({wb['nats_per_token']:.4f}, sd {sd:.4f}).</caption>
<tr><th>run</th><th>layout</th><th>params</th><th>CPU</th><th>nats/token</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th></tr>{t3}</table>

<h3 id=sec-3-2>3.2 Gated second pass on the shipped model</h3>
<ul><li><b>Why</b>: the cheapest test of looping, with no training from scratch: add a second pass over some layers to the shipped model, x &larr; x + g (block(x) &minus; x) with a per-channel gate g initialised at 0, and fine-tune with QAT for 4 epochs on data-5 against a no-loop control.</li>
<li><b>Result</b>: at most {ft_best:+.5f} nats/token against the control; the gates stay near 0, so a converged model does not learn to use the extra pass (<a href="#tab-a2">Table A2</a>). This led to the from-scratch runs of <a href="#sec-3-1">Sec. 3.1</a>.</li></ul>

<h3 id=sec-3-3>3.3 More capacity and longer training</h3>
<ul><li><b>16 distinct layers</b> (whole stream, <a href="#tab-3">Table 3</a>): {s06['W16_base16'][1]:+.2f} MB of code for {s06['W16_base16'][2]:+.2f} MB of weights, net {s06['W16_base16'][3]:+.2f} MB, within about one seed sd, at 1.33x CPU.</li>
<li><b>Upstream's own larger checkpoints</b> (<a href="#tab-2">Table 2</a>, bf16, whole stream): 10m.tch codes {big['10m'][0]:+.4f} nats/token against 6m.tch ({big['10m'][0] * MB:+.2f} MB) for {big['10m'][1]:+.2f}M parameters ({big['10m'][1]:+.2f} MB of S); 8m.tch is worse than 6m.tch. 8m and 10m also score badly on the first 32 tokens of each article, a sign they were trained with merged articles.</li>
<li><b>Longer training</b> (data-5, from scratch, 32 / 64 / 128 / 256 epochs: {' / '.join(f'{v:.3f}' for k, v in sorted(ep.items()))} nats/token): the largest lever on data-5, but at 128 epochs data-5 scores below the shipped model ({d5['nats_per_token']:.3f}), so part of it is memorisation. The record already trains 320 epochs on the whole stream; a longer whole-stream run (several node-days) was not tried.</li></ul>

<h3 id=sec-3-4>3.4 Closing the quantization gap (the one idea that worked)</h3>
<ul><li><b>Why</b>: the shipped int4 model codes {gap:.4f} nats/token worse than its bf16 parent 6m.tch ({gap * MB:.2f} MB), the largest known pocket, and closing it adds no weight bytes.</li>
<li><b>Prerequisite, exact compiled QAT</b>: upstream's QAT runs eager at {keep[0]['tokens_per_s']/1e6:.2f}M tokens/s because torch.compile drops the bf16 rounding of the weight scales (loss +2.4%). Making that rounding an opaque custom op (<code>qat_compile_fix.py</code>, fix "pre") keeps the loss within 1e-4 of eager at {pre2['tokens_per_s']/1e6:.2f}M tokens/s (<a href="#tab-6">Table 6</a>). Check: 4 epochs of QAT fine-tuning on data-5 give {qc['nats_per_token']:.4f} compiled vs {qe['nats_per_token']:.4f} eager.</li>
<li><b>Method</b> (<code>qat_train.py</code>): start from the shipped QAT checkpoint (6m-q4-fp32.tch, keeping its learned scales), warm up 5% then cosine lr to 0, score the whole stream with the cooldown numerics. Starting QAT from bf16 6m.tch instead is a poor proxy: its scale initialisation starts at loss 2.2 (weight scales 1.6x and activation scales about 5x the trained ones).</li>
<li><b>Result</b> (<a href="#tab-4">Table 4</a>): more epochs help with diminishing returns; lr / 2 is slightly better at 16 epochs; distillation from the bf16 model helps at 4 epochs (0.02 MB) but not at 8-16; 8-bit embeddings code worse and add bytes. Best: {QAT_DESC[qbest]}, {qn[qbest][3]:+.3f} MB, {100 * qn[qbest][0] / -gap:.0f}% of the gap. Checkpoint: <code>{H}/runs/qat/{qbest}/model.tch</code>.</li></ul>
<table id=tab-4><caption><b>Table 4.</b> QAT continued from the shipped checkpoint, scored with the cooldown numerics. <b>Data:</b> trained and scored on the whole stream (all {FULL_TOKENS:,} tokens). Diffs against the shipped model; weights = extra weight bytes x 2.</caption>
<tr><th>run</th><th>nats/token</th><th>code MB</th><th>weights MB</th><th>change of S (MB)</th><th>H100 h</th></tr>{t4}</table>

<h3 id=sec-3-5>3.5 Context across articles (not run)</h3>
<ul><li><b>Why considered</b>: the record codes each article as an independent sequence; giving the model context from earlier articles could help if early positions were starved of context.</li>
<li><b>Check</b>: the shipped model's whole-stream loss by position (<a href="#tab-5">Table 5</a>) is lowest in the first 128 tokens of each article (article headers are formulaic), so there is no sign of context starvation. Dropped.</li></ul>
<table id=tab-5><caption><b>Table 5.</b> Shipped model, nats/token by position of the predicted token inside its article. <b>Data:</b> no training; scored on the whole stream.</caption>
<tr><th>position</th><th>tokens</th><th>nats/token</th></tr>{t5}</table>

<h3 id=sec-3-6>3.6 Pass-through: how much of a transformer gain reaches the archive</h3>
<ul><li><b>Why</b>: cmix mixes the transformer with about 460 other models, so 1 MB less transformer code may shrink the archive by less than 1 MB. Table 1's code columns assume 1:1.</li>
<li><b>Method</b>: replay two probability files through the record's cmix (<code>cmix -e ... --load-transformer-probs</code>, <code>ilhp01_replay.sbatch</code>): the shipped int4 model's and its bf16 parent's distributions ({gap * MB:.2f} MB apart in code). Files come from <code>score_model.py --save-probs</code> (224 GB each).</li>
<li><b>Bug found and fixed</b>: the first replay coded the archive at 113.25 MB with cmix reporting a transformer loss of 10.3 nats/token: my files put the prediction of token k in row k, while cmix reads row k as the distribution of token k+1. The rows were shifted, <code>score_model.py</code> now writes cmix's convention, and the replay script aborts if cmix's first loss reading exceeds 2 nats/token.</li>
{rp_txt}</ul>

<h2 id=sec-4>4. Tooling built</h2>
<ul>
<li><b>Training speed</b> (<a href="#tab-6">Table 6</a>): 2-4 micro batches per forward, Muon's Newton-Schulz batched by shape (bit-identical), batches built in worker processes into pinned shared memory, fla 0.6.1 (<code>make_venv_fla061.sh</code>; data-5 score within 3e-5). Kernel time at pack 4: {prof}. MFU is low because d_model 192 makes every op memory-bound.</li>
<li><b>Exact compiled QAT</b>: <a href="#sec-3-4">Sec. 3.4</a>. Two earlier fixes ("bits", "op") were exact but lost the speedup.</li>
<li><b>Sweeps</b>: <code>ilhp02_sweep.sbatch</code> runs one sweep line per GPU (SCRIPT = train_scratch.py or qat_train.py), skips finished runs, and every run checkpoints every 500 steps and resumes after preemption (resume checked to 5e-5 of an uninterrupted run).</li>
<li><b>Scoring</b>: <code>score_model.py</code> scores any checkpoint on the whole stream with a parallel ordered loader ({sc['w_6mq4']['seconds']/60:.0f} min for an int4 model, {sc['w_6m_probs']['seconds']/60:.0f} min for bf16), with loss by position and article length, per-token nats and cmix probability files.</li>
</ul>
<table id=tab-6><caption><b>Table 6.</b> Training throughput, M tokens/s, one H100 (diffs against the first row of each block). <b>Data:</b> short benchmark runs on data-5 (speed does not depend on the data). MFU counts 6 x matrix
parameters + softmax attention. "Same math" = same loss as upstream on a fixed batch (within 2e-4).</caption>
<tr><th>setup</th><th>M tokens/s</th><th>MFU %</th><th>same math</th></tr>{t6}</table>

<h2 id=sec-5>5. Handoff: where things are and what to try next</h2>
<h3 id=sec-5-1>5.1 Where things are</h3>
<ul>
<li><b>Code and results</b>: <code>research/hutter_prize/</code> in the ilogs repo (<code>scripts/</code>, <code>sweeps/</code> one line per run, <code>results/*.jsonl</code> every number in this report, <code>report_01.py</code> builds this page).</li>
<li><b>Large files</b> (<code>{H}/</code>): <code>train_data/</code> whole-stream tokens + PPMd priors (230 GB), <code>data-5/</code>, <code>train/fx2-cmix-T/</code> upstream training code with the checkpoints in <code>models/</code> (6m.tch, 6m-q4-fp32.tch = shipped, 8m.tch, 10m.tch), <code>build/fx2-cmix-T/run/</code> the built compressor, <code>runs/qat/</code> and <code>runs/scratch/</code> every trained model (model.tch + result.json + train.jsonl), <code>replay/</code> cmix replays, <code>logs/</code> slurm logs.</li>
<li><b>Python envs</b>: <code>/data20/chandan.singh/venvs/hutter-fx2-fla061</code> (training and scoring), <code>hutter-fx2-uvpy</code> (upstream lockfile); both use the interpreter in <code>/data20/chandan.singh/cache/uv-python</code>. Toolchain for building cmix: <code>{H}/toolchain</code>.</li>
<li>Everything above is readable by all users. Probability files for replays are deleted after use (224 GB each); regenerate with <code>sweeps/score01_whole_6m_probs.txt</code>.</li>
<li><b>To run jobs as another user</b>: 25 files in <code>scripts/</code> and <code>sweeps/</code> hard-code my paths, and the outputs (<code>runs/</code>, <code>logs/</code>, <code>probs/</code>, <code>replay/</code>, <code>results/</code>, <code>TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton</code>) are not writable by others. Make a new dir R2 on /data20, copy <code>{H}/train</code> and <code>build</code> (under 0.4 GB), symlink <code>train_data</code>, <code>data-5</code> and <code>toolchain</code> read-only from mine, then run <code>grep -rl chandan.singh scripts sweeps</code> and replace <code>{H}</code> with R2, the repo path with your clone, and the Triton cache with your own; the venvs can stay where they are (read-only use).</li>
</ul>
<h3 id=sec-5-2>5.2 Pitfalls</h3>
<ul>
<li><b>P4 preemption</b>: training and scoring resume (submit with <code>--requeue</code>); cmix replays and full compressions cannot resume and take 15-57 h on one core.</li>
<li><b>/data20 is NFS</b> (about 100 MB/s cold): sweeps read the 230 GB priors once up front (<code>WARM=1</code>); do not write a 224 GB file in the same job that reads the priors.</li>
<li><b>Never torch.compile upstream QAT without the "pre" fix</b>; the loss silently gets 2.4% worse.</li>
<li><b>cmix probability files</b>: row k = distribution of token k+1; check cmix's printed "transformer loss" (about 0.9) before trusting a replay.</li>
<li><b>data-5 overstates gains</b> and is memorised by long runs; seed noise at 16 epochs is {sd * MB:.2f} MB. Confirm anything promising on the whole stream with seeds.</li>
</ul>
<h3 id=sec-5-3>5.3 Ideas not yet tried, roughly in order</h3>
<ul>
<li><b>Rest of the quantization gap</b> ({(gap + qn[qbest][0]) * MB:.1f} MB left): rounding-aware methods on top of QAT (learned rounding, GPTQ-style error feedback), finer scale groups for the most sensitive matrices (costs scale bytes), or QAT with the cooldown numerics in the loop.</li>
<li><b>Make the weights cheaper to code</b>: the weights take 2,930,652 B (upstream's lossless FX2TFWC2: 5,868,864 int4 weights at 3.786 bits each = 2.78 MB, the rest scales and small tensors) and count twice in S (the compressor and the self-extracting archive each carry a copy), so 5.86 MB or 5.8% of S. Each 0.1 bit/weight saved is worth 147 KB of S, so cutting 1 bit/weight (1.47 MB of S) pays if the loss rises by less than {1.47 / MB:.4f} nats/token. A review with Fable 5.2 measured the shipped weights on CPU (<code>scripts/weight_stats_[1-4].py</code>) and ranked the options below.
<ul>
<li><b>What the measurements show.</b> The int4 codes are i.i.d. clipped Gaussians (entropy 3.786 bits, matching the coder; 10.7% zeros, 8.7% at the clip ±7); per-tensor tables or row/column context save under 13 KB, less than their side information. Corresponding matrices in adjacent blocks are uncorrelated (cosine at chance; the block-to-block delta has 1.5-1.7x the energy of the matrix), and MLP and gate matrices are full rank (effective rank 161-163 against 169 for noise; only q/k are mildly low rank). The 15-level clip is the main inefficiency: on the bf16 parent's weights at about 3.79 bits, an unclipped, entropy-coded uniform grid has 3.4x lower weight MSE than the shipped clipped grid (0.0075 against 0.0254), or matches the best clipped MSE at about 0.2 bit less.</li>
<li><b>Reading of Table 1.</b> 16 layers buy 2.09 MB of code for 1.93 MB of weights and adapters 0.45 for 0.39, so the shipped size sits near the point where a weight bit is worth what it costs. Schemes that only remove information from the weights (sharing, deltas, pruning, fewer levels) should lose about what they save unless they target bits the loss does not use. The -0.06 and -0.16 MB nets are within seed noise (sd of a two-run difference about 0.24 MB).</li>
<li><b>1. Unclipped grid with a rate term (rate-aware QAT).</b> Widen from 15 to 63 levels (clamp ±31; still int8 in the kernels), start from the best continued-QAT checkpoint (function-preserving), and add λ·Σ bits(code) to the loss with λ = 2·ln2/{FULL_PRED/1e6:.1f}M = 2.4e-9 nats/token per weight bit (the true exchange rate, two copies). Bits come from a running per-type histogram with a straight-through gradient; the decoder's adaptive bit-tree just gets 63 symbols. Expected -0.3 to -1.0 MB. Cheapest decisive test: clamp ±15, no rate term, 4 epochs at lr/2 against a 4-epoch control (0.15 node-hours); the rate rises at most 0.16 bit (+0.24 MB), so it passes if the loss falls more than 0.0022 nats/token beyond the control. Full run with 3 values of λ: about 0.9 node-hours.</li>
<li><b>Measured since (q03, <a href="#tab-4">Table 4</a>): fewer levels fail.</b> 11, 9 and 7 levels (MLP only or all sites, 4 epochs from the best checkpoint) lose 1.4 to 9.9 MB net. Fable 5.2 checked the checkpoints: the scale re-fit, saturation and activation scales behaved; the cause is that the model sits in an optimum tuned to its exact 15-level rounding. Re-gridding moves the deployed MLP weights by 3% of their energy (1.3x the whole rounding error), which costs +0.08 nats/token on the first batch, and 4 epochs recover only to +0.017. The comparison of weight MSE against the latent weights (above) was the wrong reference. This also lowers the estimate for idea 1, since the rate term removes information from the deployed weights too. The last test of this line widened every site to 31 levels from the same start. Without clamping, latent weights past the old clip took new values and the first batch was 0.10 nats/token worse (q03_all31); with the latents clamped to the 15-level range (<code>--clamp-latent 7</code>, first batch within 0.0003 of the control) it still ended {qn['q03_all31c'][0] - qn['q03_ctrl'][0]:+.4f} nats/token worse than the control (net {qn['q03_all31c'][3] - qn['q03_ctrl'][3]:+.2f} MB); the gap opens during the learning-rate warmup and does not close. Extra freedom destabilises this optimum rather than helping, so by the agreed rule the weight-rate line (ideas 1, 2 and 4) is closed; idea 3 (free bytes) and the exact rewrite remain.</li>
<li><b>2. Sensitivity-aware bit allocation.</b> Every row now gets about 3.8 bits regardless of how much the loss cares; with the rate term of idea 1, insensitive rows can widen their step, down to all zeros (mixed 3/4-bit is the hard version). Gain at equal loss is about 0.36·σ² bits, σ = sd across rows of ln(Fisher × step²): 0.25 MB for a 2x spread, 1.0 MB for 4x. First test: one gradient pass on data-5 to measure σ (under 0.1 node-hours); drop the idea if σ &lt; 0.5.</li>
<li><b>3. Free bytes, no training.</b> The non-int4 part is 153 KB per copy (28,281 fp32 parameters at 27.5 bits each = 97 KB, scales 23 KB, names and metadata 6.6 KB). Store fp32 tensors as bf16 or 8-bit, drop names (fixed order), code scales as 8-bit log steps: about -0.12 to -0.15 MB of S for under 0.001 nats/token; costs one scoring pass and a decoder change.</li>
<li><b>4. Fewer q/k dims in softmax blocks 3, 7, 11</b> with a group penalty on (q_i, k_i) pairs: 101-105 of 192 dims carry 99% of the |q_i||k_i| product in blocks 3 and 11. At most -0.07 to -0.1 MB; only if idea 1 does not already zero them.</li>
<li><b>5. Not recommended: cross-layer deltas, low-rank or sparse adapters on a shared base.</b> Coding a delta saves -0.5·log2(1-ρ²) bits per weight; the measured correlation ρ is 0.000, and reaching 0.5 bit needs ρ about 0.8, i.e. layers sharing most of their energy, which is close to the hard sharing that lost 3-7 MB on data-5 (Table A1). A soft pull toward W_l-1 is a rate penalty with an arbitrary prior mean; idea 2 (zero mean, optimizer chooses where to drop bits) dominates it. Shared codebooks, tensor-train or Kronecker factors fail for the same reason given full-rank MLPs, vector or trellis quantization is bounded at about 0.25 bit (0.37 MB) at equal MSE, and a learned context model for the codes has nothing to model.</li>
<li><b>Not worth it: exact weight symmetries.</b> A second Fable 5.2 review (<code>scripts/weight_sym/</code>, using an emulation of the weight coder that reproduces the shipped file to 17 B) asked whether rewriting the weights by output-preserving symmetries (unit permutations, sign flips, rescalings, rotations) makes them cheaper to code. Activations are int8 before every int4 matmul, so permutations are bit-exact but relu&sup2; rescalings and rotations are not (rotations need requantization and QAT; transform coding gain 0.008 bit/weight, about 12 KB of S). On i.i.d. codes a canonical order saves only log2(n!) per group: 12 MLPs &times; 768! = 75,113 bits, and all discrete symmetries together at most 24 KB of S. Measured, cumulative: folding the KDA q/k/v row scales into the fp32 conv and setting embedding scales to 1 saves 8.6 KB of S (exporter only); sorting MLP units by up-row scale another 6.0 KB (bit-exact); a delta coder for the sorted scales with a tie-break another 11.5 KB (about 30 lines in the C++ decoder). Total about 26 KB of S, 2.6% of the 1% threshold. <b>Done for the exact part</b> on the best QAT checkpoint (<code>scripts/weight_sym/rewrite/</code>, outputs in <code>{H}/rewrite/</code>): sorting the 12 MLPs and 18 KDA gate low-rank pairs and the extended coder take the real weight file from {rw['base_bytes']:,} to {rw['c2_bytes']:,} B; minus {rw['decoder_growth_upx_bytes']} B of decoder code that is {rw_mb:+.3f} MB of S (Table 1). The C++ transformer inference (TransformerOpt, as linked into cmix) gives byte-identical probabilities and logits for the original and rewritten weights on {rw['infer_tokens']:,} tokens (256 articles, same SHA-256). The scale folds were left out because they move predictions at 1e-7 (another {rw['excluded_fold_per_copy_bytes'] * 2 / 1e3:.1f} KB of S).</li>
<li><b>Measured since (s07, <a href="#tab-3">Table 3</a>): training larger and pruning fails.</b> 16 epochs from scratch with 1536 MLP hidden units, pruned to 768 by ||down column|| &times; RMS activation, one shot at 50% or in 8 rounds from 25% to 62.5% (<code>train_scratch.py --prune-mlp</code>, slices weights and optimizer state): both end {s06["W16_mlp1536_p1"][0]:+.4f} / {s06["W16_mlp1536_p8"][0]:+.4f} nats/token against training at 768 directly, about 6 seed sd worse. The unpruned 1536 model gains {-s06["W16_mlp1536"][1]:.2f} MB of code for {s06["W16_mlp1536"][2]:.2f} MB of weights (net {s06["W16_mlp1536"][3]:+.2f}), the same break-even as 16 layers. Fable rated this idea as likely null before the run; no follow-up.</li>
<li><b>Outlook.</b> Fable's estimate for the stack (QAT -0.49, ideas 1+2 -0.3 to -1.0, idea 3 -0.13) is -0.9 to -1.6 MB: about 60% chance of the 1% threshold, about 15% of 2% (needs cheaper bits to make the 16-layer model net positive), and 3% needs a modelling gain (a longer or better bf16 recipe) or the cmix side. Two cheap diagnostics it suggested: a 1-epoch continued-QAT run (if it gives most of the -0.38 MB of 4 epochs, the gain is a numerics or scale mismatch being repaired), and checking the claim that the gap sits in the weights by QAT with activation quantization off from the start.</li>
</ul></li>
<li><b>CPU-side changes with no weight cost</b>: an online-adapted output bias or small head for the transformer during compression, or changes to how cmix mixes the transformer (needs C++ work and replays to measure).</li>
<li><b>Measure the pass-through first</b> (<a href="#sec-3-6">Sec. 3.6</a>): it scales every number in Table 1.</li>
<li><b>Before any submission</b>: port changes to the C++ inference, check CPU time on one core, and run <code>roundtrip.sh</code> end to end (needs a partition with a longer time limit than P4's 24 h).</li>
</ul>

<h3 id=sec-5-4>5.4 Discussion log and experiments in flight (2026-12-05)</h3>
<p>Notes on the ideas discussed with the user and Fable 5.2 on 2026-12-05 after the closes in <a href="#sec-5-3">Sec. 5.3</a>. Rows marked pending are filled in as runs finish.</p>
<ul>
<li><b>Fable brainstorm, CPU measurements.</b> (a) Pass-through read from the two running replays at 27% of the stream: archive gap / transformer code gap = 0.76 (0.72 to 0.81 per 10M-token window); if it holds, 1 MB of S = 0.0124 nats/token, continued QAT is worth about -0.37 MB and extra parameters look worse (final number in <a href="#sec-3-6">Sec. 3.6</a>). (b) Output-side online corrections of the shipped model's distribution (temperature, bias, order-1/2 bias, a dense 205x205 head, mixing with PPMd) save at most 0.0013 nats/token on a 36M-token sample: the model is calibrated (mean entropy 0.861 against loss 0.859). (c) Match, cache and cross-article inputs save at most 0.0014 nats/token: the transformer already memorises repeats from earlier articles. (d) One bf16 epoch is 6.2 H100-minutes, so the record's 320 epochs are about 4 node-hours. Ranked ideas: longer bf16 training (s08), QAT at a higher learning rate (q04), cmix-side mixing changes in C++ (CPU-only prefix replays), free bytes (score03), window 2048 (score03, q04).</li>
<li><b>Throughput / MFU</b> (<a href="#tab-8">Table 8</a>): one run per H100 already gets nearly all the throughput; 2 to 4 runs per GPU under CUDA MPS add 4-5%, without MPS they lose 13-15%. MFU stays at 6-9% because the model is small (d_model 192) and its kernels are bound by memory bandwidth, not by idle time. The sweep launcher now has <code>PER_GPU=k MPS=1</code>; short runs share a GPU two at a time, long runs keep their own GPU.</li>
<li><b>Lightweight tokenizer</b> (user idea; Fable critique): a K-merge BPE of the preprocessed stream removes 13-36% of positions (K = 16-256), but the merged continuation symbols hold 6-28% of the loss and only half are predicted with p &gt; 0.99; exact per-symbol decoding for cmix needs about 0.96-0.99 transformer passes per symbol, so the CPU saving mostly disappears, and CPU is not the binding constraint (about 13 h of slack under the 50 h limit). Fable expects a null. Probe (s_tok): data-5, 64 epochs, 48 merges (22% fewer positions) against byte controls, compared in nats per original symbol (eval nats / 29.31M symbols); pass only if better by 0.0124 nats/symbol and 2 seed sd. <b>Result: killed.</b> Tokenized runs 1.1029 nats/symbol (sd 0.0013, 3 seeds; 1.41 nats per token) against byte controls 1.0383 (sd 0.0027, 3 seeds): <span style='color:#f66'>+0.0645</span> worse, about 5 MB of S at the pass-through of 0.76. Part of the gap is that the tokenized run sees 22% fewer positions per epoch at equal epochs, but the gap is 25 seed sd and far beyond what that could close. Phrase codes (next bullet) rely on the same mechanism and are dropped with it.</li>
<li><b>Phrase replacement</b> (user idea): replace frequent long substrings by unused short code words with an invertible find/replace before compression, like the record's word dictionary but for phrases. Fable measured it on the whole stream (586M symbols, shipped int4 model, 534.4M nats; 1 MB of S = 7.30M nats). Result: <b>not worth building</b>, about +0.02 to +0.14 MB at best.<ul><li>Why: a replace-all moves information but does not remove it. After retraining, the model pays for the code what it used to pay for the whole phrase. The only removable cost is nats the model spends inside a phrase after its identity is already fixed, and the model is well calibrated (positions with p &gt; 0.99 hold 0.07% of the loss).</li><li>Upper bound (nats on every symbol after the first, in every replaced occurrence): 26 to 44 MB for 2-symbol phrases, 2.0 MB for phrases of 16+ symbols. This is not a saving. It counts real word choices that the code would have to carry.</li><li>Removable part (symbols after the prefix already fixes the phrase in 99% / 91% of its occurrences, minus an xz-compressed phrase table): 628 phrases save 0.13M nats (+0.016 MB); 5,265 phrases save 1.18M nats (+0.14 MB). Beyond about 1k phrases the table costs more than it saves.</li><li>Long phrases are already nearly free: phrases of 16+ symbols cover 18% of the stream but hold 3.5% of the loss.</li><li>Risks not counted: codes hide words from cmix's word models, and the gain needs a full retrain. Code words that "flow well" are also unsafe: a bigram absent from the data can appear at the boundary between a code and the next symbol, which breaks the inverse. The 51 unused byte values are the safe choice of codes.</li><li>The tokenizer probe (48 BPE merges, previous bullet; killed) tests the same mechanism, since a one-symbol phrase code is a merge. Scripts: <code>scripts/phrase_probe/</code> (README has the commands); logs and the 99% selections: <code>results/phrase_probe/</code>.</li></ul></li>
<li><b>Preprocessing rethink</b> (Fable, CPU only, whole stream with the shipped model's per-symbol nats; its re-implementation of the dictionary encode reproduces the real stream byte for byte). Verdict: <b>little room</b>. About 0.15-0.2 MB of S is measured and low risk; everything larger is speculative.<ul><li>Where the loss sits: word codes in prose are 50% of all nats (choosing the next word, which preprocessing cannot remove). Spaces are 21.8% of symbols but 2.9% of nats; markup, XML and HTML are cheap (0.24-0.73 nats/symbol). Early positions in an article are cheaper than late ones, so splitting long articles gains nothing.</li><li>Header stream numbers (go at the next stream rebuild): revision timestamps for ids above 16.19M are in time order; the model pays 10.8 bits each, while interpolating from already decoded records needs 5.4. Older revision ids follow page-id order (0 violations in 87,719). Saving 127 KB coded, about 0.10 MB of S, about 100 lines in <code>phda9_preprocess.h</code>.</li><li>Interlanguage links equal to the page title (go at the next rebuild): 244,176 of 677,708 links (36%) repeat the title and cost 96 KB coded. Replacing them with a "same" mark is invertible since titles are decoded first. About 0.05 MB.</li><li>Derivable numbers in about 36k census-bot town articles (degree-minute-second coordinates from decimals, area and density units): at most 142 KB coded, about 0.06 MB, fiddly fallbacks. Optional.</li><li>Space stuffing (drop the space before a word, mark the exceptions): 15.8% shorter stream, but the word-or-punctuation choice remains; expected 0-0.3 MB. Fable's rule was to probe it only if the tokenizer probe was not a clear null; that probe failed, so skipped.</li><li>Article order: costs about 0.4 MB of S (order file 201 KB plus page-id deltas) and now only helps PPMd and cmix, since the transformer never sees across articles. Net effect could be -0.4 to +0.4 MB; testing it needs a full rebuild and retrain, so not first.</li><li>No room: dictionary size, order and code lengths (code space is full; spelled-out words are not more costly than 3-byte words at matched frequency), capital flags (real information about names), escapes (under 0.03 MB).</li><li>Any stream change needs new PPMd priors (7.5 h on one CPU core) and a retrained transformer, so these are worth bundling into one rebuild. Scripts: <code>scripts/prep_probe/</code> (README lists the order).</li></ul></li>
<li><b>Learned segmentation replacing the word dictionary</b> (user idea: treat preprocessing like BPE and learn which subsequences, multi-word or subword, get codes, chosen for compression rather than frequency). Fable built 7 arms that encode the same 9,286 data-5 articles (43.7M cleaned bytes) from the cleaned text, with vocabularies learned on the whole 895 MB body in the record's code space (80 / 3,840 / 40,960 codes). Each arm has its own PPMd priors from the real cmix PPMd and passes an exact round-trip check. Fable's prior: about 5% chance any arm passes.<ul><li>Arms: <code>wrt</code> (control, rebuilt; identical to data-5); <code>wsub</code> (4,365 rarest-word slots given to BPE pieces of spelled-out words); <code>wphr</code> (same slots given to phrases such as "United States"); <code>wfreq</code> (same words, codes by frequency); <code>lsub</code> (BPE over lowercase words, 44,880 entries); <code>raw</code> (no dictionary, diagnostic); <code>bpe</code> (GPT-style BPE of raw text, 27% fewer symbols; plus an 88-epoch run to match positions).</li><li>CPU results before any GPU run: PPMd (the transformer's prior input) is worse in every learned arm, from +0.0048 nats/symbol (<code>wsub</code>) to +0.154 (<code>bpe</code>). cmix without the transformer, first 2,400 articles, is also worse in every arm: +1.4% (<code>wsub</code>) to +26.7% (<code>bpe</code>). The dictionary cost changes by at most 16 KB. Why WRT is hard to beat: its words are tuned to this corpus and grouped by topic, so the first code byte acts as a word class.</li><li>GPU test (s_lbpe, job 2656540, 15 runs, about 0.6 node-hours): 64 epochs, 2-3 seeds per arm, metric eval nats / 29.32M reference symbols plus dictionary cost. Pipeline check: <code>wrt</code> must land at 1.0383 +/- 0.006. Pass: at least 0.0124 better than <code>wrt</code> and more than 2 seed sd; a pass earns a whole-stream rebuild and cmix replay, not a ship. <b>Result: every arm fails.</b> Control <code>wrt</code> 1.0394 (sd 0.0036, 3 seeds; pipeline check passed). Differences in nats/ref symbol including the dictionary cost (MB of S): <code>wsub</code> <span style='color:#f66'>+0.0157 (+1.3)</span>, <code>wphr</code> <span style='color:#f66'>+0.0227 (+1.8)</span>, <code>wfreq</code> <span style='color:#f66'>+0.0338 (+2.7)</span>, <code>lsub</code> <span style='color:#f66'>+0.0533 (+4.3)</span>, <code>bpe</code> <span style='color:#f66'>+0.278 (+22.4)</span>, <code>bpe88</code> <span style='color:#f66'>+0.170 (+13.7)</span>. The transformer loses more than PPMd did, so replacing the dictionary is closed. <code>wfreq</code> keeps the same words and only breaks the grouping, and costs 2.7 MB, so the grouping matters to the transformer too; that motivates the regrouped dictionaries (next bullet). Scripts: <code>scripts/lbpe/</code> (builder <code>make_lbpe_data.py</code>, decision table <code>lbpe_collect.py</code>).</li></ul></li>
<li><b>Corpus-tuned regrouping of english.dic</b> (user request: beat the hand-made grouping; Fable plan, implemented in <code>scripts/lbpe/dict_cluster.py</code>). Same 44,515 words and code lengths; words are moved between code blocks by balanced exchange clustering on 75M (word, space, word) pairs of the main body (10% of chunks held out), so the first code byte (and the second for 3-byte words) is a better word class. The stream length does not change and every arm round-trips.<ul><li>Proxy (held-out mutual information between the first code bytes of adjacent words, nats): english.dic 0.819, shuffled within tiers 0.547, learned first byte (<code>wcl1</code>) 1.009. Learned 3-byte sub-blocks (<code>wcl2</code>) raise the byte 1-2 measure from 1.152 to 1.188.</li><li>CPU screen against english.dic (PPMd 1.50124 nats/ref symbol; cmix without the transformer on the first 2,400 articles 349,377 B): <code>wshuf</code> <span style='color:#f66'>+0.0119</span> / <span style='color:#f66'>+2.5%</span> (sanity check: grouping matters); <code>wcl1</code> <span style='color:#4af'>-0.0010</span> / <span style='color:#4af'>-0.20%</span>; <code>wcl2</code> <span style='color:#4af'>-0.0014</span> / <span style='color:#4af'>-0.15%</span>; <code>wcl2f</code> (frequency order inside blocks) <span style='color:#4af'>-0.0006</span> / <span style='color:#4af'>-0.24%</span>; <code>wcl2a</code> (second byte aligned with the 2-byte block of the same value) <span style='color:#4af'>-0.0015</span> / <span style='color:#4af'>-0.14%</span>. The dictionary grows by 8.4-11.5 KB after xz, about the size of the whole-stream cmix saving, so on the CPU side the net is near zero; a gain has to come from the transformer.</li><li>GPU test (s_lbpe2 job 2656580, s_lbpe3 job 2656582; 3 seeds each, 2 for <code>wshuf</code>; control = <code>lbpe_wrt</code>; same pass rule). <b>Result: a small real gain, under the 1 MB bar.</b> Differences in nats/ref symbol against <code>lbpe_wrt</code>, paired by seed (all 3 seeds agree in sign for the learned groupings): <code>wcl2a</code> <span style='color:#4af'>-0.0028</span> (paired sd 0.0009; about -0.22 MB of S), <code>wcl2</code> <span style='color:#4af'>-0.0023</span> (0.0006), <code>wcl1</code> <span style='color:#4af'>-0.0021</span> (0.0007), <code>wcl2f</code> +0.0001 (0.0015; frequency order inside blocks does not help), <code>wshuf</code> <span style='color:#f66'>+0.0285</span> (+2.3 MB). So the hand-made grouping is worth about 2.3 MB to the transformer, and the learned one adds about 10% to that. Together with the CPU-side gains (PPMd -0.0015, cmix -0.14%) and the +9 KB dictionary, <code>wcl2a</code> is worth roughly 0.2 MB. It changes the stream, so it needs new PPMd priors and a retrained transformer; it belongs in the same rebuild as the header-stream transforms (about 0.15 MB), not in a run of its own.</li><li>Side result, the no-dictionary <code>raw</code> arm: 0.0450 nats/ref symbol better than <code>lbpe_wrt</code> at 64 epochs (1 seed), but with 49% more symbols it trains on 49% more positions, and on data-5 64 to 128 epochs gains 0.21. A run at 43 epochs (matched positions, s_lbpe4) is pending. It would also cost 49% more decode CPU, and PPMd (+0.065) and cmix (+8.8%) are worse on it.</li></ul></li>
<li><b>Context across articles</b> (user request): the articles are in the record's similarity order, but the transformer starts every article from an empty state. s_merge (job 2656583) joins consecutive data-5 articles into documents of up to N tokens with upstream's <code>max_merge_tokens</code> (new flag <code>train_scratch.py --max-merge</code>), so the KDA state and the 1024-token window carry across article boundaries in training and eval; 64 epochs. Result: <b>worse</b>. Control 1.0380 nats/ref symbol (sd 0.0028, 3 seeds). Paired by seed: up to 131,072 tokens (232 documents) <span style='color:#f66'>+0.0244</span> on all 3 seeds (about +2 MB); up to 16,384 tokens (2,043 documents) <span style='color:#f66'>+0.0019</span> (2 seeds). Merged runs predict about 9k more article-first symbols, which accounts for about 0.001 of this. The rest is likely the training regime: fewer, longer documents give less varied micro batches. Not tried: training per article and only scoring with merged context.</li>
<li><b>Quantization gap, q05</b> (user request: rounding-aware and other methods; Fable design, <code>scripts/qat_extras.py</code>, new <code>qat_train.py</code> flags). 4 more QAT epochs from q02_e16_lrh on the whole stream, like q03_ctrl. Two corrections from Fable: (1) result.json's <code>weight_bytes</code> is nominal (log2 15 bits per weight), the same for every 15-level arm, so the weight term of earlier comparisons was always 0; the new <code>int4_code_bytes</code> is the entropy of the deployed codes (shipped model 3.786 bits per weight; the real coder spends 0.93% more). (2) The control gets worse with more QAT: q02_e16_lrh 0.90701, q03_ctrl 0.90795. Motive: 51.6% of q02_e16_lrh's unclipped latents sit within 0.05 code units of a rounding boundary and 14.8% of the codes change between checkpoints (oscillation, Nagel et al. 2022). Results, net MB of S against q03_ctrl (code via nats at 0.0124 per MB plus code bytes x 2): control repeat 0.90802 (+0.005; run noise is tiny); oscillation freezing <span style='color:#f66'>+0.88</span> / <span style='color:#f66'>+1.02</span> (two thresholds), with a tie break toward cheaper codes <span style='color:#f66'>+1.10</span>; damping <span style='color:#f66'>+0.94</span>; rate-aware QAT at lambda 1e-7 / 1e-6 <span style='color:#f66'>+3.33</span> / <span style='color:#f66'>+5.46</span> (code bytes fall 6% / 9% but loss rises 0.046 / 0.074); latent averaging over the last quarter <span style='color:#f66'>+0.20</span>. <b>All fail.</b> Holding weights at a level costs more than the oscillation does, and making codes cheaper costs far more loss than it saves. Kept from this round: a slower-adapting int4 code model in the weight coder saves 27.8 KB per copy at no loss (about -0.056 MB of S, emulated in <code>scripts/weight_sym/s5_coder_rate.py</code>; the C++ decoder change is not written).</li><li><b>Ternary weights, stage 1</b> (user request; Fable plan, <code>scripts/qat_levels.py</code>, <code>--levels</code> in train_scratch.py and qat_train.py, <code>scripts/score_levels.py</code>). Break-even against int4: ternary MLP (1.53 bits, 46% zeros) saves 2.0 MB and may lose at most +0.025 nats/token; all block matrices save 3.3 MB for +0.041. Ternary codes run on the existing int8 kernels at the same speed, but there is no speedup to pay for a wider model: MLP 1152 costs 1.30x CPU (fits), MLP 1536 1.61x (does not). Re-gridding the MLP to ternary changes 15-19% of the weight energy, about 15x the int4 noise; Fable's prior is about 5% that matched-width ternary wins and about 20% that 5 or 7 levels with a long recipe win by 0.2 MB. Stage 1 on data-5 (about 1.5 node-hours): t01a (QAT from step 0: int4 MLP, ternary LSQ, BitNet absmean, ternary after the first third; bf16 references and wide parents) and t01b (32 QAT epochs from bf16 parents: ternary plain, blended, progressive 15 to 3 levels, BitNet, StretchedElasticQuant, distillation, high lr; 5 and 7 levels; down or up projection only; all block matrices; wide 1152 and 1536). Go to the whole stream if the best matched-width ternary arm is within +0.5 MB of int4 or wide-1152 ternary matches int4; take 5 or 7 levels instead if only they are within +0.3 MB. Running.</li>
<li><b>cmix mixing changes</b> (Fable, C++): mixer weight sets keyed by transformer entropy or rank, a final APM keyed by the transformer's bit probability, a separate learning rate for the transformer input, and an ablation of the certainty override; tested by 5% prefix replays on CPU. Pending.</li>
<li><b>Runs in flight</b>: s08 (whole stream bf16 for 32 and 64 epochs, and 64 more epochs on upstream's 320-epoch 6m.tch at 1/4 of the peak lr; go if the gain per doubling holds or the continuation gains 0.004 nats/token); q04 (QAT from a 16-epoch bf16 model at peak lr 2.5e-5, 2.5e-4 and 1e-3, measured by the gap to bf16; and 4 QAT epochs at window 2048 against the q03 control); score03 (the shipped model scored with window 512 and 2048; q02_e16_lrh with fp32 tensors rounded to bf16 and weight scales on an 8-bit log grid, <code>scripts/free_bytes.py</code>). Pending.</li>
<li><b>score03 results.</b> Window at scoring time only (shipped model, trained at 1024): 512 gives {sc["w_6mq4_win512"]["nats_per_token"]:.5f} and 2048 gives {sc["w_6mq4_win2048"]["nats_per_token"]:.5f} nats/token against {ship:.5f}, both worse, so a longer window needs training at that window. q04_win2048 trained 4 more QAT epochs from q02_e16_lrh at window 2048 and scores {sc["qat_q04_win2048"]["nats_per_token"]:.5f} at window 2048 against q03_ctrl's {sc["qat_q03_ctrl"]["nats_per_token"]:.5f} (same 4 epochs at 1024): <span style='color:#f66'>+0.0004</span>, so dropped (the bar was 0.003 better). Free bytes on q02_e16_lrh ({sc["qat_q02_e16_lrh"]["nats_per_token"]:.5f}): fp32 tensors rounded to bf16 give {sc["fb_fp32bf16"]["nats_per_token"]:.5f} (no change; halves the 97 KB per copy of fp32 tensors, about -0.1 MB of S, estimate), weight scales on an 8-bit log grid give {sc["fb_scale8"]["nats_per_token"]:.5f} (+0.0003 nats/token, about +0.02 MB of code for a few KB of scale bytes: not worth it).</li>
<li><b>Replays are not checkpointed.</b> cmix has no save/restore; the user decided to leave the two replays at P4 without process checkpointing (DMTCP was considered).</li>
</ul>
<table id=tab-8><caption><b>Table 8.</b> Total training throughput of 1 to 4 concurrent runs on one H100 (<code>scripts/ilhp01_conc_bench.sh</code>). <b>Data:</b> trained on data-5 (4 epochs each); throughput measured after compilation. Diff in % against one run of the same kind.</caption>
<tr><th>kind</th><th>runs</th><th>pack</th><th>MPS</th><th>tokens/s (sum)</th><th>vs 1 run (%)</th></tr>{t8}</table>

<h2 id=sec-6>6. How the record works, and the size of every part of its transformer</h2>
<p>Sources: upstream's <code>README.md</code> and <code>writeup.md</code>, <code>src/predictor.cpp</code> and the training recipes in <code>{H}/build/fx2-cmix-T</code>. Sec. 6.1 is the short version; each later subsection adds detail.</p>
<h3 id=sec-6-1>6.1 The idea in one paragraph</h3>
<p>Compressing a file is the same problem as predicting it: an arithmetic coder turns a predictor that gives the true next symbol probability p into about -log2 p bits, so the archive size is the predictor's total cross-entropy on enwik9. fx2-cmix-T is the previous record fx2-cmix (Kaido Orav and Byron Knoll), a cmix-family compressor that mixes hundreds of hand-built statistical models, with one change: its small LSTM, trained online during compression, is replaced by a 6M-parameter transformer trained offline on GPUs for 26 hours. The transformer's weights ship inside both the compressor and the self-extracting archive (2.93 MB each), and it runs on one CPU core with int8 kernels within the 50-hour limit. Because the weights were trained on enwik9 itself, the compressor is specialised to that file.</p>
<h3 id=sec-6-2>6.2 The pipeline, end to end</h3>
<ol>
<li><b>Preprocess</b> enwik9 (inherited from fx2-cmix; code in <code>src/readalike_prepr/</code> and <code>src/preprocess/</code>), in three invertible steps:
<ul>
<li><i>Article order.</i> Articles are permuted so that similar articles sit next to each other (upstream clustered article embeddings; the permutation ships as <code>src/readalike_prepr/data/new_article_order</code>), which helps every model that learns from recent context.</li>
<li><i>Wiki clean-up</i> (from phda9, Alexander Rhatushnyak's earlier Hutter Prize entries; <code>phda9_preprocess.h</code>). The XML wrapper of each page (namespace, id, revision, timestamp, contributor) is moved out of the text into a separate header stream that is stored compactly, for example ids as differences from the previous id and timestamps as small numbers. HTML entities such as <code>&amp;amp;</code>, <code>&amp;quot;</code> and numeric <code>&amp;#...;</code> are turned into the characters they stand for, and the interlanguage links at the end of articles go to a third stream. The decompressor reverses each step exactly.</li>
<li><i>Word replacement</i> (a WRT-style dictionary transform, <code>dictionary.cpp</code>). A built-in list of 44,515 lowercase English words (<code>dictionary/english.dic</code>, 412 KB; upstream chose the order, and the first entries get the shortest codes) maps each word to a code of 1 to 3 bytes with the high bit set: the first 80 words get one byte (0x80 + index), the next 3,840 two bytes, the rest three bytes. Capitalisation becomes a flag byte before the code (0x40 for a capitalised word, 0x07 ... 0x06 around an all-caps run), and any literal byte that would clash with a code or flag is preceded by an escape byte 0x0C. Words not in the list stay as plain letters. Common words therefore become one or two symbols, so each model sees more text per symbol of context and word identity is explicit.</li>
</ul>
The result is a stream of {FULL_TOKENS:,} symbols that use only 205 distinct byte values (about 59% of enwik9's 10<sup>9</sup> bytes), so the transformer's vocabulary is 205.</li>
<li><b>Predict</b> each symbol from everything before it with the cmix predictor (Sec. 6.3). The symbol is coded as a sequence of binary decisions, each halving the range of remaining vocabulary indices (about 7.7 decisions per symbol), and every decision gets a probability.</li>
<li><b>Code</b> each decision with a binary arithmetic coder. The decompressor runs the identical predictor and reads the decisions back, so every model must give bit-identical outputs on both sides (hence the compiler flag <code>-mrecip=none</code>, which avoids CPU-dependent float instructions).</li>
<li><b>Package</b>: the compressed stream, the decompressor and its copy of the transformer weights form <code>archive9</code>; S = compressor size + archive9 size = {L:,} B.</li>
</ol>
<h3 id=sec-6-3>6.3 Inside the cmix predictor</h3>
<ul>
<li><b>Models (461 inputs).</b> A bracket model, the fxcm model (fx-cmix's large set of context models), direct, indirect and match models (what followed the last occurrence of the current context), a PPMd byte model, and the byte mixer, which carries the transformer's distribution. Each model outputs a probability for the next binary decision.</li>
<li><b>From a byte distribution to a decision.</b> PPMd and the transformer predict a full distribution over the 205 symbols. For the current decision, the byte model sums the probability of the symbols in the upper half of the remaining range and divides by the total over the range, then narrows the range once the decision is known.</li>
<li><b>Mixing.</b> Layer 1 has 23 gated linear mixers over the 461 stretched (logit) inputs; each picks its weight set by a different context (recent bytes, word, match length, line position and others) and learns online. Layer 2 is one mixer over the 23 outputs plus the fxcm and transformer inputs. An SSE stage (secondary estimation, a learned map from probability and a small context to a corrected probability) gives the final value. When the transformer's distribution makes the decision certain, its value is used directly.</li>
<li><b>The transformer's role.</b> It replaces the LSTM, which had 0.4M parameters, trained online and coded 1.23 nats per symbol on its own; the transformer codes 0.911. In the record's version, the PPMd distribution was the LSTM's input; it is now the transformer's second input (Sec. 6.4). How much of a transformer gain survives this mixing is what the replay in <a href="#sec-3-6">Sec. 3.6</a> measures.</li>
</ul>
<h3 id=sec-6-4>6.4 Inside the transformer</h3>
<ul>
<li><b>Inputs and outputs.</b> One symbol is one token (no tokenizer). At each position the model sees the token embedding and an embedding of PPMd's predicted distribution for the next symbol (the prior embedding), and outputs a distribution over the 205 symbols. Each article is a separate sequence that starts with empty context (pieces of at most 2<sup>17</sup> tokens), so the transformer does not see across articles; the cmix models do.</li>
<li><b>Layers</b> (<a href="#fig-1">Fig. 1</a>). 12 blocks with d_model 192. Nine blocks use Kimi Delta Attention (KDA), a linear-attention layer with a fixed-size recurrent state, so its cost per token does not grow with context; blocks 3, 7 and 11 use softmax attention over a sliding window of 1024 tokens with RoPE and query-key normalisation. Upstream found 75% linear layers gave lower loss than 20-100%, and a 512 window worse than 1024. Every block has a relu&sup2; MLP (192 to 768 to 192), which holds 60% of the parameters. Smaller pieces from modded-nanogpt: U-Net skip connections between early and late blocks, a per-block re-injection of the token embedding, embedding normalisation and a logit softcap of 15.</li>
<li><b>Training</b> (next-symbol cross-entropy on the whole stream, Muon optimizer, 8 RTX 5090 GPUs, 26 h): 320 epochs in bf16 without quantization (<code>training_recipes.train_6m</code>, giving models/6m.tch), then quantization-aware training in bf16 (<code>quantize</code>; 128 epochs in the recipe file, 256 in the writeup), then 16 epochs of QAT in fp32 at a small learning rate (<code>cooldown</code>, giving the shipped models/6m-q4-fp32.tch). The fp32 stage exists so the C++ port can be checked against a float32 reference.</li>
<li><b>Quantization</b> (a modified ParetoQ). Weights are 15-level integers (-7 to 7) with one bf16 scale per input channel; activations are 8-bit with one learned scale per site, so most matmuls run as int8 dot products. Embeddings and unembedding are quantized too. Upstream reports the quantized model's loss as 2.6% above bf16 (we measure 0.0288 nats/token, <a href="#tab-2">Table 2</a>).</li>
<li><b>Storage.</b> The integer codes are stored with an adaptive range coder at 3.79 bits per weight instead of 4 (the FX2TFWC2 file, 2,930,652 B) and decoded once at startup. Sizes of every part are in <a href="#tab-7">Table 7</a>.</li>
<li><b>Inference.</b> Hand-written AVX2 kernels (VPMADDUBSW does 32 int8 multiplies per instruction) for the matmuls and attention keep the transformer inside the time limit on one core. The transformer advances one token per symbol and its distribution is reused for all the binary decisions of that symbol.</li>
</ul>
<h3 id=sec-6-5>6.5 Architecture diagram and sizes</h3>
<figure id=fig-1>{arch_svg}
<figcaption><b>Fig. 1.</b> The shipped transformer (models/6m-q4-fp32.tch), drawn from its checkpoint by <code>scripts/arch_sizes.py</code>. Left: the data flow for one
byte (the model runs over each article as a sequence); grey blocks use KDA linear attention, orange blocks sliding-window softmax attention, and dashed blue
arcs are the U-Net skips. Right: every tensor of each block type with its shape, parameter count and storage format (blue int4, red fp32); every
block also has the same MLP. Totals: {arch['total']:,} parameters, {arch['int4']:,} of them int4.</figcaption></figure>
<table id=tab-7><caption><b>Table 7.</b> Parameter and byte budget of the shipped transformer by part. Stored bytes estimate each part at upstream's coding rates
(int4 at {arch_figure.INT4_BITS} bits per weight, fp32 at 4 B); the scales, names and coding overhead row is the remainder of the actual {arch['file']:,}-byte file.
Share of S counts both copies (compressor and self-extracting archive).</caption>
<tr><th>part</th><th>params</th><th>% of params</th><th>format</th><th>stored KB</th><th>% of S (2 copies)</th></tr>{t7}</table>

<details id=sec-a><summary>All from-scratch runs on data-5 (Table A1)</summary>
<table id=tab-a1><caption><b>Table A1.</b> Every early from-scratch run (64 epochs unless in the last block). <b>Data:</b> trained and scored on data-5 only (first 5%); net = data-5 differences scaled to the whole stream's token count. Diffs against base12 (shaded); code, weight
and net = change of S in MB at the contest's scale, negative = better (blue).</caption>
<tr><th>run</th><th>layout</th><th>params</th><th>CPU</th><th>nats/token</th><th>code</th><th>weight</th><th>net</th><th>M tok/s</th><th>min</th></tr>{ta1}</table>
</details>

<details id=sec-b><summary>Gated second pass fine-tunes (Table A2)</summary>
<table id=tab-a2><caption><b>Table A2.</b> Gated second pass fine-tunes, 4 epochs of QAT. <b>Data:</b> trained and scored on data-5 only. Diffs: against the shipped model ({d5['nats_per_token']:.4f}) and against the no-loop control.</caption>
<tr><th>loop layers</th><th>gate lr mult</th><th>extra params</th><th>nats/token</th><th>vs control</th><th>mean |g|</th></tr>{ta2}</table>
</details>

<details><summary>Computational cost</summary><ul>
<li>GPU: about {gpu_h:.0f} H100-hours ({gpu_h/8:.1f} node-hours) in total, all jobs on single H100s at P4: {len(R)} data-5 runs, {len(W)} whole-stream runs (16 epochs: {W['W16_base12_s0']['train_wall_s']/3600:.1f} h each for 12 layers at {W['W16_base12_s0']['tokens_per_s']/1e6:.2f}M tokens/s), {len(Q)} QAT runs (16 epochs: {Q['q02_e16']['train_wall_s']/3600:.1f} h at {Q['q02_e16']['tokens_per_s']/1e6:.2f}M tokens/s), {len(F)} fine-tunes and the scoring passes.</li>
<li>CPU: about {cpu_h:.0f} core-hours of cmix (the PPMd pass over enwik9, one invalid and one preempted replay), plus the two replays in progress (about 15-21 h each).</li></ul></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 01 (ilogs repo, research/hutter_prize/reports/01_runs_hutter.html): every number comes
from research/hutter_prize/results/*.jsonl; large files under /data20/chandan.singh/hutter ($R). All jobs: P4, one H100 per run.
1. Build: research/hutter_prize/scripts/setup.sh, build_fx2_cmix_T.sh (fx2-cmix-T @{UP_COMMIT}).
2. Data: scripts/make_training_data.sh (compressor --ppmd-only pass -> $R/train_data, about 8 h on one core);
   python scripts/make_prefix_data.py $R/train_data $R/data-5 29321929   (data-5, 9,286 articles).
3. Env: scripts/make_venv_fla061.sh.
4. Table 2: LIST=research/hutter_prize/sweeps/score01_whole.txt (and score01_d5, score01_whole_bf16, score02_gapsplit)
   sbatch scripts/ilhp01_score.sbatch (score_model.py; results/score.jsonl); C++ check: scripts/ilhp01_cpp_check.sbatch.
5. Tables 3 and A1: SWEEP=research/hutter_prize/sweeps/s06.txt DATA=$R/train_data WARM=1 sbatch --requeue scripts/ilhp02_sweep.sbatch
   (data-5 sweeps s01-s04 with DATA=$R/data-5; train_scratch.py; results/scratch.jsonl).
6. Table 4: SCRIPT=qat_train.py RUNS=qat RESULTS=qat SWEEP=research/hutter_prize/sweeps/q01.txt (then q02.txt) DATA=$R/train_data
   WARM=1 sbatch --requeue scripts/ilhp02_sweep.sbatch (results/qat.jsonl, scores in results/score.jsonl as qat_*).
7. Sec. 3.6: LIST=research/hutter_prize/sweeps/score01_whole_6m_probs.txt and score01_whole.txt with --save-probs, then
   PROBS=$R/probs/&lt;tag&gt;.f16 TAG=&lt;tag&gt; sbatch --requeue scripts/ilhp01_replay.sbatch (results/replay.jsonl).
8. Table 6: ilhp01_bench.sbatch, ilhp02_profile.sbatch (train_bench.py), ilhp02_qat_bench.sbatch (qat_bench.py); QAT check ilhp01_qat_check.sbatch.
9. Table A2: sbatch --export=ALL,GLR=400 scripts/ilhp01_loop_sweep.sbatch, and GLR=40 VARIANTS="0-11 9-11".
10. Fig. 1 and Table 7: cd $R/train/fx2-cmix-T and run scripts/arch_sizes.py with the fla061 venv (writes results/arch_6m_q4.json).
11. Sec. 5.3 weight statistics: in the same dir, run scripts/weight_stats_1.py ... weight_stats_4.py with the fla061 venv (CPU, prints the numbers quoted). Symmetries: PYTHONPATH=scripts/weight_sym, run s1_baseline.py, s2_exact.py, s3_alt.py, s4_rot.py. Exact rewrite row of Table 1: follow scripts/weight_sym/rewrite/README.md (rewrite.py, make in cpp_infer, run_infer.sh), numbers in results/rewrite.json.
12. Sec. 5.4 (2026-12-05 batch): Table 8 = sbatch scripts/ilhp01_conc_bench.sh; sweeps s08.txt, s_tok.txt (data from scripts/make_tok_data.py --k 48) via scripts/ilhp02_sweep.sbatch (PER_GPU=2 MPS=1 for the shared runs), q04.txt with SCRIPT=qat_train.py, score03.txt via scripts/ilhp01_score.sbatch after scripts/free_bytes.py; q03.txt for the level tests.
13. python3 research/hutter_prize/report_01.py
</pre></details>
</body></html>
"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(render())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "reports/make_index.py")], check=True)


if __name__ == "__main__":
    main()
