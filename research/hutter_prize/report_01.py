#!/usr/bin/env python3
"""Generate research/hutter_prize/reports/01_fx2_cmix_t.html (never hand-edit the HTML): reproduction of the Hutter Prize record
fx2-cmix-T, checks of GPU scoring on data-5, training speed on one H100, and looped transformers trained from scratch.

Inputs (all in research/hutter_prize/results/ unless noted): scratch.jsonl (train_scratch.py runs, last line per run name wins),
eval.jsonl (eval_model.py), cpp_check.json (lphp01_cpp_check.sbatch, parsed), bench.jsonl (train_bench.py),
qat_bench.jsonl (qat_bench.py), profile_*.txt (torch.profiler); the fine-tune runs in
/data20/chandan.singh/hutter/runs/data-5/*/ (finetune.py) and the build in /data20/chandan.singh/hutter/build/fx2-cmix-T/run.
Reruns reports/make_index.py.   Run:  python3 research/hutter_prize/report_01.py
"""
import glob, hashlib, json, math, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root
RES = os.path.join(HERE, "results")
H = "/data20/chandan.singh/hutter"
OUT = os.path.join(HERE, "reports/01_fx2_cmix_t.html")
UP_COMMIT = "83f2603f3f7751da5f429fd32669807eb8510494"
REC = dict(S=100_424_672, archive=96_996_198, hours=37, writeup_loss=0.911)
FULL_TOKENS, FULL_ARTICLES, FULL_PRED = 586_459_020, 243_427, 586_215_331
LN2 = math.log(2)
CPU_LIMIT = 1.4

# Table 1 rows: (label, run names); a row with several runs shows the range
HEADLINE = [
    ("Share blocks to save weights (6x2, 6x2 interleaved, 4x3, 8x2)", ["u6x2", "u6x2i", "u4x3", "u8x2"]),
    ("Repeat the last 2 layers, no new weights", ["u12p2"]),
    ("Repeat the last 4 layers, no new weights", ["u12p4"]),
    ("Repeat the first or middle 4 layers", ["u12p4f", "u12p4m"]),
    ("Full second pass over all 12 layers", ["u12x2"]),
    ("Repeat the last 4 + rank-256 adapter per repeated pass", ["u12p4_a256"]),
    ("Rank-64 adapters on the plain 12 layers (no loop)", ["base12_a64"]),
    ("16 distinct layers (+1.93M params)", ["base16"]),
    ("Train 128 epochs instead of 64 (record's layout)", ["base12_e128"]),
]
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
}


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
    code = dn * FULL_PRED / LN2 / 8 / 1e6
    w = (r["params_total"] - b["params_total"]) / 1e6
    return dn, code, w, code + w


def cpu(r, b):
    """transformer CPU time relative to the record: matrix weights used per token (every layer evaluation)"""
    return r["matmul_weights_used_per_token"] / b["matmul_weights_used_per_token"]


def rng(vals, fmt):
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)} to {fmt.format(hi)}"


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
    for mj in sorted(glob.glob(f"{H}/runs/data-5/*/model.json")):
        m = json.load(open(mj))
        tr = jl(os.path.join(os.path.dirname(mj), "train.jsonl"))
        m["name"] = os.path.basename(os.path.dirname(mj))
        m["gate"] = tr[-1].get("gate_abs_mean") if tr else None
        out.append(m)
    return out


def same_math(r):
    d = r["rel_loss_diff"]
    return "yes" if abs(d) < 1e-4 else f"<b class=negb>no</b> (loss {100*d:+.1f}%)"


def render():
    R = {os.path.basename(r["out"]): r for r in jl(f"{RES}/scratch.jsonl")}
    R = {k: v for k, v in R.items() if not k.startswith("smoke")}
    b = R["base12"]
    ev = {r.get("tag"): r for r in jl(f"{RES}/eval.jsonl")}
    d5, full = ev["base-data5"], ev["base-full"]
    cpp = json.load(open(f"{RES}/cpp_check.json"))
    size, md5, parts = build_info()

    # ---- Table 1: headline
    t1 = ""
    for label, names in HEADLINE:
        rs = [R[n] for n in names if n in R]
        if not rs:
            continue
        ns = [net(r, b) for r in rs]
        cs = [cpu(r, b) for r in rs]
        over = ' <span class="dd neg">over limit</span>' if any(c > CPU_LIMIT + 1e-9 for c in cs) else ""
        lo, hi = min(n[3] for n in ns), max(n[3] for n in ns)
        s_txt = col(lo) if len(rs) == 1 else f"{col(lo)} to {col(hi)}"
        tr = [r["train_wall_s"] / 60 for r in rs if r.get("train_wall_s")]
        es = [r["eval_s"] for r in rs if r.get("eval_s")]
        t1 += (f"<tr><td>{label}</td><td class=r>{rng(cs, '{:.2f}x')}{over}</td>"
               f"<td class=r>{rng([n[0] for n in ns], '{:+.4f}')}</td><td class=r>{s_txt}</td>"
               f"<td class=r>{rng(tr, '{:.0f}') if tr else '&ndash;'}</td><td class=r>{rng(es, '{:.0f}') if es else '&ndash;'}</td></tr>")
    # contest thresholds: award = Z*(L-S)/L with L the record S, so a p% prize needs S to shrink by p% of L
    # (rules and record fetched from prize.hutter1.net into results/prize_rules.json)
    pr = json.load(open(f"{RES}/prize_rules.json"))
    L, Zp = pr["record"]["S"], pr["Z_eur"]
    t1 += f"<tr class=sep><td colspan=6>Contest thresholds against the record (S = {L:,} B): a p% prize needs S &le; (1 &minus; p) &times; record</td></tr>"
    t1 += "".join(f"<tr><td>{pct}% prize ({pct * Zp // 100:,} &euro;; S &le; {int(L * (1 - pct / 100)):,} B)</td><td></td><td></td>"
                  f"<td class=r><b>{-pct / 100 * L / 1e6:+.2f}</b></td><td></td><td></td></tr>" for pct in (1, 2, 3))

    # ---- Table 2: all runs
    def row(n, r, ref=False):
        dn, code, w, tot = net(r, b)
        cells = "<td></td>" * 3 if ref else f"<td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{col(tot)}</td>"
        return (f"<tr{' class=ref' if ref else ''}><td>{n}</td><td>{DESC.get(n, '')}</td><td class=r>{r['params_total']/1e6:.2f}M</td>"
                f"<td class=r>{cpu(r, b):.2f}x</td><td class=r>{r['nats_per_token']:.4f}{'' if ref else ' ' + dd(dn)}</td>{cells}"
                f"<td class=r>{r['tokens_per_s']/1e6:.2f}</td><td class=r>{r['train_wall_s']/60:.0f}</td></tr>")
    t2 = row("base12", b, ref=True)
    for title, names in GROUPS:
        t2 += f"<tr class=sep><td colspan=10>{title}</td></tr>" + "".join(row(n, R[n]) for n in names if n in R)
    t2 += "<tr class=sep><td colspan=10>Training length (record's layout)</td></tr>" + "".join(
        row(n, R[n]) for n in ["base12_e32", "base12_e128", "base12_e256"] if n in R)
    ep = {R[n]["epochs"]: R[n]["nats_per_token"] for n in ["base12_e32", "base12", "base12_e128", "base12_e256"] if n in R}

    # ---- Table 3: checks
    t3 = (f"<tr class=ref><td>writeup: whole stream (training loss)</td><td class=r>{FULL_PRED:,}</td><td class=r>{REC['writeup_loss']:.3f}</td></tr>"
          f"<tr><td>GPU, whole stream (eval_model.py)</td><td class=r>{full['predicted_tokens']:,}</td><td class=r>{full['nats_per_token']:.4f} {dd(full['nats_per_token'] - REC['writeup_loss'])}</td></tr>"
          f"<tr><td>GPU, data-5 (first 5%)</td><td class=r>{d5['predicted_tokens']:,}</td><td class=r>{d5['nats_per_token']:.4f} {dd(d5['nats_per_token'] - REC['writeup_loss'])}</td></tr>"
          f"<tr class=sep><td colspan=3>256 random data-5 articles: GPU parallel vs the compressor's own C++ inference</td></tr>"
          f"<tr><td>GPU parallel (packed micro batches)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['gpu_nats_per_token']:.6f}</td></tr>"
          f"<tr><td>C++ sequential, 1 core (test_e2e_opt)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['cpp_nats_per_token']:.6f} {dd(cpp['cpp_nats_per_token'] - cpp['gpu_nats_per_token'], '{:+.6f}')}</td></tr>")

    # ---- Table 4: speed
    B = {r.get("job"): r for r in jl(f"{RES}/bench.jsonl") if r.get("job")}
    up = [r for r in jl(f"{RES}/bench.jsonl") if r.get("job") == "2649888" and r["pack"] == 1][0]
    bf = [("upstream loop (fla 0.5.1)", up), ("pack 4 + batched Muon + 6 loader processes", B["2650639"]),
          ("+ fla 0.6.1", B["2650692"]), ("+ inductor autotuning", B["2650773"])]
    q = jl(f"{RES}/qat_bench.jsonl")

    def qn(v):
        s = ["checkpointing (upstream)" if not v["no_ckpt"] else "no checkpointing"]
        if v["compile"]:
            s.append("compile " + (v.get("backend") or "inductor") + (", quantizer eager" if v.get("quant_eager") else ""))
        if v["pack"] > 1:
            s.append(f"pack {v['pack']}")
        return ", ".join(s)
    t4 = "<tr class=sep><td colspan=4>bf16 training (train_6m recipe)</td></tr>"
    t4 += "".join(f"<tr{' class=ref' if i == 0 else ''}><td>{n}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if i == 0 else ' ' + dd(100*(r['tokens_per_s']/up['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td>"
                  f"<td class=r>{100*r['mfu']:.1f}</td><td>yes</td></tr>" for i, (n, r) in enumerate(bf))
    t4 += "<tr class=sep><td colspan=4>quantization-aware training (quantize recipe)</td></tr>"
    t4 += "".join(f"<tr{' class=ref' if r is q[0] else ''}><td>{qn(r['variant'])}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                  f"{'' if r is q[0] else ' ' + dd(100*(r['tokens_per_s']/q[0]['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td><td></td>"
                  f"<td>{same_math(r)}</td></tr>" for r in q)
    kern, cats = profile_breakdown(f"{RES}/profile_pack4_bm_proc6_fla061.txt")
    prof = ", ".join(f"{k} {100*v/kern:.0f}%" for k, v in cats.items())

    # ---- Table 5: gated fine-tune (unsuccessful)
    F = finetune_runs()
    ctrl = next((m for m in F if not m["loop_layers"]), None)
    c_n = ev[ctrl["name"]]["nats_per_token"]
    t5 = ""
    for m in sorted(F, key=lambda m: (len(m["loop_layers"]) > 0, m["gate_lr_mult"], -len(m["loop_layers"]))):
        e = ev.get(m["name"])
        if not e:
            continue
        L = m["loop_layers"]
        ln = "none (control)" if not L else f"{L[0]}-{L[-1]}"
        vs = "" if m is ctrl else dd(e["nats_per_token"] - c_n, "{:+.5f}")
        t5 += (f"<tr{' class=ref' if m is ctrl else ''}><td>{ln}</td><td class=r>{'' if not L else format(m['gate_lr_mult'], 'g')}</td>"
               f"<td class=r>{len(L)*192:,}</td><td class=r>{e['nats_per_token']:.4f} {dd(e['nats_per_token'] - d5['nats_per_token'])}</td>"
               f"<td class=r>{vs}</td><td class=r>{'' if m['gate'] is None else format(m['gate'], '.3f')}</td></tr>")
    ft_best = min(ev[m["name"]]["nats_per_token"] - c_n for m in F if m["loop_layers"] and m["name"] in ev)

    best = min((R[n] for n in ["u12p2", "u12p4", "u12p4_a64", "u12p4_a256"] if n in R), key=lambda r: net(r, b)[3])
    nb, n16, n128 = net(best, b), net(R["base16"], b), net(R["base12_e128"], b)
    gpu_h = (sum(r["train_wall_s"] + r["eval_s"] for r in R.values()) + sum(m["wall_s"] for m in F)) / 3600
    summary = (f"We rebuilt the Hutter Prize record fx2-cmix-T (S = {REC['S']:,} B) and confirmed its transformer on the GPU: "
               f"{full['nats_per_token']:.4f} nats/token on the whole stream (writeup 0.911), and {100*cpp['rel_delta']:+.3f}% from the "
               f"compressor's own C++ inference. Looped transformers trained from scratch on data-5 (first 5%) do not pay: the best one "
               f"within the CPU limit saves {-nb[3]:.2f} MB of S, while 16 distinct layers save {-n16[3]:.2f} MB and twice the training "
               f"saves {-n128[3]:.1f} MB. Training runs {bf[2][1]['tokens_per_s']/1e6:.2f}M tokens/s on one H100, "
               f"{bf[2][1]['tokens_per_s']/up['tokens_per_s']:.2f}x upstream. Generated {now()} ET.")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize 01: fx2-cmix-T reproduction and looped transformers</title><link rel=stylesheet href="../../../reports/theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.r{{text-align:right;font-variant-numeric:tabular-nums}} .posb{{color:var(--accent)}} .negb{{color:var(--bad)}}
ul{{margin:.3em 0 .6em}} li{{margin:.1em 0}} h2{{margin-top:1.1em}}</style>
<script>addEventListener('DOMContentLoaded',()=>{{const o=()=>{{const t=document.getElementById(location.hash.slice(1));
if(t){{let d=t.closest('details');while(d){{d.open=true;d=d.parentElement.closest('details');}}}}}};o();addEventListener('hashchange',o);}});</script>
</head><body>
<nav class=topnav><a href="../../../reports/index.html">&larr; All reports</a></nav>
<h1>01. Hutter Prize: fx2-cmix-T reproduced, faster training, looped transformers</h1>
<p class=box><b>Summary.</b> {summary}</p>

<table id=tab-1><caption><b>Table 1.</b> Changes to fx2-cmix-T's transformer, each trained from scratch on data-5 (64 epochs, bf16) and compared
with the record's 12-layer layout ({b['nats_per_token']:.4f} nats/token). <b>Change of S: negative = smaller S = better</b> (blue), converted to the
contest's scale (code bytes of the whole stream + 2 int4 copies of the weights). CPU = transformer time per token, limit about {CPU_LIMIT}x.
H100 train / H100 forward pass: GPU wall time for training (min) and for one forward pass over data-5 after training that computes the loss (s; no coding).
Neither is the contest's zip time: compressing enwik9 runs on one CPU core (about {REC['hours']} h for the record), and the CPU column gives
its change. The record&rsquo;s layout takes
{b['train_wall_s'] / 60:.0f} min / {b.get('eval_s', float('nan')):.0f} s. Last rows: the change of S that reaches each prize under the
<a href="http://prize.hutter1.net/hrules.htm">contest rules</a> (award = 500,000 &euro; &times; (record &minus; S) / record, minimum 1%).
Per-run numbers: <a href="#tab-2">Table 2</a>.</caption>
<tr><th>change</th><th>CPU</th><th>&Delta; nats/token</th><th>change of S (MB)</th><th>H100 train (min)</th><th>H100 forward pass, data-5 (s)</th></tr>{t1}</table>
<ul>
<li><b>Looping does not pay</b>: reusing blocks to save weights loses 3-7 MB; extra passes over the same blocks gain at most {-nb[3]:.2f} MB; for the same 1.33x CPU, new layers gain {-n16[3]:.2f} MB.</li>
<li><b>Adapters help on their own</b>: per-pass adapters give about the same gain with or without a loop, so the loop adds no capacity.</li>
<li><b>Training length is the largest lever</b> (32 / 64 / 128 / 256 epochs: {' / '.join(f'{v:.3f}' for k, v in sorted(ep.items()))} nats/token), but at 128 epochs data-5 is partly memorised (below the shipped model's {d5['nats_per_token']:.3f}); it needs checking on the whole stream.</li>
</ul>

<h2 id=sec-1>1. Setup</h2>
<ul>
<li><b>Contest</b>: S = compressor + self-extracting archive of enwik9; 1 CPU core, &lt;10 GB RAM, about 50 h, no GPU. Record fx2-cmix-T: S = {REC['S']:,} B, archive {REC['archive']:,} B, about {REC['hours']} h each way.</li>
<li><b>Model</b>: cmix (PPMd + about 460 models) with a 6M-parameter transformer (12 layers, d_model 192, KDA + sliding-window attention, PPMd prior embedding), int4 weights embedded in the binary (<a href="https://github.com/astOwOlfo/fx2-cmix-transformer-v1/tree/{UP_COMMIT}">upstream @ {UP_COMMIT[:8]}</a>).</li>
<li><b>Data</b>: the compressor's own token stream of enwik9 ({FULL_TOKENS:,} tokens, {FULL_ARTICLES:,} articles, 205 PPMd probabilities per token). data-5 = the first 9,286 articles (29.3M tokens). Training and scoring on the same data, as in the contest.</li>
<li><b>From-scratch runs</b> (<code>train_scratch.py</code>): record config with overrides, record schedule (Muon + AdamW, lr 5e-4) scaled to 64 epochs, 2<sup>20</sup> tokens per step, one H100 each. Loops use the config's weight sharing patterns; adapters are <code>pass_adapters.py</code> (rank-r MLP per evaluation, zero init).</li>
<li><b>Cost model</b>: code MB = &Delta;nats x {FULL_PRED:,} / ln 2 / 8 / 10<sup>6</sup>; weight MB = &Delta;params x 0.5 B x 2 copies; CPU = matrix weights used per token relative to the record (the transformer is about 75% of the record's 37 h, so about {CPU_LIMIT}x fits in 50 h).</li>
</ul>

<h2 id=sec-2>2. Reproduction and checks</h2>
<ul>
<li><b>Build</b>: <code>setup.sh</code> + <code>build_fx2_cmix_T.sh</code> (LLVM 17.0.6, UPX 3.96, upstream script unchanged): run/cmix {size:,} B ({parts['comp_tfweights']:,} B of int4 weights), md5 {md5[:12]}...; record compressor = S - archive = {REC['S'] - REC['archive']:,} B.</li>
<li><b>Not run</b>: a full encode + decode of enwik9 (about 57 h each on our Xeon 8468V, over the 24 h slurm limit).</li>
<li><b>Scoring</b>: the GPU scores the transformer in one parallel pass per packed micro batch; <a href="#tab-3">Table 3</a> shows it matches the writeup and the compressor's sequential C++ inference ({cpp['cpp_tokens_per_s']:,.0f} tokens/s on one core). Per-token differences (mean row L1 {cpp['mean_row_l1']:.3f}) are 8-bit rounding flips, documented upstream as loss-neutral.</li>
<li><b>data-5 is harder</b> than the whole stream ({d5['nats_per_token']:.4f} vs {full['nats_per_token']:.4f}): its first half scores 0.879, its second about 1.0.</li>
</ul>
<table id=tab-3><caption><b>Table 3.</b> Shipped transformer (int4 weights, 8-bit activations), nats per predicted token. Diffs against the writeup, or against the GPU for the C++ row.</caption>
<tr><th>scoring</th><th>predicted tokens</th><th>nats/token</th></tr>{t3}</table>

<h2 id=sec-3>3. Training speed on one H100</h2>
<ul>
<li><b>Changes</b> (all keep the math): 2-4 micro batches per forward, Muon's Newton-Schulz batched by shape (bit-identical), batches built in worker processes into pinned shared memory, fla 0.6.1 (<code>make_venv_fla061.sh</code>; data-5 score within 3e-5 nats/token).</li>
<li><b>Kernel time</b> (fla 0.6.1, pack 4): {prof}. The GPU is kernel-bound; MFU is low because d_model 192 makes every op memory-bound.</li>
<li><b>QAT</b>: without checkpointing 1.35x faster; torch.compile would give 4.8x but changes the loss (traced to the quantized linear layers, not fixed), so QAT runs eager.</li>
</ul>
<table id=tab-4><caption><b>Table 4.</b> Training throughput, M tokens/s, one H100, data-5 (diffs against the first row of each block). MFU counts 6 x matrix
parameters + softmax attention (with KDA's matmuls, base12 is at {100*b['mfu']:.1f}%). "Same math" = same loss as upstream on a fixed batch.</caption>
<tr><th>setup</th><th>M tokens/s</th><th>MFU %</th><th>same math</th></tr>{t4}</table>

<h2 id=sec-4>4. Next steps</h2>
<ul>
<li>Check the two levers on the whole stream: longer training of the record's model, and 14-16 distinct layers (multi-GPU, more than 4 node-hours).</li>
<li>Fix compiled QAT (4.8x on upstream's longest phase).</li>
<li>Port a deeper model to the C++ inference and measure its CPU time.</li>
</ul>

<details id=sec-a><summary>All from-scratch runs (Table 2)</summary>
<table id=tab-2><caption><b>Table 2.</b> Every from-scratch run on data-5 (64 epochs unless in the last block). Diffs against base12 (shaded); code, weight
and net = change of S in MB at the contest's scale, negative = better (blue).</caption>
<tr><th>run</th><th>layout</th><th>params</th><th>CPU</th><th>nats/token</th><th>code</th><th>weight</th><th>net</th><th>M tok/s</th><th>min</th></tr>{t2}</table>
</details>

<details class="more fail" id=sec-b><summary>Unsuccessful: gated second pass fine-tuned onto the shipped model (at most {ft_best:+.5f} nats/token vs the control; Table 5)</summary>
<ul><li>Shipped model + a second pass over chosen layers, x &larr; x + g (block(x) - x), g per channel and zero-initialised; 4 epochs of QAT fine-tuning on data-5, with a no-loop control.</li>
<li>The gates stay near 0, so a converged model does not learn to use the extra pass; from-scratch looping (<a href="#tab-1">Table 1</a>) replaced this.</li></ul>
<table id=tab-5><caption><b>Table 5.</b> Fine-tuned models scored on data-5. Diffs: against the shipped model ({d5['nats_per_token']:.4f}) and against the no-loop control.</caption>
<tr><th>loop layers</th><th>gate lr mult</th><th>extra params</th><th>nats/token</th><th>vs control</th><th>mean |g|</th></tr>{t5}</table>
</details>

<details><summary>Computational cost</summary><ul>
<li>Training: {len(R)} from-scratch runs and {len(F)} fine-tunes, {gpu_h:.1f} H100-hours ({gpu_h/8:.2f} node-hours), each on one H100 (P4); base12 trains at {b['tokens_per_s']/1e6:.2f}M tokens/s ({100*b['mfu']:.1f}% MFU with KDA matmuls), 64 epochs in {b['train_wall_s']/60:.0f} min.</li>
<li>Scoring: whole stream {full['seconds']/60:.0f} min on one H100 ({full['tokens_per_s']/1e3:.0f}k tokens/s); C++ check {cpp['cpp_seconds']:.0f} s on one core.</li>
<li>CPU: the PPMd pass over enwik9, about 8 h on one core. Speed and QAT benchmarks: under 2 H100-hours.</li></ul></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 01 (logpile, research/hutter_prize/reports/01_fx2_cmix_t.html).
1. research/hutter_prize/scripts/setup.sh, build_fx2_cmix_T.sh (fx2-cmix-T @{UP_COMMIT}; all large files under /data20/chandan.singh/hutter).
2. research/hutter_prize/scripts/make_training_data.sh (compressor --ppmd-only pass -> train_data/);
   python research/hutter_prize/scripts/make_prefix_data.py $R/train_data $R/data-5 29321929   (data-5, 9,286 articles).
3. Table 3: sbatch research/hutter_prize/scripts/lphp01_eval.sbatch (TAG=base-data5; DATA=$R/train_data TAG=base-full),
   sbatch research/hutter_prize/scripts/lphp01_cpp_check.sbatch (K=256; log parsed into research/hutter_prize/results/cpp_check.json).
4. Env for training: research/hutter_prize/scripts/make_venv_fla061.sh.
5. Tables 1-2: research/hutter_prize/scripts/lphp02_submit.sh research/hutter_prize/sweeps/s0N.txt for N = 1..4 (one 1-GPU job per line, train_scratch.py,
   results in research/hutter_prize/results/scratch.jsonl; quick look: research/hutter_prize/scripts/score_scratch.py --ref base12).
6. Table 4: lphp01_bench.sbatch, lphp02_profile.sbatch (train_bench.py), lphp02_qat_bench.sbatch (qat_bench.py), lphp02_qat_diag.sbatch.
7. Table 5: sbatch --export=ALL,GLR=400 research/hutter_prize/scripts/lphp01_loop_sweep.sbatch, and GLR=40 VARIANTS="0-11 9-11".
8. python3 research/hutter_prize/report_01.py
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
