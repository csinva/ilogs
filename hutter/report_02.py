#!/usr/bin/env python3
"""Generate reports/hutter_prize/02_looped.html (never hand-edit the HTML).

Inputs: hutter/results/scratch.jsonl (train_scratch.py runs, last line per run name wins), hutter/results/bench.jsonl
(train_bench.py), hutter/results/qat_bench.jsonl (qat_bench.py), hutter/results/profile_*.txt (torch.profiler tables),
hutter/results/eval.jsonl (shipped model on data-5 and on the whole stream). Reruns reports/make_index.py.
Run:  python3 hutter/report_02.py
"""
import html, json, math, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
OUT = os.path.join(ROOT, "reports/hutter_prize/02_looped.html")
FULL_PRED = 586_215_331
LN2 = math.log(2)
CPU_LIMIT = 1.4

GROUPS = [
    ("Weight sharing at the same or a little more compute", ["u6x2", "u6x2i", "u4x3", "u8x2"]),
    ("Extra loop compute, no new weights", ["u12p2", "u12p4", "u12p4m", "u12p4f", "u12x2"]),
    ("Per-pass adapters (and the same adapters without a loop)", ["u12p4_a64", "u12p4_a256", "u12x2_a64", "base12_a64"]),
    ("More distinct layers", ["base16"]),
]
DESC = {
    "base12": "12 blocks, 12 evaluations (the record's architecture)",
    "u6x2": "6 blocks, run twice in order (0-5, 0-5)",
    "u6x2i": "6 blocks, each run twice in a row (0,0,1,1,...)",
    "u4x3": "4 blocks, run 3 times",
    "u8x2": "8 blocks, run twice (16 evaluations)",
    "u12p2": "12 blocks, then blocks 10-11 again",
    "u12p4": "12 blocks, then blocks 8-11 again",
    "u12p4m": "blocks 0-7, 4-7 again, then 8-11",
    "u12p4f": "blocks 0-3, then all 12",
    "u12x2": "12 blocks, run twice (24 evaluations)",
    "u12p4_a64": "u12p4 + rank-64 adapter on each repeated evaluation",
    "u12p4_a256": "u12p4 + rank-256 adapters",
    "u12x2_a64": "u12x2 + rank-64 adapters on the 12 repeated evaluations",
    "base12_a64": "base12 + rank-64 adapter on every layer (no loop)",
    "base16": "16 distinct blocks",
}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                          env={**os.environ, "TZ": "America/New_York"}).stdout.strip()


def dd(x, fmt="{:+.4f}", good_low=True):
    cls = "pos" if (x < 0) == good_low and x != 0 else ("neg" if x != 0 else "")
    return f'<span class="dd {cls}">({fmt.format(x)})</span>'


def runs():
    out = {}
    for r in jl(f"{RES}/scratch.jsonl"):
        out[os.path.basename(r["out"])] = r
    return out


def net(r, b):
    dn = r["nats_per_token"] - b["nats_per_token"]
    code = dn * FULL_PRED / LN2 / 8 / 1e6
    w = (r["params_total"] - b["params_total"]) / 1e6  # 0.5 B per int4 parameter, two copies
    return dn, code, w, code + w


def cpu_cost(r, b):
    """transformer CPU time relative to the record: matrix weights used per token (every layer evaluation, adapters
    included) relative to base12's"""
    return r["matmul_weights_used_per_token"] / b["matmul_weights_used_per_token"]


def row(n, r, b, ref=False):
    dn, code, w, tot = net(r, b)
    cpu = cpu_cost(r, b)
    nats = f"{r['nats_per_token']:.4f}" + ("" if ref else " " + dd(dn))
    flag = "" if cpu <= CPU_LIMIT else ' <span class="dd neg">over</span>'
    cells = ("<td></td>" * 3) if ref else (f"<td class=r>{code:+.2f}</td><td class=r>{w:+.2f}</td><td class=r>{netcell(tot)}</td>")
    return (f"<tr{' class=ref' if ref else ''}><td>{n}</td><td>{DESC.get(n, '')}</td><td class=r>{r['params_total']/1e6:.2f}M</td>"
            f"<td class=r>{cpu:.2f}x{flag}</td><td class=r>{nats}</td>{cells}"
            f"<td class=r>{r['tokens_per_s']/1e6:.2f}</td><td class=r>{r['train_wall_s']/60:.0f}</td></tr>")


def netcell(tot):
    cls = "pos" if tot < 0 else "neg" if tot > 0 else ""
    return f'<b class="{cls}b">{tot:+.2f}</b>'


def fig1(R, b):
    pts = []
    for n, r in R.items():
        if r["epochs"] != 64 or n == "smoke_loop12x2":
            continue
        _, _, _, tot = net(r, b)
        pts.append((n, cpu_cost(r, b), tot))
    W, H, L, T, Rm, Bm = 720, 330, 60, 16, 80, 40
    xs = [0.95, 2.15]; ys = [min(p[2] for p in pts + [("", 0, 0)]) - 0.5, max(p[2] for p in pts) + 0.5]
    X = lambda v: L + (v - xs[0]) / (xs[1] - xs[0]) * (W - L - Rm)
    Y = lambda v: T + (ys[1] - v) / (ys[1] - ys[0]) * (H - T - Bm)
    g = []
    for t in range(math.ceil(ys[0]), math.floor(ys[1]) + 1):
        if t % 2:
            continue
        g.append(f'<line x1={L} x2={W-Rm} y1={Y(t):.1f} y2={Y(t):.1f} stroke="var(--grid)" stroke-width=1 />'
                 f'<text x={L-6} y={Y(t)+4:.1f} text-anchor=end font-size=11 fill="var(--text-2)">{t:+d}</text>')
    for t in [1.0, 1.17, 1.33, 1.5, 2.0]:
        g.append(f'<text x={X(t):.1f} y={H-Bm+16} text-anchor=middle font-size=11 fill="var(--text-2)">{t:g}x</text>')
    g.append(f'<line x1={X(CPU_LIMIT):.1f} x2={X(CPU_LIMIT):.1f} y1={T} y2={H-Bm} stroke="var(--bad)" stroke-dasharray="4 3" />'
             f'<text x={X(CPU_LIMIT)+4:.1f} y={T+10} font-size=11 fill="var(--bad)">CPU limit ~{CPU_LIMIT}x</text>')
    g.append(f'<line x1={L} x2={W-Rm} y1={Y(0):.1f} y2={Y(0):.1f} stroke="var(--text-3)" />')
    placed = []
    for n, x, y in sorted(pts, key=lambda p: (round(p[1], 2), -p[2])):
        ly = Y(y) + 4
        while any(abs(px - X(x)) < 60 and abs(py - ly) < 12 for px, py in placed):
            ly += 12
        placed.append((X(x), ly))
        col = "var(--accent)" if y < 0 else "var(--bad)"
        g.append(f'<g><title>{n}: {DESC.get(n, "")}; CPU {x:.2f}x, net {y:+.2f} MB</title>'
                 f'<circle cx={X(x):.1f} cy={Y(y):.1f} r=5 fill="{col}" />'
                 f'<text x={X(x)+7:.1f} y={ly:.1f} font-size=11 fill="var(--text)">{n}</text></g>')
    g.append(f'<text x={(L+W-Rm)/2:.0f} y={H-4} text-anchor=middle font-size=12 fill="var(--text-2)">transformer CPU time per token (matrix weights used, relative)</text>'
             f'<text x=14 y={(T+H-Bm)/2:.0f} transform="rotate(-90 14 {(T+H-Bm)/2:.0f})" text-anchor=middle font-size=12 fill="var(--text-2)">net change of S (MB)</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px">{"".join(g)}</svg>'


def profile_breakdown(path):
    cats = {"KDA linear attention (fla)": r"chunk_kda|chunk_gated_delta|recompute_w_u|l2norm|chunk_gla|kda",
            "matmuls": r"nvjet|gemm|cutlass|xmma|splitK",
            "causal conv1d": r"causal_conv1d",
            "softmax attention (flash-attn)": r"flash::|flash_fwd|flash_bwd",
            "elementwise / fused (inductor, aten)": r"triton_|elementwise|vectorized|reduce"}
    tot = {k: 0.0 for k in cats}; allk = 0.0; wall = None
    for line in open(path):
        if line.startswith("wall"):
            wall = float(line.split()[1]) / 2
        if line.startswith("CPU self time"):
            break
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) < 10 or parts[2] != "0.000us" or re.search(r"DistributedDataParallel|Compiled Region|ProfilerStep", parts[0]):
            continue
        t = parts[6]
        v = float(re.sub(r"[a-z]+$", "", t)) * (1e-3 if t.endswith("us") else 1.0 if t.endswith("ms") else 1e3)
        allk += v
        for k, rx in cats.items():
            if re.search(rx, parts[0]):
                tot[k] += v; break
    tot["other kernels"] = allk - sum(tot.values())
    return wall, allk / 2, {k: v / 2 for k, v in tot.items()}


def render():
    R = {k: v for k, v in runs().items() if not k.startswith("smoke")}
    b = R["base12"]
    ev = {r.get("tag"): r for r in jl(f"{RES}/eval.jsonl")}
    full = ev["base-full"]
    t1 = ""
    t1 += row("base12", b, b, ref=True)
    for title, names in GROUPS:
        names = [n for n in names if n in R]
        if not names:
            continue
        t1 += f"<tr class=sep><td colspan=10>{title}</td></tr>"
        for n in names:
            t1 += row(n, R[n], b)

    ep = sorted([R[n] for n in ["base12_e32", "base12", "base12_e128", "base12_e256"] if n in R], key=lambda r: r["epochs"])
    t2 = ""
    for r in ep:
        dn, code, _, _ = net(r, b)
        t2 += (f"<tr{' class=ref' if r is b else ''}><td class=r>{r['epochs']:g}</td><td class=r>{r['epochs']*29.32/1000:.2f}</td>"
               f"<td class=r>{r['nats_per_token']:.4f}{'' if r is b else ' ' + dd(dn)}</td><td class=r>{'' if r is b else f'{code:+.1f}'}</td>"
               f"<td class=r>{r['train_wall_s']/60:.0f}</td></tr>")
    sh = [(R.get("u6x2_e32"), R.get("base12_e32")), (R.get("u6x2"), b)]
    shtxt = ", ".join(f"{s['nats_per_token'] - r['nats_per_token']:+.3f} at {r['epochs']:g} epochs" for s, r in sh if s and r)

    bench = {r.get("job"): r for r in jl(f"{RES}/bench.jsonl") if r.get("job")}
    brows = [("upstream loop (fla 0.5.1)", [r for r in jl(f"{RES}/bench.jsonl") if r.get("job") == "2649888" and r["pack"] == 1][0]),
             ("pack 4, batched Muon, 6 loader processes (fla 0.5.1; report 01)", bench["2650639"]),
             ("+ fla 0.6.1 (KDA kernels)", bench["2650692"]),
             ("+ inductor max-autotune and coordinate-descent tuning", bench["2650773"])]
    b0 = brows[0][1]
    t3 = "".join(f"<tr{' class=ref' if i == 0 else ''}><td>{n}</td><td class=r>{r['step_s']:.3f}</td>"
                 f"<td class=r>{r['tokens_per_s']/1e6:.3f}{'' if i == 0 else ' ' + dd(100*(r['tokens_per_s']/b0['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td>"
                 f"<td class=r>{100*r['mfu']:.2f}</td></tr>" for i, (n, r) in enumerate(brows))
    wall, kern, cats = profile_breakdown(f"{RES}/profile_pack4_bm_proc6_fla061.txt")
    t3b = "".join(f"<tr><td>{k}</td><td class=r>{v:.0f}</td><td class=r>{100*v/kern:.0f}%</td></tr>" for k, v in cats.items())
    t3b += f"<tr class=mean><td>all listed kernels (top 45)</td><td class=r>{kern:.0f}</td><td class=r>100%</td></tr>"

    q = jl(f"{RES}/qat_bench.jsonl")
    def qname(v):
        s = ["checkpointing on (upstream)" if not v["no_ckpt"] else "no checkpointing"]
        if v["compile"]:
            s.append(f"torch.compile ({v.get('backend') or 'inductor'}{', quantizer eager' if v.get('quant_eager') else ''}, emulate_precision_casts)")
        if v["pack"] > 1:
            s.append(f"pack {v['pack']}")
        return ", ".join(s)
    q0 = q[0]
    t4 = "".join(f"<tr{' class=ref' if r is q0 else ''}><td>{qname(r['variant'])}</td><td class=r>{r['tokens_per_s']/1e6:.3f}"
                 f"{'' if r is q0 else ' ' + dd(100*(r['tokens_per_s']/q0['tokens_per_s']-1), '{:+.0f}%', good_low=False)}</td>"
                 f"<td class=r>{r['peak_mem_gib']:.0f}</td><td class=r>{100*r['rel_loss_diff']:+.3f}%</td>"
                 f"<td class=r>{100*r['rel_grad_diff']:+.1f}%</td><td>{'yes' if abs(r['rel_loss_diff']) < 1e-4 else '<b class=negb>no</b>'}</td></tr>" for r in q)

    best_loop = min((R[n] for n in ["u12p2", "u12p4", "u12p4m", "u12p4f", "u12p4_a64", "u12p4_a256"] if n in R),
                    key=lambda r: net(r, b)[3])
    bl = net(best_loop, b)
    b16 = net(R["base16"], b)
    e128 = net(R["base12_e128"], b)
    gpu_h = sum(r["train_wall_s"] + r["eval_s"] for r in R.values()) / 3600
    summary = (
        f"On data-5, {sum(1 for n in R if not n.startswith('smoke'))} from-scratch training runs of fx2-cmix-T's 6M-parameter transformer (64 epochs, the record's schedule "
        f"scaled down) compare looped variants with the record's architecture (base12, {b['nats_per_token']:.4f} nats/token). "
        f"Reusing blocks to save weights costs far more in loss than it saves in bytes (+3.0 to +7.3 MB of S at the contest's scale). "
        f"Running blocks again for extra compute helps little: the best looped model within the CPU limit, {best_loop['out'].split('/')[-1]}, "
        f"gains {bl[0]:+.4f} nats/token ({bl[3]:+.2f} MB), while 16 distinct layers at the same CPU cost gain {b16[0]:+.4f} "
        f"({b16[3]:+.2f} MB after paying for the weights). Training longer is the largest lever by far: 128 epochs instead of 64 gives "
        f"{e128[0]:+.3f} nats/token. Training speed: fla 0.6.1 raises bf16 training to {brows[2][1]['tokens_per_s']/1e6:.2f}M tokens/s "
        f"({brows[2][1]['tokens_per_s']/b0['tokens_per_s']:.2f}x upstream); QAT runs 1.35x faster without gradient checkpointing, while torch.compile "
        f"would give 4.8x but changes the QAT loss by 2.4% and is not used. Generated {now()} ET.")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize 02: looped transformers on data-5</title><link rel=stylesheet href="../theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.r{{text-align:right;font-variant-numeric:tabular-nums}} .posb{{color:var(--accent)}} .negb{{color:var(--bad)}}
:root{{--grid:#e5e5e5}} #tab-1 td:nth-child(2){{text-align:left}}</style></head><body>
<nav class=topnav><a href="../index.html">&larr; All reports</a> &middot; <a href="01_fx2_cmix_t.html">Hutter Prize 01</a></nav>
<h1>02. Looped transformers for fx2-cmix-T, from scratch on data-5</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal</b>: find a looped (weight-reusing) transformer that lowers S = compressor + archive for the Hutter Prize, within its rules (one CPU core, about 50 h, weights count in S).</li>
<li><b>Data</b>: data-5, the first 5% of fx2-cmix-T's token stream (9,286 articles, 29.3M tokens, report <a href="01_fx2_cmix_t.html">01</a>). Training and scoring are on the same data, as in the contest, where the model is trained on enwik9 itself.</li>
<li><b>Setup</b>: <code>hutter/scripts/train_scratch.py</code>: the record's model config (12 layers, d_model 192, KDA + sliding-window attention) with overrides, trained from scratch in bf16 with the record's optimizer and schedule (Muon + AdamW, lr 5e-4, multiplier 8 to 1 over the first 20%, then cosine to 0.025), 2<sup>20</sup> tokens per step, 64 epochs unless stated. Looping uses the config's own weight sharing patterns (each layer evaluation keeps its own residual and embedding scalars).</li>
<li><b>Metric</b>: cross entropy of the transformer on data-5 after training (nats/token). The cost model converts a change into bytes of S at the contest's scale: code = &Delta;nats x {FULL_PRED:,} tokens / ln 2 / 8; weights = &Delta;parameters x 0.5 B (int4) x 2 copies (compressor and archive); CPU time = matrix weights used per token (every layer evaluation) relative to the record, about 1.4x at most (the transformer is about 75% of the record's 37 h run, against a ~50 h limit).</li>
<li><b>Reference</b>: the shipped model scores {ev['base-data5']['nats_per_token']:.4f} on data-5 and {full['nats_per_token']:.4f} on the whole stream (writeup: 0.911).</li>
</ul>

<h2 id=sec-1>1. Looped architectures</h2>
<table id=tab-1><caption><b>Table 1.</b> From-scratch runs on data-5, 64 epochs, bf16, one H100 each. Diffs in nats/token are against base12 (shaded);
code, weight and net are the change of S in MB at the contest's scale (negative = smaller archive, blue); CPU = transformer time per token
relative to the record ("over" = above the ~1.4x limit); tok/s = training throughput, min = training minutes.</caption>
<tr><th>run</th><th>layers</th><th>params</th><th>CPU</th><th>nats/token</th><th>code MB</th><th>weight MB</th><th>net MB</th><th>M tok/s</th><th>min</th></tr>
{t1}</table>
<figure id=fig-1>{fig1(R, b)}<figcaption><b>Fig. 1.</b> Net change of S (MB, contest scale) against transformer CPU time for the runs of <a href="#tab-1">Table 1</a>;
below 0 is better than the record's architecture. Hover a point for its layout.</figcaption></figure>
<p>Three results. (1) Sharing blocks to save weights loses: halving the distinct blocks saves 2.9 MB of weights but costs about 7 MB of
code. (2) A second pass over the same blocks adds little: the full second pass (u12x2, 2x CPU) gains only
{net(R['u12x2'], b)[0]:+.4f} nats/token, and repeating early or middle layers hurts. (3) For the same 1.33x CPU, four new layers (base16) gain
{b16[0]:+.4f}, more than 10x the loop's gain, and stay ahead after paying {b16[2]:.2f} MB for their weights. (4) Giving each repeated pass its own parameters (<code>hutter/scripts/pass_adapters.py</code>: a rank-r
MLP next to each repeated evaluation, zero-initialised) helps a little: u12p4 with rank-256 adapters gains {net(R['u12p4_a256'], b)[0]:+.4f}
({net(R['u12p4_a256'], b)[3]:+.2f} MB), but the same rank-64 adapters on the plain 12-layer model (base12_a64, no loop) already gain
{net(R['base12_a64'], b)[0]:+.4f}, so the loop and the adapters add up rather than help each other. Within the CPU limit, no looped model
comes close to spending the same CPU time on distinct layers.</p>

<h2 id=sec-2>2. Training length</h2>
<table id=tab-2><caption><b>Table 2.</b> base12 trained for more epochs of data-5 (same schedule shape). Diffs and code MB against 64 epochs (shaded).</caption>
<tr><th>epochs</th><th>G tokens</th><th>nats/token</th><th>code MB</th><th>min</th></tr>{t2}</table>
<p>The loss keeps falling fast with training: 128 epochs give {e128[0]:+.3f} nats/token, 20x the best loop. At 128 epochs the model
({R['base12_e128']['nats_per_token']:.3f}) is already below the shipped model on data-5 ({ev['base-data5']['nats_per_token']:.3f}),
which was trained for 592 epochs on 20x more data: a 6M-parameter model can memorise much of 29M tokens. data-5 therefore makes capacity
look cheaper than it is for the whole stream, and the sharing penalty grows with training ({shtxt} for u6x2 against base12). Architecture
conclusions here are lower bounds on the cost of fewer parameters; gains from more training need checking on the whole stream.</p>

<h2 id=sec-3>3. Training speed and MFU</h2>
<table id=tab-3><caption><b>Table 3.</b> bf16 training throughput on one H100 (train_bench.py, train_6m recipe, data-5, 2<sup>20</sup> tokens per step).
MFU here counts 6 x matrix parameters + softmax attention per token (KDA's own matmuls not counted; with them, train_scratch.py reports
{100*b['mfu']:.1f}% for base12). Diffs against the upstream loop.</caption>
<tr><th>setup</th><th>s/step</th><th>M tokens/s</th><th>MFU %</th></tr>{t3}</table>
<table id=tab-4><caption><b>Table 4.</b> Where the GPU time goes with fla 0.6.1 (torch.profiler, 2 steps, pack 4; ms per step of
self CUDA time of the 45 longest kernels; wall time {1000*wall:.0f} ms per step, so these kernels alone keep the GPU busy {100*kern/1000/wall:.0f}% of the time).</caption>
<tr><th>kernel group</th><th>ms/step</th><th>share</th></tr>{t3b}</table>
<p>The model is small (d_model 192), so its matrix products have little arithmetic per byte and the KDA kernels dominate: the GPU is
already busy, and MFU is bounded by memory bandwidth, not by launches. fla 0.6.1 (the only change from upstream's environment:
<code>hutter/scripts/make_venv_fla061.sh</code>) gives +9% and scores the shipped model on data-5 to within 3e-5 nats/token of 0.5.1.
The CUDA backend of the causal conv1d (10% of the time) needs a build against CUDA 13 and was not tried.</p>
<table id=tab-5><caption><b>Table 5.</b> Quantization-aware training (quantize recipe, shipped weights) on one H100: tokens/s, peak memory (GiB), and
the change of the loss and gradient norm of one fixed micro batch against eager without checkpointing (gradients of identical eager runs
differ by about 0.4% from nondeterministic kernels).</caption>
<tr><th>variant</th><th>M tokens/s</th><th>GiB</th><th>&Delta; loss</th><th>&Delta; grad norm</th><th>same math</th></tr>{t4}</table>
<p>Upstream checkpoints activations to fit 32 GB GPUs; without it QAT runs 1.35x faster with pack 2. torch.compile would give 4.8x,
but the compiled QAT model computes a 2.4% higher loss and 3.4x larger gradients, even with emulate_precision_casts and with the
fake-quantization function kept outside the graph; aot_eager (no inductor) matches. Compiling one kind of module at a time
(<code>hutter/scripts/qat_compile_diag.py</code>) reproduces the whole offset with the quantized linear layers alone (+2.5%) and +0.9% with the
quantizer modules alone; rounding the bf16 scales through a bit-level view (<code>qat_compile_fix.py</code>) does not remove it. The cause is
still open, so QAT runs eager.</p>

<h2 id=sec-4>4. Next steps</h2>
<ul>
<li>Check the training-length gain on the whole stream: continue training the record's model longer (bf16 and QAT), which costs GPU time only. This needs multi-GPU runs on the 586M-token stream.</li>
<li>Find the inductor change that breaks compiled QAT; QAT is upstream's longest phase (256 epochs).</li>
<li>If more layers stay worth their weights on the whole stream, port the deeper model to the C++ inference and measure its CPU time.</li>
</ul>

<details><summary>Computational cost</summary>
<p>From-scratch runs: {len(R)} runs, {gpu_h:.1f} H100-hours of training and scoring ({gpu_h/8:.2f} node-hours), each on one H100 (P4); base12 trains
at {b['tokens_per_s']/1e6:.2f}M tokens/s ({100*b['mfu']:.1f}% MFU counting KDA matmuls), 64 epochs in {b['train_wall_s']/60:.0f} min. Speed benchmarks
and QAT benchmarks: under 2 H100-hours.</p></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 02 (logpile, reports/hutter_prize/02_looped.html).
Data: data-5 = /data20/chandan.singh/hutter/data-5 (report 01, hutter/scripts/make_prefix_data.py).
Env: hutter/scripts/make_venv_fla061.sh (upstream env + flash-linear-attention 0.6.1).
1. Table 1-2: hutter/sweeps/s01.txt ... s04.txt, one 1-GPU job per line: hutter/scripts/lphp02_submit.sh hutter/sweeps/s0N.txt
   (runs hutter/scripts/train_scratch.py from the upstream work dir; results appended to hutter/results/scratch.jsonl;
   score with hutter/scripts/score_scratch.py --ref base12).
2. Table 3-4: sbatch hutter/scripts/lphp02_profile.sbatch with TAG / ARGS / PY (train_bench.py --profile), results in
   hutter/results/bench.jsonl and hutter/results/profile_*.txt.
3. Table 5: sbatch hutter/scripts/lphp02_qat_bench.sbatch (qat_bench.py; VARIANTS selects variants).
4. python3 hutter/report_02.py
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
