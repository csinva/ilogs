"""Render reports/00_overview.html: a short blog post on ilogs, from the high level (what it does, how it compares) down to
the details (what made it fast, how the GPU stays deterministic), with the algorithm reference in a collapsed appendix.
Every number in the text is read from the results that report 01 plots (data/benchmarks/long_bench_table.py loaders,
data/benchmarks/sec1_data.py); the version notes quoted in Table 2 and Sec. 4 are in ilogs/versions.py and report 01b.
Then rebuilds reports/index.html.
  .venv/bin/python -m ilogs.report_00
"""
import html, math, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "00_overview.html")
E = html.escape
R01 = "01_runs.html"
R01B = "01b_plan.html"
R02 = "02_finetune_qwen_log_compression.html"
HP = "../research/hutter_prize/reports/01_runs_hutter.html"
TUFA = "https://www.digit.in/features/general/tufazip-explained-the-transformer-that-squeezes-1gb-of-wikipedia-into-105mb.html"
LTCB = "https://cs.fit.edu/~mmahoney/compression/text.html"
sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def hours(s):
    if s < 120:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.0f} days"


def data():
    """Per-GB points on report 01's 1 MB benchmark (enwik8 slices and PairLogsLong sessions; ratio: geometric mean of the
    parts, times: mean of the parts' per-GB estimates on one H100 or 8 CPU cores) and the 10 KB per-input comparison."""
    os.chdir(ROOT)
    import long_bench_table as L
    import sec1_data as D
    P = L.PARTS
    pts = {}  # name -> dict(kind, part ratios, ratio, zip, unzip, ok)

    def add(name, kind, d):
        if all(p in d for p in P):
            pts[name] = dict(kind=kind, parts={p: d[p][0] for p in P}, ratio=gm([d[p][0] for p in P]),
                             zip=sum(d[p][1] for p in P) / len(P), unzip=sum(d[p][2] for p in P) / len(P), ok=all(d[p][3] for p in P))

    C = L.load_classical()
    for m in L.CLASSICAL:
        add(m, "classical", {p: (C[(p, m)]["ratio"], C[(p, m)]["zip_gb"], C[(p, m)]["unzip_gb"], C[(p, m)]["ok"]) for p in P if (p, m) in C})
    G = L.load_gpu(L.DEFAULT_GPU)
    v1 = {}
    for p in P:
        g = G.get((p, (8192, 0, L.DEFAULT_GPU)))
        if g:
            nb = sum(f["bytes"] for f in g["files"].values())
            v1[p] = (gm([f["ratio"] for f in g["files"].values()]), g["load_s"] + g["batch"]["zip_s"] / nb * 1e9,
                     g["load_s"] + g["batch"]["unzip_s"] / nb * 1e9, g["batch"]["roundtrip"])
    add("ilogs-gpu-v1", "v1", v1)
    gz = L.GZRES / "Qwen3-0.6B-Base_8192.json"
    if gz.exists():
        import json
        g = json.load(open(gz))
        add("gptzip loop", "gptzip", {p: (v["ratio"], v["zip_s_per_GB"], v["unzip_s_per_GB"], v["roundtrip"]) for p, v in g["parts"].items()})
    gb = {}
    for (kind, label), d in L.gb_points(L.load_v15()).items():
        if kind.startswith("v16") and len(d) == len(P):
            add(f"ilogs-gpu-{label.replace(' ', ', ')} segments", "gb", d)
            gb[label] = pts[f"ilogs-gpu-{label.replace(' ', ', ')} segments"]
    new = {k: v for k, v in pts.items() if v["kind"] == "gb" and v["ok"]}
    fast = min(new, key=lambda k: new[k]["unzip"])
    top = max(v["ratio"] for v in new.values())  # best ratio: the fastest point within 0.25% of the highest ratio
    best = min((k for k in new if new[k]["ratio"] >= top * 0.9975), key=lambda k: new[k]["unzip"])
    # 10 KB inputs (report 01 Sec. 2): best ilogs ratio over best classical ratio, per input
    R, small = D.rows(), {"agent sessions": [], "Loghub logs": []}
    for f in D.files():
        r, b = R[f], R[f]["bytes"]
        bc = max(b / r[m]["bytes"] for m in D.CLASSICAL if r.get(m))
        bi = max(b / r[m]["bytes"] for m in D.ILOGS if r.get(m))
        small["Loghub logs" if f.endswith(".log") else "agent sessions"].append(bi / bc)
    return dict(pts=pts, fast=fast, best=best, gb=gb, small={k: (gm(v), min(v), max(v), len(v)) for k, v in small.items() if v},
                P=P, PN=L.PART_NAME, tick=L.tick)


def fig_tradeoff(d):
    """Fig. 1: ratio against zip and unzip time per GB for the classical compressors, the plain gptzip loop, ilogs-gpu-v1
    and the two newest operating points."""
    from svg_scatter import scatter
    col = {"classical": "#257de0", "gptzip": "#8a8a8a", "v1": "#4fc36a", "gb": "#461668"}
    show = ["gzip -9", "zstd -19 --long", "xz -9e", "brotli -q11", "paq8px -8LT", "gptzip loop", "ilogs-gpu-v1", d["fast"], d["best"]]
    short = {d["fast"]: "ilogs, fastest", d["best"]: "ilogs, best ratio", "ilogs-gpu-v1": "v1 (stock model)", "gptzip loop": "gptzip loop"}
    pts = []
    for n in show:
        if n not in d["pts"]:
            continue
        x = d["pts"][n]
        tip = (f"{n}: ratio {x['ratio']:.2f} (" + ", ".join(f"{d['PN'][p]} {x['parts'][p]:.2f}" for p in d["P"]) +
               f"); zip {hours(x['zip'])}, unzip {hours(x['unzip'])} per GB")
        pts.append(dict(label=short.get(n, n), zip=x["zip"], unzip=x["unzip"], y=x["ratio"], color=col[x["kind"]], tip=tip))
    panels = [scatter([dict(p, x=p[k]) for p in pts], k.capitalize(), f"{k} time per GB (log scale)",
                      "compression ratio (higher is better)", d["tick"], 2) for k in ("zip", "unzip")]
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:16px;font-size:13px;color:var(--text-2)">'
                  f'<i style="width:10px;height:10px;border-radius:50%;background:{c};display:inline-block"></i>{k}</span>'
                  for k, c in (("classical compressors, 8 CPU cores", col["classical"]), ("gptzip&rsquo;s loop, Qwen3-0.6B-Base, one H100", col["gptzip"]),
                               ("ilogs-gpu-v1: stock Qwen3-0.6B-Base in vLLM, one H100", col["v1"]), ("ilogs today, one H100", col["gb"])))
    return (f'<div style="margin:.2rem 0">{leg}</div><div style="display:flex;gap:12px">' +
            "".join(f'<div style="flex:1 1 0;min-width:0">{p}</div>' for p in panels) + "</div>")


def tab_results(d):
    """Table 1: ratio per dataset and time per GB, with the multiple of paq8px -8LT (the strongest classical compressor)."""
    P, ref = d["P"], d["pts"].get("paq8px -8LT")
    rows = [("zstd -19 --long", "zstd"), ("paq8px -8LT", "paq8px -8LT (reference)"), ("gptzip loop", "gptzip&rsquo;s loop, Qwen3-0.6B-Base"),
            ("ilogs-gpu-v1", "ilogs-gpu-v1, stock model"), (d["best"], d["best"].replace("ilogs-gpu-", "ilogs ") + " (best ratio)"),
            (d["fast"], d["fast"].replace("ilogs-gpu-", "ilogs ") + " (fastest)")]
    o = ['<table id=tab-1 class=cmp><caption><b>Table 1.</b> Compression ratio (original / compressed bytes, geometric mean over the '
         f'inputs) on Wikipedia text (enwik8, 8 slices) and on agent logs (PairLogsLong, 6 coding-agent sessions), both cut to 1 MB, and the '
         'estimated wall time to zip and unzip 1 GB of such text. Classical compressors: one CPU job with 8 cores; LLM coders: one H100. '
         'In parentheses: the ratio as a multiple of paq8px -8LT, the shaded reference row. Every round trip restores the input byte '
         f'for byte. Data: <a href="{R01}#fig-2a">report 01, Fig. 2a</a>.</caption>'
         '<tr><th>method</th>' + "".join(f"<th>{d['PN'][p]}</th>" for p in P) + '<th>zip / GB</th><th>unzip / GB</th></tr>']
    for n, lab in rows:
        x = d["pts"].get(n)
        if not x:
            continue
        cells = "".join(f"<td>{x['parts'][p]:.2f}" + ("" if n == "paq8px -8LT" or not ref else
                        f' <span class="dd {"pos" if x["parts"][p] >= ref["parts"][p] else "neg"}">({x["parts"][p] / ref["parts"][p]:.2f}x)</span>') + "</td>" for p in P)
        o.append(f"<tr{' class=ref' if n == 'paq8px -8LT' else ''}><td>{lab}</td>{cells}<td>{hours(x['zip'])}</td><td>{hours(x['unzip'])}</td></tr>")
    return "".join(o) + "</table>"


OPT = [  # Table 2: the changes that saved the most time, largest first (sources: ilogs/versions.py, report 01b)
    ("A smaller model, trained once", "v6, v7; v11 to v16.8",
     "Prune Qwen3-0.6B-Base from 28 layers to 12-20, then fine-tune on agent logs and heal the prune by distillation. The pruned "
     "model is the largest single speed-up, and later healing brought the ratio back above the stock model&rsquo;s.",
     "unzip 1.8-2.1x faster than v5 (v6)", "at first -4% to -10% on logs, -15% on Wikipedia; recovered by healing"),
    ("Our own GPU engine instead of vLLM", "v8",
     "Triton kernels with fixed tiles, an FP8 KV cache, fused norms, and each unzip step captured as one CUDA graph. Starts in 2 s "
     "instead of vLLM&rsquo;s 40 s.", "unzip 1.58-2.24x faster than v7 (2.9x with drafts)", "under 0.1%"),
    ("Sliding-window attention", "v10; v16.4 to v16.8",
     "Most layers attend only to the last 256 tokens and two global layers to the last 2,048, so a decode step reads a small "
     "KV cache; the model is healed after each change.", "WINDOW", "WINDOW_R"),
    ("Shorter segments", "per version",
     "Each input is cut into independent segments decoded side by side; shorter segments mean more of them in flight per GPU step.",
     "SEG", "SEG_R"),
    ("No waiting on the CPU", "v3",
     "The CDF, the range decoder and the n-gram drafter run on the GPU, so no step waits for the host to learn the last token.",
     "unzip 1.29-1.42x faster than v2; zip 1.57-1.62x faster than v1", "none (same bytes)"),
    ("Speculative unzip", "v2; v9 onward",
     "Guess the next few tokens from earlier repeats in the already decoded text (n-gram drafts) and check them in the same "
     "forward. It pays on logs, which repeat, and with a few hundred long segments.", "up to 1.59x on logs at 8K segments (v2)",
     "none (same bytes)"),
]


def tab_opt(d):
    gb = d["gb"]
    sub = {}
    a, b = gb.get("v16.3 32K"), gb.get("v16.8 32K")
    if a and b:
        sub["WINDOW"] = f"unzip {a['unzip'] / b['unzip']:.2f}x faster (v16.3 to v16.8, 32K segments)"
        sub["WINDOW_R"] = f"{100 * (b['ratio'] / a['ratio'] - 1):+.1f}%"
    a, b = gb.get("v16.8 32K"), gb.get("v16.8 8K")
    if a and b:
        sub["SEG"] = f"unzip {a['unzip'] / b['unzip']:.2f}x faster (32K to 8K tokens, v16.8)"
        sub["SEG_R"] = f"{100 * (b['ratio'] / a['ratio'] - 1):+.1f}%"
    o = ['<table id=tab-2 class=text><caption><b>Table 2.</b> The changes that saved the most time, largest first. <i>Speed-up</i> and '
         '<i>ratio change</i>: measured against the previous version on the same GPU in the same job (sources: <code>ilogs/versions.py</code>, '
         f'<a href="{R01B}">report 01b</a>); the window and segment rows are computed from the per-GB runs of '
         f'<a href="{R01}#fig-2a">report 01, Fig. 2a</a>.</caption>'
         '<tr><th>change</th><th>version</th><th>what it does</th><th>speed-up</th><th>ratio change</th></tr>']
    for name, ver, what, sp, rc in OPT:
        o.append(f"<tr><td>{name}</td><td>{ver}</td><td>{what}</td><td>{sub.get(sp, sp)}</td><td>{sub.get(rc, rc)}</td></tr>")
    return "".join(o) + "</table>"


def fig_pipeline():
    """Inline SVG of the coding loop."""
    W, H = 760, 170
    box = [("tokenizer", "text to token ids", 8), ("LM forward", "1 token, KV cache", 158),
           ("softmax", "float32 pdf", 308), ("integer CDF", "total 2^30, min 2", 458),
           ("range coder", "32-bit, E1/E2/E3", 608)]
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="coding loop" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">',
         '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="var(--text-3)"/></marker></defs>']
    for i, (t, s, x) in enumerate(box):
        fill = "var(--callout)" if i in (1, 4) else "var(--surface-0)"
        o.append(f'<g><title>{E(t)}: {E(s)}</title><rect x="{x}" y="34" width="132" height="56" rx="6" fill="{fill}" '
                 f'stroke="var(--border)"/><text x="{x + 66}" y="57" text-anchor="middle" font-weight="600" '
                 f'fill="var(--text-1)">{E(t)}</text><text x="{x + 66}" y="76" text-anchor="middle" font-size="11" '
                 f'fill="var(--text-2)">{E(s)}</text></g>')
        if i:
            o.append(f'<line x1="{x - 17}" y1="62" x2="{x - 3}" y2="62" stroke="var(--text-3)" stroke-width="2" marker-end="url(#ar)"/>')
    o.append('<path d="M 674 90 L 674 124 L 224 124 L 224 92" fill="none" stroke="var(--accent)" stroke-width="2" marker-end="url(#ar)"/>'
             '<text x="455" y="140" text-anchor="middle" fill="var(--accent)">coded token t<tspan baseline-shift="sub" font-size="9">i</tspan> '
             'is the next input (one forward per token)</text>'
             '<text x="740" y="22" text-anchor="end" fill="var(--text-2)">bits out (encoder), token out (decoder)</text>'
             '<text x="74" y="22" text-anchor="middle" fill="var(--text-2)">encoder only</text></svg>')
    return "".join(o)


CHANGES = [
    ("sep", "Correctness and format"),
    ("Sliding context window", "<code>_batch.py: Context</code>",
     "When the cache holds <code>window</code> tokens, rebuild it from the last <code>keep</code>&minus;1 in one prefill, "
     "identically on both sides. gptzip crashed past the model context (1,024 tokens for GPT-2).", "default"),
    ("Self-describing container", "<code>codec.py: to_bytes</code>",
     "Token count, padding and settings travel in the bytes, so a file decodes on its own.", "default"),
    ("int8 engine selection", "<code>_inference.py</code>", "Picks <code>qnnpack</code> when torch selects none (Apple silicon).",
     "default"),
    ("sep", "Compression"),
    ("Model choice", "(any HF causal LM)",
     "The coder adds almost nothing over the model&rsquo;s cross-entropy, so the model sets the size; a long context matters most "
     "for logs (SmolLM2-135M: 8,192 tokens). On the GPU coder only Qwen3-0.6B and Qwen3-0.6B-Base round-trip, in bf16 or FP8 (integer quantization does not) "
     f'(<a href="{R01}#tab-2">report 01, Table 2</a>); the base model compresses 16% to 21% better (<a href="{R01}#sec-1-1">Sec. 1.1</a>).', "benchmarks: SmolLM2-135M (CPU), Qwen3-0.6B-Base in FP8 (GPU)"),
    ("Token match model (<code>match=True</code>)", "<code>_batch.py: MatchModel</code>",
     "Adds probability to the token that followed the last earlier repeat. Helps short-context models only.", "off"),
    ("Attention sinks (<code>sink=S</code>)", "<code>_batch.py: Context</code>",
     "Keep the first S tokens in every rebuilt window (StreamingLLM). Alone it leaves the ratio unchanged; it matters with the "
     f'cache shift (<a href="{R01}#sec-1-4">report 01, Sec. 1.4</a>).', "off"),
    ("sep", "Speed"),
    ("Induction lookup coding (<code>induction_lookup=K</code>)", "<code>induction_lookup.py</code>",
     "Guess up to K&minus;1 tokens from earlier repeats and check them in one forward.",
     "off"),
    ("Chunked zip (<code>chunk=C</code>)", "<code>parallel.py</code>",
     "Zip C tokens per forward; unzip re-runs each forward with guessed inputs. Replaced by the parallel-forward zip "
     f'(<a href="{R01}#sec-1-3">report 01, Sec. 1.3</a>).', "off"),
    ("Preallocated KV cache", "<code>_cache.py</code>", "In-place writes instead of <code>torch.cat</code> per forward; same bits.",
     "default"),
    ("Parallel-forward zip, CPU (<code>parallel_zip=True</code>)", "<code>prefill.py</code>, <code>invariant/</code>",
     "Zip scores each context window in one forward, unzip decodes token by token; fixed-order kernels make the two bitwise "
     "equal.", "off; on in every benchmark"),
    ("Parallel-forward zip, GPU", "<code>vllm_coder.py: VllmCoder</code>",
     "The same on one GPU with vLLM&rsquo;s batch-invariant mode: independent segments of up to 8,192 tokens, all zipped in one "
     "batch and unzipped in one batch.", "separate coder"),
    ("KV cache shift (<code>shift=True</code>)", "<code>_cache.py: PreallocLayer.shift</code>",
     "When the window fills, drop the oldest cache entries and rotate the kept keys back to their new positions instead of "
     "re-prefilling the kept tokens; rotary-position models only (not GPT-2). With 4 sink tokens kept, zip is 43% to 49% faster "
     "on 100 KB inputs for a ratio at most 0.3% lower; with no sink the ratio drops by about 30% "
     f'(<a href="{R01}#sec-1-7">report 01, Sec. 1.7</a>).', "off"),
    ("Multi-stream batching (<code>streams=N</code>)", "<code>codec.py</code>",
     "Code N segments in lockstep batches; each starts with no context, so logs get larger.", "off"),
]


def tab_changes():
    o = ['<div class=wide><table id=tab-3 class=text><caption><b>Table 3.</b> The early changes ilogs made to gptzip (CPU coder). <i>Where</i>: file '
         'under <code>ilogs/</code>. <i>Status</i>: <b>default</b> = on by default, <b>off</b> = an option of <code>ArithmeticCoder</code>, '
         'off by default. Nothing else aids compression by default: no dictionary, no text transform, no second compressor. '
         f'Sizes and zip / unzip times for each are in <a href="{R01}">report 01</a>.</caption>'
         '<tr><th>change</th><th>where</th><th>what it does</th><th>status</th></tr>']
    for r in CHANGES:
        o.append(f'<tr class=sep><td colspan=4>{r[1]}</td></tr>' if r[0] == "sep" else
                 f'<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>')
    return "".join(o) + "</table></div>"


def page():
    d = data()
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    P, pts = d["P"], d["pts"]
    F, B, V1, GZ = pts[d["fast"]], pts[d["best"]], pts.get("ilogs-gpu-v1"), pts.get("gptzip loop")
    pq, zs = pts.get("paq8px -8LT"), pts.get("zstd -19 --long")
    en, pl = P  # enwik8, pairlogs
    sa, sl = d["small"].get("agent sessions"), d["small"].get("Loghub logs")
    fname = d["fast"].replace("ilogs-gpu-", "ilogs ").replace(" segments", " segments")
    bname = d["best"].replace("ilogs-gpu-", "ilogs ")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ilogs: compressing agent logs with a language model</title><link rel=stylesheet href="theme.css"><style>
table.text td:nth-child(3){{min-width:30ch;max-width:58ch}} ol.steps li{{margin:.15rem 0}} p.post{{max-width:80ch}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>00. ilogs: compressing AI-agent logs with a language model</h1>
<p class=box><b>Summary.</b> ilogs compresses text losslessly by letting a small language model predict each next token and
coding the actual token with an arithmetic coder. It only runs the model (inference): the weights are fixed, and the only
thing fit to an archive is a small set of normalization gains. On one H100, the fastest version zips 1 GB in {hours(F['zip'])} and unzips it in {hours(F['unzip'])}, at a compression
ratio of {F['parts'][pl]:.1f} on coding-agent logs and {F['parts'][en]:.1f} on Wikipedia text. The strongest classical compressor,
paq8px, reaches {pq['parts'][pl]:.1f} and {pq['parts'][en]:.1f} and needs about {hours(pq['unzip'])} per GB each way; zstd reaches
{zs['parts'][pl]:.1f} and {zs['parts'][en]:.1f} in under a minute. Most of the speed came from a smaller model, our own GPU engine,
and sliding-window attention; the model runs in integer arithmetic, so a file zipped on an H100 unzips bit for bit on a laptop.
Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> store large volumes of AI-agent logs (coding-agent sessions, tool calls, system logs) in as few bytes as
possible, at a speed that is practical for 1 GB on one GPU.</li>
<li><b>Data:</b> 1 MB pieces of Wikipedia text (8 slices of <a href="https://mattmahoney.net/dc/textdata.html">enwik8</a>) and of
6 coding-agent sessions (PairLogsLong, from <a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a>), timed per GB;
the model was never trained on either.</li>
<li><b>Hardware:</b> one H100 80GB for every LLM number; one 8-core Intel Xeon Platinum 8468V CPU job for the classical compressors.</li>
<li><b>Details:</b> every run in <a href="{R01}">report 01</a>; the plan and the version history in <a href="{R01B}">report 01b</a>;
the model training in <a href="{R02}">report 02</a>.</li>
</ul>

<h2 id=sec-1>1. The idea</h2>
<p class=post>A language model turns text into a probability for each possible next token. An arithmetic coder can store a token
that had probability <i>p</i> in about log<sub>2</sub>(1/<i>p</i>) bits, so text the model finds predictable costs very few bits.
To unzip, the decoder runs the same model on the tokens it has already recovered, gets the same probabilities, and reads the next
token back out of the bits. The coder itself adds almost nothing: it emits 716 bits where the model&rsquo;s cross-entropy is 716.8 bits.
So the file size is set by the model, and the time by how fast the model runs.</p>
<p class=post><b>Inference only.</b> The model&rsquo;s weights are fixed and both sides already have them: a 0.6B-parameter
open model (<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>) that we pruned to 18 to 20 layers and
fine-tuned once, offline, on agent logs and web text (<a href="{R02}">report 02</a>; the test files are not in its training data).
The only thing fit to a file is a small set of 47K normalization gains per archive (about 2 min per GB, 33 to 66 KB in the
header). This is the main difference from the compressors that lead the Hutter Prize benchmark on Wikipedia
(<a href="{LTCB}">enwik9</a>): <a href="{TUFA}">tufazip</a>, for example, trains a 163M-parameter transformer on the file itself
while coding it and has the decoder repeat that training, so the model memorizes the data; that pays on one fixed file, but
decompressing 1 GB is reported to take about 7.5 days on two B200 GPUs. ilogs instead aims at many files, each coded with the same
fixed model (our side project on the Hutter Prize: <a href="{HP}">Hutter Prize report 01</a>).</p>

<h2 id=sec-2>2. Compression ratio against speed</h2>
<figure id=fig-1><figcaption>Fig. 1. Compression ratio against the estimated time to zip (left) and unzip (right) 1 GB, for the
classical compressors, gptzip&rsquo;s original coding loop, ilogs-gpu-v1 (the stock model in vLLM) and two operating points of today&rsquo;s ilogs:
the fastest ({E(fname)}) and the best ratio ({E(bname)}).</figcaption><div class=sub>y: ratio (original / compressed bytes), geometric mean of the Wikipedia
and agent-log ratios of <a href="#tab-1">Table 1</a>; x: mean of the two estimated times per GB, log scale (model load counted
once, plus the measured time per byte scaled to 10<sup>9</sup> bytes). Up and to the left is better. Hover a dot for its values.
Every other version is in <a href="{R01}#fig-2a">report 01, Fig. 2a</a>.</div>{fig_tradeoff(d)}</figure>
{tab_results(d)}
<p class=post>Three things stand out (<a href="#fig-1">Fig. 1</a>, <a href="#tab-1">Table 1</a>):</p>
<ul class=post>
<li><b>ilogs has the highest ratio of any method here</b>, {F['ratio']:.1f} to {B['ratio']:.1f} against {pq['ratio']:.1f} for paq8px
-8LT, and it is also faster than paq8px ({hours(F['unzip'])} against {hours(pq['unzip'])} to unzip 1 GB). The classical tools
that run in seconds stop at a ratio of {zs['ratio']:.1f} (zstd).</li>
<li><b>Logs compress far better than prose.</b> Agent sessions repeat the same commands, paths and tool output, so ilogs reaches
{F['parts'][pl]:.1f} to {B['parts'][pl]:.1f} on them against {F['parts'][en]:.1f} to {B['parts'][en]:.1f} on Wikipedia. On short
inputs, where a classical compressor has little earlier text to match against, ilogs&rsquo;s lead is largest on agent sessions:
on 10 KB pieces (early CPU and GPU coders) its best ratio is {sa[0]:.2f}x the best classical one on agent sessions (geometric mean of {sa[3]}; {sa[1]:.2f}x to
{sa[2]:.2f}x) against {sl[0]:.2f}x on Loghub system logs (<a href="{R01}#tab-5">report 01, Table 5</a>). At 1 MB, paq8px catches up
part of the way on logs, because its context models also find long repeats ({F['parts'][pl] / pq['parts'][pl]:.2f}x paq8px on logs,
{F['parts'][en] / pq['parts'][en]:.2f}x on Wikipedia).</li>
<li><b>The speed came from engineering, not from giving up ratio.</b> gptzip&rsquo;s loop, one model call per token,
needs {hours(GZ['zip'])} per GB each way; the stock model batched in vLLM (v1) needs {hours(V1['zip'])} and {hours(V1['unzip'])};
today&rsquo;s fastest version {hours(F['zip'])} and {hours(F['unzip'])}, {V1['unzip'] / F['unzip']:.1f}x faster to unzip than v1 at a
{100 * (F['ratio'] / V1['ratio'] - 1):+.0f}% ratio.</li>
</ul>

<h2 id=sec-3>3. What made it fast</h2>
<p class=post>Zip is the easy direction: the encoder knows every token, so it can score a whole segment in one forward pass, as in
training. Unzip cannot: each token must be decoded before the model can be asked about the next one, so unzip is one model step
per token. ilogs cuts every input into independent segments and decodes thousands of them side by side, so each GPU step advances
all of them by one token. What remains is making each step cheap and taking fewer of them (<a href="#tab-2">Table 2</a>).</p>
{tab_opt(d)}
<p class=post>One change went the other way on purpose: the integer model of <a href="#sec-4">Sec. 4</a> made unzip 1.11x to 1.19x
slower when it was introduced (v12), the price of files that decode on any device; later engine work won part of that back.</p>

<h2 id=sec-4>4. Making the GPU deterministic</h2>
<p class=post>The decoder must compute exactly the encoder&rsquo;s probabilities, to the last bit; one differing bit in one
probability and every later token comes out wrong. GPUs do not give that for free: a matrix product adds its terms in an order
that depends on the kernel the library picks, and that choice changes with the batch size and with whether the model scores many
tokens at once (zip) or one at a time (unzip). Floating-point addition is not associative, so the results differ in the last bits.
ilogs got to exact results in three steps:</p>
<ol class=steps>
<li><b>Batch-invariant vLLM (v1).</b> vLLM&rsquo;s batch-invariant mode fixes the reduction order of every kernel, so a token&rsquo;s
probabilities no longer depend on what else is in the batch. Scoring a whole prompt then equals decoding it token by token on all
512 of 512 positions tested, at the cost of decode steps 2.3x slower than stock vLLM
(<a href="{R01}#tab-8">report 01, Table 8</a>).</li>
<li><b>Fixed tiles in our own engine (v8).</b> Our Triton kernels use one fixed tile shape and one fixed attention order for every
batch, so zip, unzip and the check of speculative drafts compute the same bits: 0 of 2,404 rows differ
(<a href="{R01B}">report 01b</a>).</li>
<li><b>Integer arithmetic (v12 onward).</b> The model is converted to integers after quantization-aware training: int8 matrix
products with integer rescaling, int8 keys and values, attention with an integer polynomial for the exponential, and an integer
CDF for the coder. Integer sums are exact in any order, so the result no longer depends on the hardware at all: the CUDA engine
equals an int64 reference, and files zipped on the H100 unzip to identical tokens on a MacBook (CPU, MPS and Metal, 50 of 50 files).
The archive header holds the integer model&rsquo;s sha256, and every engine change must reproduce the same archive bytes.</li>
</ol>

<h2 id=sec-5>5. Next</h2>
<p class=post>The target is about 25 to 30 minutes to unzip 1 GB on one GPU, {F['unzip'] / 1800:.1f}x to {F['unzip'] / 1500:.1f}x faster than today, for a small loss in
ratio and with zip no slower. The plan, the levers we have and who owns each are in <a href="{R01B}">report 01b, Sec. 0</a>.</p>

<details class=more><summary>Appendix: how the coder works, and the early changes ilogs made to gptzip</summary>
<p>ilogs started from <a href="https://github.com/jxmorris12/gptzip">jxmorris12/gptzip</a> (commit <code>1c3a8e7</code>,
Apache-2.0). Its coding loop:</p>
<figure id=fig-2><figcaption>Fig. 2. One iteration per token; encoder and decoder run the same loop.</figcaption>
<div class=sub>Shaded: the step that costs time (the model forward) and the step that fixes the bit format (the range coder). Hover a
box for its detail.</div>{fig_pipeline()}</figure>
<ol class=steps>
<li><b>Model forward</b> on the previous token (BOS first) with the KV cache, then a softmax over the vocabulary.</li>
<li><b>Integer CDF</b> (<code>native/cdf.c</code>): scale the probabilities to a total of 2<sup>30</sup> counts, at least 2 per
token, so no token gets zero width.</li>
<li><b>Range coder</b> (<code>native/range.c</code>): 32-bit bounds with E1/E2/E3 renormalization. The encoder narrows the interval to
the token&rsquo;s slice; the decoder finds the slice that holds the code value, which gives the token.</li>
</ol>
<p>Every token keeps an interval of at least 2 integers and the bounds cannot overflow, so the coder is lossless; it emits 716 bits
for 716.8 bits of GPT-2 cross-entropy on 712 tokens and takes under 1% of run time. <a href="#tab-3">Table 3</a> lists the early
changes to this loop on CPU; the GPU coder and its versions are in <a href="{R01B}">report 01b</a>.</p>
{tab_changes()}
</details>

<details><summary>Computational cost</summary><p>None: this report runs nothing. It reads the results of report 01&rsquo;s runs
(costs in <a href="{R01}#cost">report 01, Computational cost</a>).</p></details>
<details><summary>Reproducibility</summary>
<p>Regenerate: <code>.venv/bin/python -m ilogs.report_00</code>.</p>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write reports/00_overview.html with a generator ilogs/report_00.py: a short blog post on ilogs that starts at the high level and then goes into detail. Sections: (1) the idea (language model + arithmetic coder; inference only, fixed weights, only per-archive norm gains fit at zip time; one sentence contrasting Hutter Prize compressors such as tufazip, which train a transformer on the file as they code and so memorize it, with days of decompression); (2) compression ratio against speed: a two-panel figure (ratio vs zip / unzip time per GB, log x) and a table (enwik8 and PairLogsLong ratios with the multiple of paq8px -8LT, zip and unzip per GB) for zstd, paq8px, gptzip's loop, ilogs-gpu-v1 and the fastest and best-ratio v16 GB-archive points, all read with the loaders of data/benchmarks/long_bench_table.py (load_classical, load_gpu, gb_points(load_v15()), results/gptzip_estimate), plus the 10 KB per-input multiples from data/benchmarks/sec1_data.py; say that logs reach a much higher ratio, that ilogs's lead is largest on agent sessions at 10 KB, and that at 1 MB paq8px narrows it on logs; (3) the changes that saved the most time, ranked (pruned fine-tuned model v6, own engine v8, sliding windows v16.3-v16.8 and 32K to 8K segments computed from the GB points, GPU-side CDF and range decoder v3, speculative unzip; the integer model's cost), quoting ilogs/versions.py; (4) GPU determinism: batch-invariant vLLM, fixed-tile engine, integer model exact across H100 and Mac; (5) next: 25-30 min unzip per GB (report 01b Sec. 0). Keep the gptzip coding loop and the table of early changes in a collapsed appendix. Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


def main():
    open(OUT, "w").write(page())
    print("wrote", OUT)
    from report_blocks import fix_links  # tables moved to report 01b: point links there
    fix_links()
    subprocess.run(["python3", os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
