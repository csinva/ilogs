"""Render reports/00_algorithm.html: the original gptzip algorithm, then every change logpile made to it, with the
measured effect of each. Reads only result JSON in data/benchmarks/results/ (written by data/benchmarks/speed.py,
vs_gzip.py and classical.py); then rebuilds reports/index.html.
  .venv/bin/python -m logpile.report_00
"""
import html, json, math, os, statistics as st, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "data", "benchmarks", "results")
OUT = os.path.join(ROOT, "reports", "00_algorithm.html")
FILES = ["Apache", "HDFS", "Linux", "OpenSSH", "README"]
SER = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 of the dataviz reference palette, fixed order
E = html.escape


def j(name):
    return json.load(open(os.path.join(RES, name)))


def short(f):
    return "README" if "README" in f else f.split("_")[0]


def rows(name):
    return {short(r["file"]): r for r in j(name)["rows"]}


def gmean(xs):
    return math.exp(st.mean(math.log(x) for x in xs))


def load():
    d = {"s2": rows("speed_gpt2_2k_v3.json"), "g8": rows("speed_gpt2_8k_v3.json"), "m8v2": rows("speed_smollm2_8k.json"),
         "m8": rows("speed_smollm2_8k_v3.json"), "gz": rows("vs_gzip.json"), "gm": rows("vs_gzip_gpt2_match.json"),
         "mm": rows("vs_gzip_smollm2_match.json"), "cl": {short(r["file"]): r for r in j("classical.json")}}
    for k in ("s2", "g8", "m8v2", "m8"):  # every timed result must have round-tripped
        assert all(v["roundtrip"] for r in d[k].values() for v in r.values() if isinstance(v, dict)), k
    return d


# ---------------------------------------------------------------- figures

def fig_pipeline():
    """Inline SVG of the original coding loop."""
    W, H = 760, 196
    box = [("tokenizer", "text to token ids", 8), ("LM forward", "1 token, KV cache", 158),
           ("softmax", "float32 pdf", 308), ("integer CDF", "total 2^30, min 2", 458),
           ("range coder", "32-bit, E1/E2/E3", 608)]
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="gptzip coding loop" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">',
         '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="var(--text-3)"/></marker></defs>']
    for i, (t, s, x) in enumerate(box):
        fill = "var(--callout)" if i in (1, 4) else "var(--surface-0)"
        o.append(f'<g><title>{E(t)}: {E(s)}</title><rect x="{x}" y="40" width="132" height="56" rx="6" fill="{fill}" '
                 f'stroke="var(--border)"/><text x="{x + 66}" y="63" text-anchor="middle" font-weight="600" '
                 f'fill="var(--text-1)">{E(t)}</text><text x="{x + 66}" y="82" text-anchor="middle" font-size="11" '
                 f'fill="var(--text-2)">{E(s)}</text></g>')
        if i:
            o.append(f'<line x1="{x - 17}" y1="68" x2="{x - 3}" y2="68" stroke="var(--text-3)" stroke-width="2" marker-end="url(#ar)"/>')
    # loop back: the coded token becomes the next input
    o.append('<path d="M 674 96 L 674 130 L 224 130 L 224 98" fill="none" stroke="var(--accent)" stroke-width="2" marker-end="url(#ar)"/>'
             '<text x="455" y="146" text-anchor="middle" fill="var(--accent)">coded token t<tspan baseline-shift="sub" font-size="9">i</tspan> '
             'is the next input (one forward per token)</text>'
             '<text x="740" y="28" text-anchor="end" fill="var(--text-2)">bits out (encoder), token out (decoder)</text>'
             '<text x="74" y="28" text-anchor="middle" fill="var(--text-2)">encoder only</text>'
             '<text x="380" y="180" text-anchor="middle" fill="var(--text-3)" font-size="11">output: arithmetic-code bytes; '
             'token count and padding bits are kept outside the bytes</text></svg>')
    return "".join(o)


def fig_speed(d):
    """Grouped horizontal bars: SmolLM2 8 KB zip time per file, sequential vs speculative v2 vs v3."""
    ser = [("sequential", lambda f: d["m8"][f]["logpile sequential"]["enc_s"]),
           ("speculative v2", lambda f: d["m8v2"][f]["logpile speculative K=16"]["enc_s"]),
           ("speculative v3", lambda f: d["m8"][f]["logpile speculative K=16"]["enc_s"])]
    W, L, R, T, bh, gap = 720, 70, 70, 10, 11, 2
    gh = 3 * (bh + gap) + 12
    H = T + gh * len(FILES) + 34
    xmax = 70.0
    X = lambda v: L + v / xmax * (W - L - R)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Zip time per file" '
         f'style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for t in range(0, 71, 10):
        o.append(f'<line x1="{X(t):.1f}" y1="{T}" x2="{X(t):.1f}" y2="{H - 30}" stroke="var(--track)"/>'
                 f'<text x="{X(t):.1f}" y="{H - 16}" text-anchor="middle" fill="var(--text-3)">{t}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 2}" text-anchor="middle" fill="var(--text-2)">zip (encode) time, seconds</text>')
    for gi, f in enumerate(FILES):
        y0 = T + gi * gh
        o.append(f'<text x="{L - 8}" y="{y0 + 1.5 * (bh + gap) + 4}" text-anchor="end" fill="var(--text-2)">{f}</text>')
        seq = ser[0][1](f)
        for si, (name, get) in enumerate(ser):
            v, y = get(f), y0 + si * (bh + gap)
            tip = f"{f}, {name}: {v:.1f} s" + ("" if si == 0 else f" ({seq / v:.1f}x faster than sequential)")
            o.append(f'<g><title>{E(tip)}</title><rect x="{L}" y="{y - 2}" width="{W - L - R}" height="{bh + 3}" fill="transparent"/>'
                     f'<rect x="{L}" y="{y}" width="{max(2, X(v) - L):.1f}" height="{bh}" rx="2" fill="{SER[si]}"/></g>')
            if si == 2:
                o.append(f'<text x="{X(v) + 5:.1f}" y="{y + bh - 1}" fill="var(--text-2)" font-size="11">{seq / v:.1f}x</text>')
    o.append("</svg>")
    leg = "".join(f'<span class=legend><i style="background:{c}"></i>{n}</span> &nbsp;' for c, (n, _) in zip(SER, ser))
    return f'<div style="margin:.2rem 0 .3rem">{leg}</div>' + "".join(o)


# ---------------------------------------------------------------- tables

def tab_changes():
    R = [
        ("sep", "Kept from gptzip unchanged"),
        ("Integer CDF + 32-bit range coder (C)", "<code>native/cdf.c</code>, <code>native/range.c</code>",
         "Already near the ideal code length (716 bits emitted for 716.8 bits of GPT-2 cross-entropy) and under 1% of run time.",
         "kept"),
        ("Determinism contract", "<code>_inference.py</code>, <code>codec.py</code>",
         "Inference profile strings, autocast off, fixed batch compaction; the premise every later change relies on.", "kept"),
        ("sep", "Correctness and format"),
        ("Sliding context window", "<code>_batch.py: Context</code>",
         "Inputs over the model context (1,024 tokens for GPT-2, about 2.8 KB of log) crashed with IndexError. Now every length works; inputs that fit are coded bit-identically.",
         "default"),
        ("Self-describing container (<code>compress</code> / <code>decompress</code>)", "<code>codec.py: to_bytes</code>",
         "Token count, padding, window, keep, flags and stream lengths travel in the bytes (varints), so sizes are complete. Costs 14 bytes on a 2 KB file.",
         "default"),
        ("int8 engine selection", "<code>_inference.py</code>",
         "Picks <code>qnnpack</code> when torch ships with no quantized engine selected (Apple silicon), which fixed the one failing upstream test.", "default"),
        ("Tests", "<code>tests/</code>",
         "Window rebuild round trips, unchanged format for short inputs, container round trips and corruption checks, match model, GPT-2 beyond its context, speculative coding with a non-causal model. 106 tests pass; 10 more need local Qwen weights.",
         "&mdash;"),
        ("sep", "Compression"),
        ("Model choice: SmolLM2-135M", "(any HF causal LM)",
         "8,192-token context. 20% to 67% smaller than GPT-2 on every file (<a href=\"#tab-5\">Table 5</a>).", "recommended"),
        ("Token match model (<code>match=True</code>)", "<code>_batch.py: MatchModel</code>",
         "Recovers long-range repeats for GPT-2 (Apache 528 to 287 bytes) but hurts SmolLM2 (171 to 263 bytes): the additive boost ignores how sure the LM already is.",
         "off"),
        ("sep", "Speed (all provably lossless)"),
        ("Multi-stream batching (<code>streams=N</code>)", "<code>codec.py: compress_tokens</code>",
         "16 streams zip 4x to 10x faster (rough timings) but 1.6x to 3.0x larger, since every stream starts with no context.",
         "off"),
        ("Self-drafted speculative coding (<code>speculate=K</code>)", "<code>speculative.py</code>",
         "Both sides guess up to K-1 tokens from earlier text and verify them in one forward. Up to 3.8x faster than gptzip on 2 KB; size within 2 bytes.",
         "default K=16"),
        ("Draft gate that reopens (v3)", "<code>speculative.py: Drafter</code>",
         "The v2 gate could close for good (SmolLM2 HDFS: 4,312 forwards for 4,951 tokens). Probing every 8th chance and halving counts every 64 tries: HDFS 62.9 to 38.4 s.",
         "default"),
        ("Preallocated KV cache", "<code>_cache.py</code>",
         "In-place writes instead of <code>torch.cat</code> per forward: 12% to 17% faster per forward, logits bitwise identical.",
         "default"),
    ]
    o = ['<div class=wide><table id=tab-1 class=text><caption><b>Table 1.</b> Every change logpile made to gptzip, grouped by '
         'purpose. <i>Where</i>: file under <code>logpile/</code>. <i>Status</i>: <b>default</b> = on in '
         '<code>ArithmeticCoder</code> defaults or the recommended setup, <b>off</b> = available but not recommended, '
         '<b>kept</b> = unchanged from gptzip. Numbers come from <a href="#tab-2">Tables 2</a>-<a href="#tab-6">6</a>.</caption>'
         '<tr><th>change</th><th>where</th><th>why and effect</th><th>status</th></tr>']
    for r in R:
        if r[0] == "sep":
            o.append(f'<tr class=sep><td colspan=4>{r[1]}</td></tr>')
        else:
            o.append(f'<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>')
    return "".join(o) + "</table></div>"


def tab_short(d):
    """2 KB, GPT-2: gptzip (orig) vs logpile sequential vs speculative; size, zip and unzip time."""
    C = [("gptzip (orig)", "gptzip (orig)"), ("logpile sequential", "logpile sequential"), ("logpile speculative K=16", "logpile K=16")]
    o = ['<div class=wide><table id=tab-4><caption><b>Table 4.</b> gptzip against logpile where gptzip still runs: the first '
         '2,000 bytes of each file (under GPT-2&rsquo;s 1,024-token limit), GPT-2, Apple silicon Mac CPU, 4 torch threads, '
         'all methods in one process with the model loaded once (load excluded), one run each, all round-trip verified. Size in bytes; zip and unzip wall time in '
         'seconds. logpile is 14 bytes larger because its container stores the token count, padding and settings that '
         'gptzip keeps outside its bytes. <i>speedup</i>: gptzip zip time divided by logpile K=16 zip time. Mean row: mean '
         'bytes and seconds, geometric mean of speedups.</caption>'
         '<tr><th rowspan=2>file</th><th rowspan=2>tokens</th>'
         + "".join(f'<th colspan=3 style="text-align:center">{n}</th>' for _, n in C) +
         '<th rowspan=2>speedup</th></tr><tr>' + "<th>bytes</th><th>zip s</th><th>unzip s</th>" * 3 + '</tr>']
    acc = {k: [] for k in ("tok", "sp")}
    cols = [[] for _ in range(9)]
    for f in FILES:
        r = d["s2"][f]
        cells = []
        for i, (k, _) in enumerate(C):
            v = r[k]
            for jx, x in enumerate((v["size"], v["enc_s"], v["dec_s"])):
                cols[3 * i + jx].append(x)
            cells += [f'{v["size"]}', f'{v["enc_s"]:.2f}', f'{v["dec_s"]:.2f}']
        sp = r["gptzip (orig)"]["enc_s"] / r["logpile speculative K=16"]["enc_s"]
        acc["tok"].append(r["tokens"]); acc["sp"].append(sp)
        o.append(f'<tr><td>{f}</td><td>{r["tokens"]}</td>' + "".join(f"<td>{c}</td>" for c in cells) + f'<td>{sp:.1f}x</td></tr>')
    o.append(f'<tr class=mean><td>mean</td><td>{st.mean(acc["tok"]):.0f}</td>'
             + "".join(f"<td>{st.mean(c):.0f}</td>" if i % 3 == 0 else f"<td>{st.mean(c):.2f}</td>" for i, c in enumerate(cols))
             + f'<td>{gmean(acc["sp"]):.1f}x</td></tr>')
    return "".join(o) + "</table></div>"


def tab_size(d):
    o = ['<div class=wide><table id=tab-5><caption><b>Table 5.</b> Compressed size in bytes (lower is better) of the first 8,000 '
         'bytes of each file, which gptzip cannot code (it crashes past 1,024 tokens). <i>gzip -9</i> and <i>paq8px -8LT</i> '
         '(the strongest classical compressor measured) are references. LM columns are complete logpile '
         '<code>compress()</code> outputs, round-trip verified, sequential coding (speculative coding gives the same sizes within 2 '
         'bytes). In parentheses: change against GPT-2 without the match model, the closest to gptzip&rsquo;s setting (blue: '
         'larger, red: smaller, so red is better here). <i>gain</i>: paq8px -8LT bytes divided by SmolLM2 bytes. Mean row: mean '
         'bytes and geometric mean gain.</caption>'
         '<tr><th>file</th><th>gzip -9</th><th>paq8px -8LT</th><th>GPT-2</th><th>GPT-2 + match</th><th>SmolLM2</th>'
         '<th>SmolLM2 + match</th><th>gain</th></tr>']
    cols = [[] for _ in range(6)]
    gains = []

    def dd(x, ref):
        p = 100 * (x / ref - 1)
        return f' <span class="dd {"pos" if p > 0 else "neg"}">({p:+.0f}%)</span>'
    for f in FILES:
        g = d["g8"][f]["logpile sequential"]["size"]
        vals = [d["cl"][f]["gzip -9"], d["cl"][f]["paq8px -8LT"], g, d["gm"][f]["lm_s1"],
                d["m8"][f]["logpile sequential"]["size"], d["mm"][f]["lm_s1"]]
        for c, v in zip(cols, vals):
            c.append(v)
        gain = vals[1] / vals[4]
        gains.append(gain)
        best = min(vals[2:])
        cells = [f"{vals[0]}", f"{vals[1]}", f"{g}"] + [f"{v}{dd(v, g)}" for v in vals[3:]]
        cells = [f"<b>{c}</b>" if i >= 2 and vals[i] == best else c for i, c in enumerate(cells)]
        o.append(f'<tr><td>{f}</td>' + "".join(f"<td>{c}</td>" for c in cells) + f'<td>{gain:.2f}x</td></tr>')
    o.append('<tr class=mean><td>mean</td>' + "".join(f"<td>{st.mean(c):.0f}</td>" for c in cols)
             + f'<td>{gmean(gains):.2f}x</td></tr>')
    return "".join(o) + "</table></div>"


def tab_time(d):
    o = ['<div class=wide><table id=tab-6><caption><b>Table 6.</b> Zip and unzip wall time in seconds for the 8 KB inputs of '
         '<a href="#tab-5">Table 5</a>, SmolLM2-135M, Apple silicon Mac CPU, 4 torch threads, model load excluded, one run each, all round-trip '
         'verified, sizes identical across the three methods. <i>sequential</i> is gptzip&rsquo;s one-forward-per-token loop '
         '(with logpile&rsquo;s window and cache); <i>v2</i> and <i>v3</i> are speculative coding with K=16 before and after '
         'the reopening gate and preallocated cache. Sequential and v3 are from the same run; v2 from an earlier run. '
         '<i>speedup</i>: sequential zip time divided by v3 zip time. Mean row: mean seconds, geometric mean speedup.</caption>'
         '<tr><th rowspan=2>file</th><th colspan=2 style="text-align:center">sequential</th><th colspan=2 style="text-align:center">'
         'speculative v2</th><th colspan=2 style="text-align:center">speculative v3</th><th rowspan=2>speedup</th></tr>'
         '<tr><th>zip</th><th>unzip</th><th>zip</th><th>unzip</th><th>zip</th><th>unzip</th></tr>']
    cols = [[] for _ in range(6)]
    sps = []
    for f in FILES:
        s, v2, v3 = d["m8"][f]["logpile sequential"], d["m8v2"][f]["logpile speculative K=16"], d["m8"][f]["logpile speculative K=16"]
        vals = [s["enc_s"], s["dec_s"], v2["enc_s"], v2["dec_s"], v3["enc_s"], v3["dec_s"]]
        for c, v in zip(cols, vals):
            c.append(v)
        sp = s["enc_s"] / v3["enc_s"]
        sps.append(sp)
        o.append(f'<tr><td>{f}</td>' + "".join(f"<td>{v:.1f}</td>" for v in vals) + f'<td>{sp:.1f}x</td></tr>')
    o.append('<tr class=mean><td>mean</td>' + "".join(f"<td>{st.mean(c):.1f}</td>" for c in cols) + f'<td>{gmean(sps):.1f}x</td></tr>')
    return "".join(o) + "</table></div>"


def tab_streams(d):
    o = ['<div class=wide><table id=tab-3><caption><b>Table 3.</b> Multi-stream batching, GPT-2, 8 KB inputs: bytes and zip time '
         'in seconds for 1, 4 and 16 streams (Apple silicon Mac CPU; timings are rough, the CPU was shared for some runs). In '
         'parentheses: size change against 1 stream.</caption><tr><th>file</th><th>1 stream</th><th>4 streams</th><th>16 streams</th></tr>']
    for f in FILES:
        r = d["gz"][f]
        b = r["lm_s1"]
        cell = lambda k: (f'{r[k]} B, {r[k + "_enc_s"]:.0f} s' + ("" if k == "lm_s1" else  # noqa: E731
                          f' <span class="dd pos">(+{100 * (r[k] / b - 1):.0f}%)</span>'))
        o.append(f'<tr><td>{f}</td><td>{cell("lm_s1")}</td><td>{cell("lm_s4")}</td><td>{cell("lm_s16")}</td></tr>')
    return "".join(o) + "</table></div>"


# ---------------------------------------------------------------- page

def page(d):
    s2, m8 = d["s2"], d["m8"]
    sp_orig = gmean([s2[f]["gptzip (orig)"]["enc_s"] / s2[f]["logpile speculative K=16"]["enc_s"] for f in FILES])
    sp_max = max(s2[f]["gptzip (orig)"]["enc_s"] / s2[f]["logpile speculative K=16"]["enc_s"] for f in FILES)
    sp8 = [m8[f]["logpile sequential"]["enc_s"] / m8[f]["logpile speculative K=16"]["enc_s"] for f in FILES]
    gain = gmean([d["cl"][f]["paq8px -8LT"] / m8[f]["logpile sequential"]["size"] for f in FILES])
    shrink = [1 - m8[f]["logpile sequential"]["size"] / d["g8"][f]["logpile sequential"]["size"] for f in FILES]
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>logpile algorithm</title><link rel=stylesheet href="theme.css"><style>
table.text td:nth-child(3){{min-width:30ch;max-width:62ch}} ol.steps li{{margin:.2rem 0}} .legend{{display:inline-flex}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>00. The algorithm: gptzip and what logpile changed</h1>
<p class=box><b>Summary.</b> gptzip codes text with a language model&rsquo;s next-token probabilities and an arithmetic coder,
one model forward per token. Its coder is already near the ideal code length, so logpile kept it and changed everything around it
(<a href="#tab-1">Table 1</a>). gptzip crashes past the model&rsquo;s context (1,024 tokens for GPT-2); logpile codes any length.
Self-drafted speculative coding is provably lossless and zips {sp_orig:.1f}x faster than gptzip on 2 KB inputs (geometric mean,
up to {sp_max:.1f}x) and {min(sp8):.1f}x to {max(sp8):.1f}x faster than sequential coding on 8 KB inputs. With SmolLM2-135M the
output is {100 * min(shrink):.0f}% to {100 * max(shrink):.0f}% smaller than with GPT-2 and {gain:.2f}x smaller than paq8px -8LT
(geometric mean). Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> describe gptzip&rsquo;s algorithm as it was at commit <code>1c3a8e7</code>, then each logpile change, why it was
made, and what it changed in size and time.</li>
<li><b>Code:</b> gptzip from <a href="https://github.com/jxmorris12/gptzip">jxmorris12/gptzip</a> (Apache-2.0), kept unmodified in
<code>logpile/reference/gptzip</code>; logpile in <code>logpile/</code>.</li>
<li><b>Data:</b> the first 2,000 or 8,000 bytes of four <a href="https://github.com/logpai/loghub">Loghub</a> logs (Apache, HDFS,
Linux, OpenSSH) and of the gptzip README (prose), in <code>data/sample_texts/</code>.</li>
<li><b>Models:</b> <a href="https://huggingface.co/openai-community/gpt2">GPT-2</a> (124M, 1,024-token context) and
<a href="https://huggingface.co/HuggingFaceTB/SmolLM2-135M">SmolLM2-135M</a> (8,192-token context).</li>
<li><b>Measurements:</b> reused from <a href="01_basic_benchmarking.html">report 01</a> (Apple silicon Mac, CPU only); no new runs.</li>
<li><b>Layout:</b> every change at a glance in <a href="#tab-1">Table 1</a>; the original algorithm in <a href="#sec-1">Sec. 1</a> (numerical
safety in <a href="#sec-1-1">Sec. 1.1</a>, where the time goes in <a href="#sec-1-2">Sec. 1.2</a>), the changes in <a href="#sec-2">Sec. 2</a>, measured effects in <a href="#sec-3">Sec. 3</a>.</li>
</ul>
{tab_changes()}

<h2 id=sec-1>1. The original algorithm (gptzip)</h2>
<p>A language model assigns a probability to every possible next token. An arithmetic coder turns a sequence of symbols into a
number of bits close to the sum of &minus;log<sub>2</sub> p over the symbols, so text the model finds likely costs few bits. The
decoder runs the same model and inverts the coder, which needs the exact same probabilities at every step. gptzip codes one token
at a time (<a href="#fig-1">Fig. 1</a>):</p>
<figure id=fig-1><figcaption>Fig. 1. gptzip&rsquo;s coding loop.</figcaption>
<div class=sub>One iteration per token. Shaded: the two steps that cost time (the model forward) and that define the bit format
(the range coder). Hover a box for its detail.</div>{fig_pipeline()}</figure>
<ol class=steps>
<li><b>Tokenize</b> the text (no special tokens); the first model input is the model&rsquo;s BOS token.</li>
<li><b>Model forward</b> on the previous token with the KV cache (batch 1, one new position, CPU, fp32 or dynamic int8), giving
logits for the next token.</li>
<li><b>Softmax</b> in float32.</li>
<li><b>Integer CDF</b> (<code>native/cdf.c</code>): the probabilities are summed in float64 in vocabulary order and scaled into a
total of 2<sup>30</sup> counts, and every token gets at least 2 counts, so no token has zero width even when its float32
probability underflows. The floor reserves 2V/2<sup>30</sup> of the mass (about 1e-4 for GPT-2, 3e-4 for a 150k vocabulary), well
under 0.001 bits per token.</li>
<li><b>Range coder</b> (<code>native/range.c</code>): 32-bit low/high bounds in uint64; E1/E2 renormalization emits bits and E3
handles underflow with pending bits. After renormalization the width stays above 2<sup>30</sup>, so a token with 2 counts still
gets an interval of at least 2 integers (an explicit <code>Quantized interval collapsed</code> check guards this), and nothing can
overflow (bounds at most 30 bits, width at most 32). The encoder narrows the interval to the true token&rsquo;s slice; the decoder
finds which slice holds the code value, which gives the token.</li>
<li><b>Repeat</b> with the coded token as the next input. At the end the encoder flushes the interval; the result is
<code>Code(data, padding, token_count)</code>, where padding and token count live outside the bytes.</li>
</ol>
<p><b>Determinism contract.</b> Decoding works only if the decoder&rsquo;s probabilities equal the encoder&rsquo;s bit for bit.
gptzip records an inference profile string with each code, disables autocast, refuses GPU models and models in training mode, and
keeps batch shapes reproducible by deterministic batch compaction (<code>_batch.py</code>). A full-sequence forward and
incremental decoding differ by up to 3.7e-5 in probability, so the encoder cannot use one parallel forward over the known text.
Decoding on different hardware, another torch build or another thread count is not guaranteed to reproduce them.</p>
<p><b>Limits that logpile addressed.</b> (1) Inputs longer than the model context crash. (2) One model forward per token: about
100 GPT-2 tokens/s, or 300 bytes/s of log, on CPU. (3) The bytes alone are not a complete file (token count and padding are
separate). (4) The int8 path failed on Apple silicon torch. The coder itself needed no change: on 712 tokens of Apache log it emits
716 bits for 716.8 bits of GPT-2 cross-entropy and takes under 1% of run time (<a href="#sec-1-2">Sec. 1.2</a>).</p>

<h3 id=sec-1-1>1.1 Is the coder numerically safe?</h3>
<p>Yes. Steps 4 and 5 keep every token&rsquo;s interval at least 2 integers wide and cannot overflow, and the coder emits within 1 bit of
the model&rsquo;s cross-entropy, so better compression can only come from better probabilities. The real numerical risk is the model&rsquo;s
determinism (above), not the rescaling. One subtlety remains: <code>floor(cdf / 2^30 * width)</code> is computed in float64 rather than as the
exact integer <code>(cdf * width) &gt;&gt; 30</code>. The product can carry up to 62 significant bits, so double rounding can move a
boundary by 1 in rare cases. Encoder and decoder call the same function, so this is deterministic and lossless, just not bit-exact with
the integer formula. The integer form would be exact and slightly faster but changes the format, so it was left alone.</p>

<h3 id=sec-1-2>1.2 Where the time goes</h3>
<p>The model forward dominates; the C coder is under 1% of run time (<a href="#tab-2">Table 2</a>). The levers are fewer forwards per
token (speculative coding, <a href="#sec-2-3">Sec. 2.3</a>) and larger batches, which <code>streams=N</code> provides at the cost of
cold starts (<a href="#sec-2-6">Sec. 2.6</a>).</p>
<div class=wide><table id=tab-2><caption><b>Table 2.</b> Time per coded token by component, GPT-2 small, Apple silicon Mac CPU (from
report 01).</caption><tr><th>component</th><th>time</th></tr>
<tr><td>Model forward, batch 1, one token</td><td>about 8 ms (flat for 1, 2, 4 or 8 threads: overhead and memory-bandwidth bound)</td></tr>
<tr><td>Native encode step (<code>encode_pdf</code>)</td><td>0.03 ms</td></tr>
<tr><td>Native decode CDF build</td><td>0.06 ms</td></tr>
<tr><td>Model forward, batch 16</td><td>1.8 ms per token</td></tr>
<tr><td>Model forward, batch 64</td><td>1.5 ms per token</td></tr>
</table></div>

<h2 id=sec-2>2. What logpile changed</h2>
<p>Each change is listed in <a href="#tab-1">Table 1</a>; this section explains the ones that need more than a row.</p>

<h3 id=sec-2-1>2.1 Sliding context window</h3>
<p>The codec keeps the fed-token history next to the KV cache. When the cache holds <code>window</code> tokens (default: the
model&rsquo;s position limit), it is rebuilt from the last <code>keep</code>&minus;1 tokens (default keep = 3/4 of the window) in
one batched prefill, and single-token steps resume. Encoder and decoder issue the same calls with the same shapes, so they agree.
Inputs that never fill the window are coded exactly as by gptzip.</p>

<h3 id=sec-2-2>2.2 Self-describing container</h3>
<p><code>compress(text)</code> returns magic bytes, a flag byte (precision, match), then varints for window, keep, speculation K,
stream count and per stream (tokens, 8&middot;bytes + padding), then the payloads. <code>decompress</code> refuses a container
written with other settings. Sizes reported for logpile are always complete files.</p>

<h3 id=sec-2-3>2.3 Self-drafted speculative coding</h3>
<p>A forward over 2 to 16 tokens costs about 13 to 15 ms against 8.8 ms for one token (GPT-2, CPU), because the time goes to reading
the weights. Each round:</p>
<ol class=steps>
<li>Both sides <b>draft</b> up to K&minus;1 next tokens by prompt lookup: find the most recent earlier occurrence of the longest
matching suffix (order 4, then 3, then 2) of the tokens coded so far and copy what followed it.</li>
<li><b>One forward</b> over [last token] + draft with the committed cache. Row i is the true next-token distribution whenever the
guesses before it were right.</li>
<li><b>Code</b> tokens from rows 0, 1, ... while the coded token equals the guess; stop at the first miss (that row&rsquo;s token
is still coded, so each round codes at least one token).</li>
<li><b>Crop</b> the cache back to the accepted inputs and update the drafter&rsquo;s integer statistics.</li>
</ol>
<p><b>Why it is lossless.</b> The drafter&rsquo;s state is a function of coded tokens only, so by induction over rounds both sides
build the same draft, issue the identical forward (same ids, shapes and cache), get bitwise-equal rows, decode the token the
encoder coded, and make the same stop decision. The argument needs only gptzip&rsquo;s own premise (an identical torch call on
the same software and hardware returns identical bits); it does not assume causality or batch-shape invariance. A test with a
deliberately non-causal model still round-trips. Sizes stay within 2 bytes of sequential coding because every used row is the
model&rsquo;s conditional given the true prefix.</p>
<p><b>Draft gate.</b> Drafting a wrong guess costs a larger forward, so each order drafts only while an integer estimate of its
first-guess hit rate, (2&middot;hits+1)/(2&middot;tries+2), exceeds 2/5. The first version could close for good: once closed, its
statistics stopped changing. v3 still drafts on every 8th chance while closed and halves the counts every 64 tries, so it follows
the data. Policies were chosen with a model-free simulator of the protocol (<code>data/benchmarks/sim_drafter.py</code>), which
matched real forward counts exactly (Apache: 635 and 635).</p>

<h3 id=sec-2-4>2.4 Preallocated KV cache</h3>
<p>transformers&rsquo; DynamicCache concatenates the whole cache on every forward. <code>PreallocCache</code> writes keys and
values into buffers that grow by doubling, returns views of the filled prefix, and crops by moving a length counter. It is 17%
faster per forward for GPT-2 at 1,000 cached tokens and 12% for SmolLM2 at 4,000, with logits bitwise identical to DynamicCache.</p>

<h3 id=sec-2-5>2.5 Model choice</h3>
<p>The coder adds almost nothing over the model&rsquo;s cross-entropy, so the model sets the size. SmolLM2-135M is about GPT-2&rsquo;s
size but sees 8,192 tokens instead of 1,024, and logs compress mostly through repetition. It needs 30% to 60% more tokens (it
splits digits) and is still smaller on every file (<a href="#tab-5">Table 5</a>).</p>

<details class="more fail" id=sec-2-6><summary>Unsuccessful: token match model and multi-stream batching (both off by default; <a href="#tab-3">Table 3</a>)</summary>
<p><b>Match model</b> (<code>match=True</code>): an lpaq/cmix-style model over the full, unwindowed history. If the last 3 tokens
occurred before, it predicts the token that followed and adds probability mass equal to the hit odds of its match-length bucket
(16 buckets, integer counts, one float32 addition). It helps GPT-2, whose window is short, and hurts SmolLM2, whose context already
covers the repeats (<a href="#tab-5">Table 5</a>), because the boost ignores how confident the LM is. A logistic mixer that
conditions on the LM&rsquo;s probability, as in cmix, would be the fix. It cannot be combined with speculative coding.</p>
<p><b>Multi-stream batching</b> (<code>streams=N</code>): split the tokens into N contiguous segments and code them in lockstep
model batches (cheaper per token, <a href="#tab-2">Table 2</a>). Each segment starts with no context, which costs more
than batching saves on logs:</p>
{tab_streams(d)}
</details>

<h2 id=sec-3>3. Measured effect</h2>
<p>gptzip can be run only on inputs under its context limit, so <a href="#tab-4">Table 4</a> compares it with logpile on 2 KB
inputs; <a href="#tab-5">Tables 5</a> and <a href="#tab-6">6</a> use 8 KB inputs, where only logpile runs.</p>
{tab_short(d)}
{tab_size(d)}
{tab_time(d)}
<figure id=fig-2><figcaption>Fig. 2. Zip time per file on 8 KB inputs with SmolLM2-135M: sequential coding against speculative
coding v2 and v3.</figcaption><div class=sub>Bar length: zip wall time in seconds (data of <a href="#tab-6">Table 6</a>); label:
speedup of v3 over sequential. Hover a bar for its value. Unzip times are within 2% of zip times.</div>{fig_speed(d)}</figure>

<h2 id=sec-4>4. Analysis</h2>
<ul>
<li><b>Size comes from the model, speed from the number of forwards.</b> The coder was already optimal, so size gains came from a
longer-context model and speed gains from coding several tokens per forward.</li>
<li><b>Speculative coding pays most on repetitive logs</b> (Apache, Linux: about 4x) and little on prose or HDFS, whose block
IDs are random, so prompt lookup rarely guesses right. The gate keeps the worst case near sequential speed.</li>
<li><b>Ideas that cut context lost.</b> Multi-stream batching and the additive match model both helped GPT-2&rsquo;s short window
in some way and both lose against a model that sees the whole 8 KB.</li>
</ul>

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li>Logistic, confidence-aware mixing for the match model.</li>
<li>A tiny draft LM where prompt lookup fails (prose, HDFS), and speculation inside the multi-stream path.</li>
<li>Log-aware streams (by field or template, or primed with a shared header) to batch without cold starts.</li>
<li>Exact integer scaling in <code>range.c</code> (a format change).</li>
<li>Longer-context models (Qwen2.5-0.5B, SmolLM2-360M) and GPU coding, which requires encoder and decoder on the same GPU type and
software.</li>
</ul>

<details><summary>Computational cost</summary>
<p>No new runs; all numbers are from <a href="01_basic_benchmarking.html">report 01</a>, measured on one Apple silicon Mac CPU
(16 GB RAM), no GPU, so H100 node-hours are zero. Sequential SmolLM2 coding of 8 KB took 46 to 59 s per log file (8.8 s for the README) and
speculative v3 8.1 to 38.4 s; GPT-2 codes about 100 tokens/s sequentially. MFU was not measured: the CPU runs are memory-bandwidth bound (about 500 MB
of fp32 weights read per forward).</p></details>
<details><summary>Reproducibility</summary>
<p>Regenerate: <code>.venv/bin/python -m logpile.report_00</code> (reads <code>data/benchmarks/results/speed_gpt2_2k_v3.json</code>,
<code>speed_gpt2_8k_v3.json</code>, <code>speed_smollm2_8k.json</code>, <code>speed_smollm2_8k_v3.json</code>,
<code>vs_gzip.json</code>, <code>vs_gzip_gpt2_match.json</code>, <code>vs_gzip_smollm2_match.json</code>,
<code>classical.json</code>).</p>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/logpile (uv pip install -e . and -e logpile/reference/gptzip), write reports/00_algorithm.html with a generator script logpile/report_00.py. Describe the original gptzip algorithm (jxmorris12/gptzip @ 1c3a8e7, the copy in logpile/reference/gptzip: tokenize, one fp32 CPU forward per token with KV cache, float32 softmax, integer CDF with total 2^30 and 2 counts minimum per token in native/cdf.c, 32-bit range coder with E1/E2/E3 in native/range.c, determinism contract), including its numerical safety and per-component time, then every logpile change (sliding context window, container, int8 engine fix, SmolLM2-135M, match model, multi-stream batching, speculative coding with prompt-lookup drafts and its losslessness argument, the v3 draft gate, the preallocated KV cache), with sizes and zip / unzip times from data/benchmarks/results/ (speed.py --bytes 2000 --orig, speed.py --bytes 8000 --spec 16 for GPT-2 and HuggingFaceTB/SmolLM2-135M, vs_gzip.py with and without --match and --streams 1 4 16, classical.py) on the first 2,000 and 8,000 bytes of data/sample_texts/*. Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


def main():
    open(OUT, "w").write(page(load()))
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
