"""Generate the standalone ilogs overview from the benchmark data."""
import argparse
import html
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "00_blog_post.html"
E = html.escape
GPTZIP = "https://github.com/jxmorris12/gptzip"
TUFA = "https://tufalabs.ai/research/tufazip/"
sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
AUTHORS = ("Chandan Singh", "Sahil Verma")
REPO = "csinva/ilogs"
GITHUB_MARK = ('<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
               '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 '
               '1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 '
               '2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 '
               '3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')
AFFILIATION = ("Voyage AI", "https://www.voyageai.com/")
LOGO = re.sub(r"<!--.*?-->\s*", "", (ROOT / "ilogs" / "assets" / "voyage_ai_logo.svg").read_text(), flags=re.S).strip()  # Voyage AI wordmark (leaf path: class=leaf)


def byline():
    """The line under the title: authors, affiliation (the Voyage AI wordmark) and the date (ET)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    day = datetime.now(ZoneInfo("America/New_York"))
    name, url = AFFILIATION
    return (f'<p class="byline"><span class="authors">{" &amp; ".join(E(a) for a in AUTHORS)}</span>'
            f'<a class="affil" href="{url}" aria-label="{name}">{LOGO}</a>'
            f'<time datetime="{day:%Y-%m-%d}">{day:%B} {day.day}, {day.year}</time></p>')


def data(series=None, segment_k=8):
    import long_bench_table as bench

    releases = bench.gb_points(bench.load_v15())
    candidates = {kind for kind, _ in releases if kind in bench.FIG1_KINDS and kind not in bench.LONGJ}
    if series is None:
        preferred = candidates & bench.BOLD or candidates
        if len(preferred) != 1:
            raise ValueError(f"Choose a release with --series. Available overview series: {sorted(candidates)}")
        series = next(iter(preferred))
    default = next((key for key in releases if key[0] == series and key[1].endswith(f" {segment_k}K")), None)
    if default is None:
        raise ValueError(f"No {segment_k}K operating point for {series}")
    current = releases[default]
    assert len(current) == len(bench.PARTS) and all(p[3] for p in current.values())
    version = default[1].rsplit(" ", 1)[0]
    version = {"v19.5a": "v19.5"}.get(version, version)  # candidate name used for the promoted release's benchmarks
    rows = {f"ilogs {version}": bench.wmean(current)}
    classical = bench.load_classical()
    for method in ("zstd -19 --long", "paq8px -8LT"):
        parts = {}
        for part in bench.PARTS:
            row = classical[part, method]
            assert row["ok"]
            parts[part] = row["ratio"], row["zip_gb"], row["unzip_gb"]
        rows[method] = bench.wmean(parts)
    gpu = bench.load_gpu(bench.DEFAULT_GPU)
    stock = {}
    for part in bench.PARTS:
        row = gpu[part, (8192, 0, bench.DEFAULT_GPU)]
        inputs = list(row["files"].values())
        scale = 1e9 / sum(f["bytes"] for f in inputs)
        assert row["batch"]["roundtrip"]
        stock[part] = (bench.gm([f["ratio"] for f in inputs]),
                       row["load_s"] + row["batch"]["zip_s"] * scale,
                       row["load_s"] + row["batch"]["unzip_s"] * scale)
    rows["ilogs v1"] = bench.wmean(stock)
    small = bench.MB10.get(default, {})
    small_times = bench.wmean(small)[1:] if set(small) == set(bench.PARTS) else None
    overview, _, _ = bench.figure_points({}, gb=releases, overview_series=series)
    return rows, current, small_times, version, overview, ablation_points(bench, releases, series, version)


def ablation_points(bench, releases, current, version):
    """Select a compact history of the gains and copy-hint choices, plus the current release."""
    series_names = {
        "v1811sgb": "v18.11 · with gains",
        "v1811ngsgb": "v18.11 · no gains",
        "v194sgb": "v19.4 · copy hints",
        "v195asgb": "v19.5 · no copy hints",
    }
    series_names.setdefault(current, version)
    points = []
    for (kind, label), parts in releases.items():
        if kind not in series_names or set(parts) != set(bench.PARTS) or not all(p[3] for p in parts.values()):
            continue
        ratio, zip_s, unzip_s = bench.wmean(parts)
        segment = label.rsplit(" ", 1)[1]
        name = series_names[kind]
        color = bench.COL[kind]
        points.append(dict(label=None, x=unzip_s, y=ratio, color=color, marker="star", key=kind, group=(kind,),
                           gord=-int(segment.rstrip("K")), glabel=None, gcolor=color, gwidth=3 if kind == current else 0,
                           gdash=kind != current, series_name=name,
                           tip=f"{name}, {segment} segments · ratio {ratio:.1f}× · zip {duration(zip_s)} · "
                               f"unzip {duration(unzip_s)} · total {duration(zip_s + unzip_s)} per GB"))
    return points


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def comparison(rows):
    cells = []
    for i, (name, (ratio, zip_s, unzip_s)) in enumerate(rows.items()):
        row_class = ' class="ref"' if i == 0 else ""
        cells.append(f'<tr{row_class}><th scope="row">{E(name)}</th><td>{ratio:.1f}×</td>'
                     f'<td>{duration(zip_s)}</td><td>{duration(unzip_s)}</td></tr>')
    return f"""<div class="wide"><table id="tab-2">
<caption><b>Table 2.</b> Compression ratios &amp; estimated time per decimal GB. The two ilogs versions use one H100,
and zstd and paq8px use eight Xeon CPU cores. Timing and ratio use the same benchmark weights.</caption>
<thead><tr><th scope="col">Compressor</th><th scope="col">Ratio</th><th scope="col">Zip</th><th scope="col">Unzip</th></tr></thead>
<tbody>{''.join(cells)}</tbody></table></div>"""


def benchmark_charts(overview, ablations):
    from svg_scatter import darken, legend_icon, scatter
    from long_bench_table import CLASSIC_GRAY, NEURAL_GRAY, fmt, tick

    notes = (dict(id="classical", text="Classical baselines", color=darken(CLASSIC_GRAY)),
             dict(id="neural", text="Language model baselines", color=darken(NEURAL_GRAY), below=True))
    # The shared plots supply ratio values in their tooltip text at higher precision.
    overview = [dict(p, tip=re.sub(r"(ratio )([0-9]+[.][0-9]+)",
                                   lambda m: f"{m[1]}{float(m[2]):.1f}", p["tip"])) for p in overview]
    total = [dict(p, x=p["zip"] + p["unzip"],
                  tip=f'{p["tip"]} · zip + unzip {duration(p["zip"] + p["unzip"])} per GB') for p in overview]
    unzip = [dict(p, x=p["unzip"]) for p in overview]
    zip_ = [dict(p, x=p["zip"]) for p in overview]

    def panel(points, title, xlabel, width, height, *, zoom=False):
        desktop = scatter(points, title, xlabel, "Compression ratio", tick, 0.5 if zoom else 2,
                          W=width, H=height, xfmt=fmt, left=58 if zoom else 46,
                          notes=() if zoom else notes, bold_first=xlabel.split(" time")[0])
        # A second viewBox keeps labels readable on phones without changing any plotted value.
        small = [dict(p, glabel="ilogs (vLLM)") if p.get("glabel") == "ilogs (early vLLM implementation)" else p
                 for p in points]
        mobile_notes = tuple(dict(n, text="Classical" if n["id"] == "classical" else n["text"]) for n in notes)
        mobile = scatter(small, title, xlabel, "Compression ratio", tick, 0.5 if zoom else 2,
                         W=335, H=250, xfmt=fmt, left=58 if zoom else 46,
                         notes=() if zoom else mobile_notes, bold_first=xlabel.split(" time")[0])
        return f'<div class="chart-desktop">{desktop}</div><div class="chart-mobile">{mobile}</div>'

    hero = panel(total, "Compression ratio against zip + unzip time", "Zip + unzip time per GB", 780, 270)
    zoom = panel(ablations, "Unzip detail for selected ilogs versions", "Unzip time per GB (detail)", 760, 275, zoom=True)
    series = {p["key"]: p for p in ablations}
    legend = "".join(f'<span>{legend_icon(p["color"], p["marker"], p["key"])}{E(p["series_name"])}</span>'
                     for p in series.values())
    ablation = f'<div class="benchmark-legend">{legend}</div><div class="benchmark-hero">{zoom}</div>'
    # Fig. 4: one panel, three views (zip + unzip, zip, unzip) switched by radio buttons; no script needed
    views = (("total", "Zip + unzip", total), ("zip", "Zip", zip_), ("unzip", "Unzip", unzip))
    radios = "".join(f'<input type="radio" name="fig4-view" id="fig4-{k}" value="{k}"{" checked" if n == 0 else ""}>'
                     for n, (k, _, _) in enumerate(views))
    labels = "".join(f'<label for="fig4-{k}">{name}</label>' for k, name, _ in views)
    panels = "".join(f'<div class="view view-{k}">{panel(pts, f"Compression ratio against {name.lower()} time", f"{name} time per GB", 780, 290)}</div>'
                     for k, name, pts in views)
    toggle = (f'<div class="view-toggle">{radios}<div class="segmented" role="radiogroup" aria-label="Time shown">{labels}</div>'
              f'<div class="views">{panels}</div></div>')
    return hero, ablation, toggle



FIG2 = """<figure id="fig-2">
<div class="coding-flow">
  <section class="flow-lane" aria-labelledby="flow-zip">
    <h3 id="flow-zip">Zip</h3>
    <p>Score many known tokens in parallel.</p>
    <span class="flow-endpoint">Original text</span>
    <ol class="flow-steps">
      <li><strong>Tokenize the text</strong><span>Split it into model tokens.</span></li>
      <li class="flow-model"><strong>Score the known tokens</strong><span>For each position, the model predicts what comes next from the earlier tokens.</span></li>
      <li><strong>Arithmetic encode</strong><span>Use the model’s probabilities and the actual tokens to write bits.</span></li>
    </ol>
    <span class="flow-endpoint flow-out">Archive bits</span>
  </section>
  <section class="flow-lane decode" aria-labelledby="flow-unzip">
    <h3 id="flow-unzip">Unzip</h3>
    <p>Recover one token at a time.</p>
    <span class="flow-endpoint">Start with an empty prefix</span>
    <div class="flow-repeat">
      <ol class="flow-steps">
        <li class="flow-model"><strong>Predict the next token</strong><span>The model reads the tokens recovered so far.</span></li>
        <li><strong>Arithmetic decode</strong><span>Use those probabilities and the archive bits to read the next token.</span></li>
        <li><strong>Append the recovered token</strong><span>It becomes part of the prefix for the next prediction.</span></li>
      </ol>
      <span class="flow-repeat-label">Repeat until all tokens are recovered</span>
    </div>
  </section>
</div>
<figcaption><b>Fig. 2.</b> How next-token prediction turns text into bits &amp; back.
<div class="sub">Both paths use the same fixed language model. The diagram shows the basic loop before speculative decoding.</div></figcaption>
</figure>"""

KIND = {  # report 01 Sec. 3 kinds: name in Table 1, subsection
    "model": ("Smaller, fixed model", "sec-2-1"), "archive format": ("Archive format and copies", "sec-2-2"),
    "speculation": ("Speculative unzip", "sec-2-2"), "engine kernels": ("Own GPU engine", "sec-2-3"),
    "CPU": ("CPU work next to the GPU", "sec-2-3"), "segment length": ("Segment length", "sec-2-4")}


def fx(f):
    """A speed factor: blue when faster, red when slower."""
    if abs(f - 1) < 0.005:
        return "1.0&times;"
    txt = f"{f:.1f}&times;" if f >= 1 else f"1/{1 / f:.1f}&times;"
    return f'<span class="dd {"pos" if f > 1 else "neg"}">{txt}</span>'


def pct(f):
    p = 100 * (f - 1)
    if abs(p) < 0.05:
        return "+0.0%"
    return f'<span class="dd {"pos" if p > 0 else "neg"}">{p:+.1f}%</span>'


def steps_table(version):
    """Table 1: the change from ilogs v1 to the current version at 8K, by kind of optimization, from report 01 Sec. 3's
    accounting (data/benchmarks/sec3_overview.py: each measured step's log change in ratio, zip and unzip time goes to its kind)."""
    import math
    import sec3_overview as S3
    _, acc, n = S3.accounting()
    rows, tot = [], [0.0, 0.0, 0.0]
    for k in S3.KINDS:
        lr, lz, lu, m = acc[k]
        tot = [tot[0] + lr, tot[1] + lz, tot[2] + lu]
        name, sec = KIND[k]
        rows.append(f'<tr><th scope="row"><a href="#{sec}">{name}</a></th><td>{m}</td><td>{fx(math.exp(-lu))}</td>'
                    f'<td>{fx(math.exp(-lz))}</td><td>{pct(math.exp(lr))}</td></tr>')
    rows.append(f'<tr class="total"><th scope="row">All {n} steps</th><td></td><td>{fx(math.exp(-tot[2]))}</td>'
                f'<td>{fx(math.exp(-tot[1]))}</td><td>{pct(math.exp(tot[0]))}</td></tr>')
    return (f'<table id="tab-1"><caption><b>Table 1.</b> Where the speed came from: ilogs v1 to ilogs {version}, both with '
            f'8,192-event segments, grouped by the kind of change. Each of the {n} steps compares two versions measured on the '
            'same data; its change in unzip time, zip time and compression ratio is credited to its kind, and the kinds multiply to '
            'the total. Speed: how many times faster (blue) or slower (red); ratio: change in compression ratio. Step by step in '
            '<a href="01_runs.html#sec-3">report 01, Sec. 3</a>.</caption>'
            '<thead><tr><th>Kind of change</th><th>Steps</th><th>Unzip speed</th><th>Zip speed</th><th>Ratio</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def methods(version):
    """Sec. 2: how ilogs works, from the coding loop to the kinds of change behind Table 1."""
    return f"""<h2 id="sec-2">2. Methods</h2>
<p>Like <a href="{GPTZIP}">gptzip</a>, ilogs pairs a language model with an arithmetic coder.
Zip knows the whole input and can score many tokens at once. Unzip uses the same probabilities to recover each
token, but it needs the beginning of a line before it can predict the end.</p>
<details class="more"><summary>How arithmetic coding recovers each token (Fig. 2)</summary>
<p>After <code>Running tests in</code>, the model may expect a familiar path. A token with a 50% chance costs about
one bit to store. A token with a 1-in-256 chance costs about eight.</p>
<p>The coder assigns each possible token an interval proportional to its probability. The archive bits select the
interval for the token that occurred. Once the decoder recovers it, both sides have the same context for the next token.</p>
{FIG2}
</details>
<p>Our first version, ilogs v1, ran stock Qwen3-0.6B-Base in vLLM with this loop. We reached ilogs {version} one measured
step at a time, keeping a change only when it made zip or unzip faster for a similar ratio.
Table <a href="#tab-1">1</a> groups the steps by kind; most of the unzip speed came from the model and the engine,
and most of the zip speed from the model and the archive format.</p>
<div class="wide">{steps_table(version)}</div>

<h3 id="sec-2-1">2.1. A smaller, fixed model</h3>
<p>We cut <a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a> from 28 to 14 layers and fine-tune it on
agent logs, system logs and general text, using the full model as a teacher. Twelve layers attend only to the last 64 or
128 tokens and two to the last 512 or 1,024, so the cache for each stream stays the same size at any input length.
In two of the layers, half of the attention heads look at a shorter window still. A dictionary of 4,096 common token pairs,
each with its own embedding, lets one model step code two tokens.</p>
<p>We fine-tune once and use the same weights for every archive. In <a href="{TUFA}">tufazip v2</a>, the model learns during
compression and the decoder repeats those updates, which costs time at both ends.</p>
<details class="more"><summary>Model changes, step by step</summary><ol>
<li><b>Pruning &amp; fine-tuning.</b> 12 of 28 layers at first, healed with distillation from the full model: unzip about 2&times; faster.</li>
<li><b>Deeper models for long inputs.</b> 14, then 18, then 20 layers trained on inputs of up to 32,768 tokens, which raised the ratio.</li>
<li><b>Sliding windows.</b> Most layers attend to a window of recent tokens plus a few fixed ones, with a ring buffer for the cache.</li>
<li><b>Integer model.</b> Trained with integer quantization: weights, activations, the cache and the probability table are all integer.</li>
<li><b>Back to 14 layers, shorter windows.</b> Four layers dropped, then windows cut in steps from 1,024 to 64 tokens, each step healed.</li>
<li><b>Token pairs.</b> 4,096 shared pairs with their own rows: fewer model steps for the same text.</li>
<li><b>Split windows.</b> In two layers, four of eight heads see a window of 245 tokens: unzip about 12% faster at the same ratio.</li>
</ol></details>

<h3 id="sec-2-2">2.2. Repeated text: copies &amp; speculative unzip</h3>
<p>We store a long exact repeat (at least 48 tokens, or 128 when it is close by) as a reference to earlier text before the
model sees the input. This saves bits and leaves fewer tokens to score. An uncoded marker tells the model where text was
cut out. Timestamps, hex strings, UUIDs, line numbers and long JSON values go to side streams compressed with LZMA, and
all inputs of up to a GB share one archive, so a copy can point anywhere in it.</p>
<p>Shorter repeats help unzip. When a command repeats, the decoder drafts the tokens that followed it last time, up to
eight, and the GPU scores the whole draft in one pass. Each correct token is recovered without a model step of its own.
At the first mismatch, the decoder reads the correct token from the archive and drafts again. A gate spends each step&rsquo;s
spare rows on the drafts most likely to be accepted. Drafting does not change the archive: unzip produces the same bits
with or without it.</p>
<details class="more"><summary>Archive format, step by step</summary><ol>
<li><b>Copies.</b> Long repeats become (gap, distance, length) references, stored with LZMA.</li>
<li><b>Hoisting.</b> Long JSON string values move after the structure, so the model sees the structure without them.</li>
<li><b>One archive per GB.</b> Copies can reach any earlier input in the same GB.</li>
<li><b>Vocabulary bitmap.</b> Token ids that never occur in an archive get the lowest score.</li>
<li><b>Side streams.</b> Timestamps, hex, UUIDs, API ids, line numbers and decimal columns are coded apart from the text.</li>
<li><b>No tuning at zip time.</b> Earlier versions tuned part of the model on each archive; dropping it made zip faster and
repeatable for a 0.3% ratio loss.</li>
</ol></details>

<h3 id="sec-2-3">2.3. Our own GPU engine</h3>
<p>We replaced vLLM with our own engine. Its Triton kernels use fixed tile shapes, so zip, unzip and verification compute
the same bits, and one CUDA graph runs each unzip step. The coder, the drafter and the probability tables stay on the GPU,
so no step waits for the host. Later kernels fuse attention, normalization and cache writes, and the output head scores only
the token ids that occur in the archive. Tokenizing, field parsing and draft tables run on CPU cores next to the GPU.</p>
<details class="more"><summary>Engine changes, step by step</summary><ol>
<li><b>Coder on the GPU.</b> Probability tables, range decoder and drafter in GPU kernels: about 20% faster unzip.</li>
<li><b>No vLLM.</b> Fixed tiles, fused norms, one CUDA graph per step, a 2 s start instead of 40 s: unzip 1.6 to 2.2&times; faster.</li>
<li><b>Packed vocabulary.</b> The head and probability table cover only the ids present in the archive.</li>
<li><b>Fused steps.</b> The speculative step as ten fused kernels; one kernel for attention projections, normalization,
rotary embedding and the cache write.</li>
<li><b>CPU in parallel.</b> Tokenizing on all cores, vectorized detokenizing, a compiled field scan and pipelined chunks.</li>
</ol></details>

<h3 id="sec-2-4">2.4. Segments</h3>
<p>We split each GB into segments of 8,192 events (an event is a token or a token pair) and decode thousands of segments
at once as independent streams. Longer segments give the model more context but leave fewer streams to batch, so short
archives unzip slower. Shorter segments do the opposite. Figs. <a href="#fig-3">3</a> and <a href="#fig-4">4</a> show ratio and time at each length;
8,192 is our default.</p>

<h3 id="sec-2-5">2.5. Exact arithmetic</h3>
<p>Every operation in the model, the probability table included, uses integer arithmetic, so a laptop reproduces the
GPU&rsquo;s probabilities bit for bit and can unzip an archive written on an H100.</p>
<details class="more"><summary>Why rounding matters</summary>
<p>Even on one GPU, batch shape can change the order of floating-point sums. If rounding shifts an interval boundary
past the encoded value, the decoder reads the wrong token and every later prediction uses the wrong history.
Integer arithmetic keeps the boundaries fixed.</p></details>
<details class="more fail"><summary>What we tried &amp; left out</summary><ul>
<li><b>Tuning on each archive.</b> Tuning normalization gains at zip time saved 0.3% of bits out of sample, made zip 6&times;
slower on a 10 MB archive and not repeatable.</li>
<li><b>Model-priced copies at zip time.</b> Choosing copies with the model&rsquo;s own costs gained 0.8% ratio but made zip
1.2&times; slower.</li>
<li><b>A scan layer.</b> Replacing one attention layer with integer sliding sums cost 0.4% of bits for at most 6% faster unzip.</li>
<li><b>A two-level output head.</b> It cost 2.1% of bits and did not transfer across kinds of text.</li>
</ul></details>"""


def page(series=None, segment_k=8):
    rows, parts, small_times, version, overview, ablations = data(series, segment_k)
    ratio, zip_s, unzip_s = rows[f"ilogs {version}"]
    _, v1_zip, v1_unzip = rows["ilogs v1"]
    neural = [p for p in overview if p.get("key") in ("gptzip", "tufazip")]
    best_neural_ratio = max(p["y"] for p in neural)
    fastest_neural_seconds = min(p["zip"] + p["unzip"] for p in neural)
    speedup = float(f"{fastest_neural_seconds / (zip_s + unzip_s):.2g}")
    ratio_gain = float(f"{100 * (ratio / best_neural_ratio - 1):.1g}")
    hero, ablation, toggle = benchmark_charts(overview, ablations)
    by = byline()
    small_archive = (f" For a 10 MB archive, we estimate {small_times[0]:.1f} seconds to zip and "
                     f"{small_times[1]:.1f} seconds to unzip, including model load.") if small_times else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Way faster lossless text compression with LLMs</title>
<link rel="stylesheet" href="theme.css">
<style>
body {{padding-block:1.25rem 3rem}}
article {{max-width:82ch; margin-inline:auto; line-height:1.5}}
article p, article p.lead {{max-width:none; margin-block:.65rem}}
article > h2 {{margin-block:1.2rem .45rem}}
article > h3 {{margin-block:1rem .35rem}}
article details.more {{margin-block:.7rem}}
.abstract {{ --inset:clamp(.7rem, 2.5vw, 1.8rem); margin-inline:calc(-1 * var(--inset));
  padding:clamp(.9rem, 2vw, 1.25rem) calc(var(--inset) - 1px) 0; border:1px solid #cbd8de;
  border-top:3px solid #315a72; border-radius:10px; background:#f6f9fa; }}
.byline {{display:flex; flex-wrap:wrap; align-items:center; gap:.3rem .9rem; margin:.5rem 0 .2rem; font-size:.92rem; color:var(--text-2)}}
.byline .authors {{color:#182e3b; font-weight:600}}
.byline .affil {{display:inline-flex; color:#182e3b; line-height:0}}
.byline .affil svg {{height:17px; width:auto}}
.byline .affil .leaf {{color:#00a35c}}
.byline > * + * {{padding-left:.9rem; border-left:1px solid #cbd8de}}
.abstract .cta-row {{display:flex; flex-wrap:wrap; align-items:center; gap:.6rem 1.6rem; margin:.6rem 0 0; padding:.65rem 0 .75rem; border-top:1px solid #cbd8de}}
.abstract .cta-row .contents {{border-top:0; padding:0; margin:0}}
.gh {{display:inline-flex; align-items:center; gap:.55rem; padding:.45rem .85rem; border-radius:7px; background:#182e3b; color:#fff;
  font-size:.9rem; font-weight:600; text-decoration:none; transition:background .15s}}
.gh:hover {{background:#315a72; color:#fff}}
.gh:focus-visible {{outline:2px solid #315a72; outline-offset:2px}}
.gh svg {{width:18px; height:18px; fill:currentColor}}
.gh .repo {{padding-left:.6rem; border-left:1px solid rgba(255,255,255,.28); color:#c3d3db; font-weight:500;
  font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.8rem}}
@media (max-width:620px) {{.byline > * + * {{padding-left:0; border-left:0}}}}
.abstract h1 {{font-size:clamp(1.5rem,3.2vw,1.85rem); line-height:1.12; letter-spacing:-.035em;
  text-wrap:balance; color:#182e3b}}
.abstract .box {{margin:.65rem 0 .4rem}}
.abstract ul {{padding-left:1.2em; margin:.4em 0 .7em}}
.abstract li::marker {{color:#315a72}}
.abstract ul li + li {{margin-top:.3em}}
.abstract #fig-1 {{background:white; border-color:#d6e0e4}}
.abstract .contents {{border-top:1px solid #cbd8de; padding:.5rem 0; margin:.6rem 0 0}}
@media (max-width:850px) {{.abstract {{--inset:.7rem}}}}
.contents {{display:flex; flex-wrap:wrap; align-items:baseline; gap:.35em 1.1em; margin:1em 0; font-size:.9em}}
.contents ol {{display:flex; flex-wrap:wrap; gap:.4em 1.25em; list-style:none; padding:0; margin:0}}
.benchmark-hero, .benchmark-panels {{text-align:center}}
.benchmark-panels {{display:grid; gap:.75rem}}
.benchmark-panels h3 {{margin:.75rem 0 0; font-size:.85rem; text-align:left}}
article figure > figcaption {{margin-top:.5rem}}
article figcaption .sub {{font-weight:normal}}
.view-toggle {{text-align:center}}
.view-toggle input {{position:absolute; opacity:0; pointer-events:none}}
.view-toggle .segmented {{display:inline-flex; border:1px solid #b8c7cf; border-radius:6px; overflow:hidden; margin:.1rem 0 .6rem; font-size:.82rem}}
.view-toggle .segmented label {{padding:.28rem .85rem; cursor:pointer; color:#315a72; user-select:none}}
.view-toggle .segmented label + label {{border-left:1px solid #b8c7cf}}
.view-toggle .view {{display:none}}
#fig4-total:checked ~ .segmented label[for=fig4-total], #fig4-zip:checked ~ .segmented label[for=fig4-zip],
#fig4-unzip:checked ~ .segmented label[for=fig4-unzip] {{background:#315a72; color:#fff}}
#fig4-total:focus-visible ~ .segmented label[for=fig4-total], #fig4-zip:focus-visible ~ .segmented label[for=fig4-zip],
#fig4-unzip:focus-visible ~ .segmented label[for=fig4-unzip] {{outline:2px solid #315a72; outline-offset:2px}}
#fig4-total:checked ~ .views .view-total, #fig4-zip:checked ~ .views .view-zip, #fig4-unzip:checked ~ .views .view-unzip {{display:block}}
.chart-mobile {{display:none}}
.benchmark-legend {{display:flex; flex-wrap:wrap; justify-content:center; gap:.25rem 1rem; margin:.7rem 0 .1rem; font-size:.8rem}}
.benchmark-legend span {{display:inline-flex; align-items:center; gap:.32rem}}
#fig-2 {{padding:1rem}}
.coding-flow {{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.75rem; margin-top:.85rem}}
.flow-lane {{background:var(--surface-0); border:1px solid var(--border); border-radius:var(--radius);
  padding:.85rem; --flow-color:var(--accent); --model-fill:var(--callout)}}
.flow-lane.decode {{--flow-color:#176657; --model-fill:#eef7f3}}
.flow-lane h3 {{margin:0; font-size:1.05rem; color:var(--flow-color)}}
.flow-lane > p {{margin:.1rem 0 .75rem; font-size:.85rem}}
.flow-endpoint {{display:inline-block; padding:.16rem .55rem; border:1px solid var(--border);
  border-radius:1rem; font-size:.77rem; font-weight:650}}
.flow-steps {{list-style:none; padding:0; margin:0}}
.flow-steps li {{position:relative; margin-top:1.1rem; padding:.5rem .7rem; border-radius:6px;
  background:var(--surface-1); font-size:.85rem}}
.flow-steps li::before, .flow-out::before {{content:""; position:absolute; top:-.98rem; left:1rem;
  height:.55rem; border-left:1px solid var(--flow-color)}}
.flow-steps li::after, .flow-out::after {{content:""; position:absolute; top:-.5rem; left:.86rem;
  width:.28rem; height:.28rem; border:solid var(--flow-color); border-width:0 1px 1px 0; transform:rotate(45deg)}}
.flow-steps strong {{display:block; margin-bottom:.05rem; font-weight:650}}
.flow-steps span {{color:var(--text-2)}}
.flow-steps .flow-model {{background:var(--model-fill); box-shadow:inset 3px 0 var(--flow-color)}}
.flow-out {{position:relative; margin-top:1.1rem}}
.flow-repeat {{position:relative; padding-right:1.25rem}}
.flow-repeat::before {{content:""; position:absolute; top:1.18rem; right:.12rem; bottom:0;
  width:1.02rem; border:1px solid var(--flow-color); border-left:0; border-radius:0 7px 7px 0}}
.flow-repeat::after {{content:""; position:absolute; top:1.02rem; right:1.02rem;
  width:.3rem; height:.3rem; border:solid var(--flow-color); border-width:0 0 1px 1px; transform:rotate(45deg)}}
.flow-repeat-label {{position:relative; top:.52rem; display:table; margin:0 0 .55rem auto;
  padding:0 .38rem; background:var(--surface-0); color:var(--flow-color); font-size:.75rem; font-weight:650}}
@media(max-width:520px) {{.chart-desktop {{display:none}} .chart-mobile {{display:block}}}}
@media(max-width:620px) {{.coding-flow {{grid-template-columns:1fr}} #fig-2 {{padding:.75rem}}}}
#tab-2 th[scope=row] {{background:inherit;font-weight:500}} #tab-2 td {{white-space:nowrap}}
#tab-1 td, #tab-1 th {{white-space:nowrap}} #tab-1 tr.total td, #tab-1 tr.total th {{font-weight:650; border-top:1px solid var(--border)}}
</style></head><body><article>
<header class="abstract" aria-label="Abstract">
<h1>Way faster lossless text compression with LLMs</h1>
{by}
<p class="box">We co-designed a small language model and a compression engine for inference-only, lossless text compression.
When a phrase repeats, the engine predicts what follows and our integer GPU kernels score several predicted tokens in one pass.</p>
<ul>
<li>On coding-agent logs and Wikipedia, ilogs achieves a <b>~{ratio_gain:g}% higher compression ratio</b> than the best
<a href="{GPTZIP}">gptzip</a> or <a href="{TUFA}">tufazip v2</a> configuration we tested.</li>
<li>For zip + unzip, it’s an
estimated <b>~{speedup:,.0f}× faster</b> than the fastest of those configurations.</li>
<li>Works seamlessly across devices (tested across Linux-mac).</li>
</ul>
<figure id="fig-1">
<div class="benchmark-hero">{hero}</div>
<figcaption><b>Fig. 1.</b> Compression ratio versus zip + unzip time per GB.
<div class="sub">Higher points mean smaller archives. Farther left means faster on the log time scale.
Times are estimates for one H100 (neural; the ilogs jobs also had 16 logical CPUs, 8 physical cores) or 8 logical CPUs, 4 physical cores (classical, slurm jobs 2653597 &amp; 2653900).</div></figcaption>
</figure>
<div class="cta-row"><a class="gh" href="https://github.com/{REPO}">{GITHUB_MARK}<span>Code</span><span class="repo">{REPO}</span></a>
<nav class="contents" aria-label="Table of contents"><strong>Contents</strong><ol>
<li><a href="#sec-1">1. Introduction</a></li><li><a href="#sec-2">2. Methods</a></li>
<li><a href="#sec-3">3. Results</a></li></ol></nav></div>
</header>
<h2 id="sec-1">1. Introduction</h2>
<p class="lead">We’re about to be swamped with agent logs. The <a href="https://x.com/sama/status/2103567198690349362">agent logs OpenAI reported</a>
in its review of the Hugging Face incident and other events were at least 7,000 times the size of a
<a href="https://huggingface.co/datasets/wikimedia/wikipedia">2023 snapshot of Wikipedia articles across languages</a>.
When an agent breaks a build, its trace records the commands
it ran, the code it changed, and the tests it skipped. Finding the same mistake across thousands of sessions starts
with being able to afford to keep them.</p>
<p>The <a href="https://mattmahoney.net/dc/text.html">Large Text Compression Benchmark</a> and the
<a href="https://www.hutter1.net/prize/">Hutter Prize</a> score a single gigabyte of Wikipedia and count any model
weights shipped with the decoder. That rewards designs like <a href="{TUFA}">tufazip v2</a>, which learns as it
compresses. It reaches ~9.5× on that Wikipedia file and ~7× on our coding sessions. For a growing log collection,
we can install a pretrained model once and share it across archives. Our ratios count only the archive bytes.</p>
<p>Paths, commands, and error messages repeat. A language model can predict them well enough to store them in very
few bits. Reading them back is harder. Our decoder uses repeated phrases to recover several tokens per GPU pass.
On our benchmark, ilogs reaches {ratio:.1f}× compression in an estimated {(zip_s+unzip_s)/60:.0f} minutes per GB for zip + unzip.
Among the language model baselines in Fig. <a href="#fig-1">1</a>, the best ratio is {best_neural_ratio:.1f}× and the fastest
round trip takes about {fastest_neural_seconds/86400:.0f} days.</p>


{methods(version)}

<h2 id="sec-3">3. Results</h2>
<h3>Archive size</h3>
<p id="sec-2-1">ilogs compresses the coding sessions by {parts['pairlogs'][0]:.1f}× and Wikipedia by
{parts['enwik8'][0]:.1f}×. Across the benchmark, ilogs archives use about {100*rows['zstd -19 --long'][0]/ratio:.0f}% as much space
as zstd archives. zstd unpacks a GB in under a second on 4 CPU cores (Table <a href="#tab-2">2</a>).</p>
{comparison(rows)}
<details class="more"><summary>Benchmark inputs &amp; timing estimates</summary>
<p>We tested the first roughly 1 MB from each of six long coding sessions in
<a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a> and eight slices of the
<a href="https://mattmahoney.net/dc/textdata.html">enwik8 Wikipedia corpus</a>. Wikipedia, OpenCode, Claude Code
and Codex each contribute a quarter of the benchmark weight. We use a geometric mean for compression ratios and an
arithmetic mean for times. Every ilogs {E(version)} archive in this comparison restored its input byte for byte.</p>
<p>We estimate times per billion bytes from smaller runs and calibrate the ilogs estimates against full-GB Wikipedia
runs. The original gptzip loop runs one model pass per token without batching. For tufazip v2 we used its published
implementation with online training. Its result here is for our mix of logs and Wikipedia.</p>
</details>

<h3>Zip &amp; unzip times</h3>
<p>On one H100, ilogs {E(version)} takes an estimated {duration(zip_s)} to zip a GB and {duration(unzip_s)} to unzip it.
That’s {v1_zip/zip_s:.0f}× faster to zip and {v1_unzip/unzip_s:.0f}× faster to unzip than our first GPU version,
at nearly the same compression ratio.{small_archive}</p>
<figure id="fig-3">
{ablation}
<figcaption><b>Fig. 3.</b> Unzip ablations: how model &amp; archive choices change unzip time per GB &amp; compression ratio
for selected ilogs versions on one H100.
<div class="sub">Points along each line vary the segment length. Hover over a point for its compression ratio and times,
or over a legend entry to bring its line to the front.</div></figcaption>
</figure>
<figure id="fig-4">
{toggle}
<figcaption><b>Fig. 4.</b> Compression ratio against estimated time per GB for every compressor; the buttons switch
between zip + unzip, zip &amp; unzip time.
<div class="sub">Higher points mean smaller archives; farther left means faster, on a log scale. Points along each
ilogs line vary the segment length. Times are for one H100 (neural; the ilogs jobs also had 16 logical CPUs, 8 physical cores) or 8 logical CPUs, 4 physical cores (classical, slurm jobs 2653597 &amp; 2653900).</div></figcaption>
</figure>

<h3>Reading GPU archives on a Mac</h3>
<p>An M5 Max MacBook recovered all 331 files written on an H100 with ilogs v19.5 at 8K (byte for byte the archives of {E(version)}), including 266 coding sessions
and 65 Wikipedia files. Estimated Mac unzip time was 3.1 hours per GB.</p>

<details class="more"><summary>Computational cost</summary><p>This comparison reuses existing benchmark runs.</p></details>
<details class="more"><summary>Reproducibility</summary><p>For the comparison in Table <a href="#tab-2">2</a>, we use
{segment_k}K segments for {E(version)} and 8K segments for the stock model. Each method gets the same input bytes.
Our GB estimates include one model load and the time to finish the last batch. When an 8K run has too few segments
to fill the GPU, we estimate its steady decoding rate from the 4K run. For 10 MB archives, we interpolate between
small-archive measurements and runs of roughly 64 MiB, counting model load once.</p></details>
</article>
<script>
function revealFigure() {{
  const target = document.getElementById(location.hash.slice(1));
  const details = target?.closest("details");
  if (details && !details.open) {{
    details.open = true;
    target.scrollIntoView();
  }}
}}
addEventListener("hashchange", revealFigure);
revealFigure();
</script>
</body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", help="Benchmark series key to feature. Defaults to the release highlighted in the benchmark overview.")
    parser.add_argument("--segment-k", type=int, default=8, help="Featured segment length in units of 1,024 events (default: 8).")
    args = parser.parse_args()
    OUT.write_text(page(args.series, args.segment_k), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "reports" / "make_index.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
