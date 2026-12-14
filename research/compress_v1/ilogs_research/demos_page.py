"""The demo page research/compress_v1/demos.html from data/benchmarks/results/demos/demos.json (ilogs_research.demos run).
Fig. 1 a dot plot of compression ratio per text (classical in gray, ilogs in blue), Tables 1-2 ratios and times, Fig. 2 the
bits-per-token heatmaps (one blue ramp, light = cheap). Run from research/compress_v1: .venv/bin/python -m ilogs_research.demos page
"""
import html
import json
import math
from pathlib import Path

from ilogs_research.demos import BLOG_URL, OUT, RES

E = html.escape
GRAY, GRAY_D = "#a3a9b0", "#6e7781"  # classical: gzip / xz / zstd ticks, paq8px -8 dot
BLUE, BLUE_D = "#1c7ed6", "#0f4a96"  # ilogs (the post's blue), ilogs --long
CLASS = ("gzip -9", "xz -9e", "zstd -19")
ORDER = CLASS + ("paq8px -8", "ilogs", "ilogs --long")
# Fig. 2's sequential ramp (the dataviz reference blue, steps 100 to 650), by bits per token at about the 25th to 90th
# percentiles of the three passages; below 1 bit: no fill. White text on the three darkest steps.
BINS = ((1, "#cce3fd"), (2, "#9dc8f7"), (3.5, "#84b9f3"), (5, "#519ced"), (7, "#257de0"), (9.5, "#1b64be"), (12, "#0f4a96"))
DARK = {"#257de0", "#1b64be", "#0f4a96"}


def ratio(t, r):
    return t["bytes"] / r["bytes"]


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def dd(d, nd=1):
    if abs(d) < 0.5 * 10 ** -nd:
        return ""
    return f' <span class="dd {"pos" if d > 0 else "neg"}">({d:+.{nd}f})</span>'


def fig_ratio(T, R):
    """Dot plot: one row per text; gzip / xz / zstd as gray ticks, paq8px -8 a gray dot, ilogs and ilogs --long blue dots, a
    thin line from paq8px to ilogs --long (the gain over the best classical compressor). Native <title> tooltips."""
    W, L, Rm, top, rh = 900, 330, 24, 22, 42
    H = top + rh * len(T) + 46
    xmax = math.ceil(max(ratio(t, R[t["key"]][n]) for t in T for n in ORDER) + 0.5)
    X = lambda v: L + (W - L - Rm) * v / xmax  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Compression ratio per text and compressor" '
         f'style="max-width:{W}px;font:13px Lato,system-ui,sans-serif">']
    for v in range(0, xmax + 1, 2 if xmax <= 24 else 5):
        o.append(f'<line x1="{X(v):.1f}" y1="{top - 8}" x2="{X(v):.1f}" y2="{H - 44}" stroke="#eceef0"/>'
                 f'<text x="{X(v):.1f}" y="{H - 28}" text-anchor="middle" fill="#6e7781">{v}x</text>')
    o.append(f'<text x="{(L + W - Rm) / 2}" y="{H - 4}" text-anchor="middle" fill="#3d444d" font-size="14">'
             f'<tspan font-weight="700">Compression ratio</tspan> (original size / compressed size, higher is better)</text>')
    for i, t in enumerate(T):
        y = top + rh * i + rh / 2
        r = R[t["key"]]
        o.append(f'<text x="{L - 14}" y="{y - 2}" text-anchor="end" fill="#1f2328" font-weight="600">{E(t["title"])}</text>'
                 f'<text x="{L - 14}" y="{y + 13}" text-anchor="end" fill="#6e7781" font-size="11.5">{t["bytes"] / 1000:,.0f} KB · {E(t["note"])}</text>')
        o.append(f'<line x1="{X(ratio(t, r["paq8px -8"])):.1f}" y1="{y}" x2="{X(ratio(t, r["ilogs --long"])):.1f}" y2="{y}" stroke="{BLUE}" stroke-opacity=".35" stroke-width="2"/>')
        for n in ORDER:
            v, m = ratio(t, r[n]), r[n]
            tip = (f'{t["title"]} · {n}: ratio {v:.2f}x ({m["bytes"]:,} bytes) · zip {m["zip_s"]:.2f} s · unzip {m["unzip_s"]:.2f} s'
                   + ("" if m["exact"] else " · ROUND TRIP FAILED"))
            if n in CLASS:
                o.append(f'<g><title>{E(tip)}</title><line x1="{X(v):.1f}" y1="{y - 8}" x2="{X(v):.1f}" y2="{y + 8}" stroke="{GRAY}" stroke-width="3" stroke-linecap="round"/>'
                         f'<rect x="{X(v) - 6:.1f}" y="{y - 12}" width="12" height="24" fill="transparent"/></g>')
            else:
                c = {"paq8px -8": GRAY_D, "ilogs": BLUE, "ilogs --long": BLUE_D}[n]
                o.append(f'<g class="dot"><title>{E(tip)}</title><circle cx="{X(v):.1f}" cy="{y}" r="6.5" fill="{c}" stroke="#fff" stroke-width="2"/>'
                         f'<circle cx="{X(v):.1f}" cy="{y}" r="12" fill="transparent"/></g>')
    o.append("</svg>")
    leg = "".join(f'<span><i style="background:{c}{";border-radius:2px;width:4px" if n == "classical" else ""}"></i>{E(n)}</span>'
                  for n, c in (("gzip -9, xz -9e, zstd -19", GRAY), ("paq8px -8", GRAY_D), ("ilogs", BLUE), ("ilogs --long", BLUE_D)))
    return f'<div class="legend">{leg}</div>' + "".join(o)


def table_ratio(T, R):
    rows = []
    for t in T:
        r = R[t["key"]]
        ref = ratio(t, r["paq8px -8"])
        cells = "".join(f'<td{" class=refc" if n == "paq8px -8" else ""}>{ratio(t, r[n]):.2f}{dd(ratio(t, r[n]) - ref, 2) if n not in CLASS + ("paq8px -8",) else ""}</td>' for n in ORDER)
        rows.append(f'<tr><td>{E(t["title"])}</td>{cells}</tr>')
    gm = {n: gmean([ratio(t, R[t["key"]][n]) for t in T]) for n in ORDER}
    cells = "".join(f'<td>{gm[n]:.2f}{dd(gm[n] - gm["paq8px -8"], 2) if n in ("ilogs", "ilogs --long") else ""}</td>' for n in ORDER)
    rows.append(f'<tr class="mean"><td>Geometric mean</td>{cells}</tr>')
    head = "".join(f"<th>{E(n)}</th>" for n in ORDER)
    return f'<table id="tab-1"><caption><b>Table 1.</b> Compression ratio (original bytes / compressed bytes, higher is better) of each text with each compressor. In parentheses: the change from paq8px -8, the strongest classical compressor (blue higher, red lower). Every round trip restored its input exactly{"" if all(m["exact"] for r in R.values() for m in r.values()) else " EXCEPT where noted"}. Hover over Fig. <a href="#fig-1">1</a> for byte counts.</caption><thead><tr><th>Text</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def table_time(T, R, meta):
    rows = []
    for t in T:
        r = R[t["key"]]
        rows.append(f'<tr><td>{E(t["title"])}</td>' + "".join(f'<td>{r[n]["zip_s"]:.2f}</td><td>{r[n]["unzip_s"]:.2f}</td>' for n in ORDER) + "</tr>")
    head1 = "".join(f'<th colspan=2 class="cg">{E(n)}</th>' for n in ORDER)
    head2 = "<th>zip</th><th>unzip</th>" * len(ORDER)
    hw = f'{meta.get("gpu") or "GPU"} for ilogs; {meta.get("cpu") or "CPU"} for the others (one process each)'
    return (f'<table id="tab-2" class="time"><caption><b>Table 2.</b> Zip & unzip wall time in seconds, measured separately, one run each, on one machine in one job ({E(hw)}). '
            f'ilogs is timed through its Python API with the model already loaded (a warm-up call first), so the times include tokenizing, coding & the CRC check but not the one-time load of a few seconds; the classical tools are timed as processes.</caption>'
            f'<thead><tr><th rowspan=2>Text</th>{head1}</tr><tr>{head2}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def color(b):
    c = None
    for lo, col in BINS:
        if b >= lo:
            c = col
    return c


def heat(H):
    """One panel per passage: every token on its bits-per-token color, hover for the token and its bits."""
    out = []
    for key, title, toks in H:
        bs = [b for _, b in toks if b is not None]
        mean = sum(bs) / len(bs)
        spans = []
        for piece, b in toks:
            if b is None:
                spans.append(f'<span class="t first" title="first token: no context, not scored">{E(piece)}</span>')
                continue
            c = color(b)
            style = f' style="background:{c}{";color:#fff" if c in DARK else ""}"' if c else ""
            spans.append(f'<span class="t"{style} title="{E(repr(piece))}: {b:.2f} bits">{E(piece)}</span>')
        cls = "mono" if key == "agent" else "prose"
        cols = [None] + [c for _, c in BINS]  # share of tokens per bin: a stacked bar under the header, the same scale as the text
        n = [0] * len(cols)
        for b in bs:
            n[cols.index(color(b))] += 1
        labs = ["under 1 bit"] + [f"{lo:g}+ bits" for lo, _ in BINS]
        bar = "".join(f'<span style="width:{100 * k / len(bs):.2f}%;background:{c or "#fff"}" title="{100 * k / len(bs):.0f}% of tokens: {labs[i]}"></span>'
                      for i, (c, k) in enumerate(zip(cols, n)) if k)
        bar = f'<div class="dist"><span class="dl">{100 * n[0] / len(bs):.0f}% under 1 bit</span><div class="db">{bar}</div></div>'
        out.append(f'<div class="hm"><div class="hmh"><b>{E(title)}</b><span>{len(toks)} tokens · <b>{mean:.2f}</b> bits per token on average</span></div>'
                   f'{bar}<div class="hmt {cls}">{"".join(spans)}</div></div>')
    lab = ["&lt; 1"] + [f"{lo:g}+" for lo, _ in BINS]
    sw = ['<span class="sw" style="background:#fff;border:1px solid #d0d7de"></span>'] + [f'<span class="sw" style="background:{c}"></span>' for _, c in BINS]
    legend = '<div class="hleg"><span class="hl">Bits per token</span>' + "".join(f"<span class=\"li\">{s}{l}</span>" for s, l in zip(sw, lab)) + "</div>"
    return legend + "".join(out)


CSS = """figure video{display:block;width:100%;max-width:960px;margin:0 auto;border:1px solid var(--border);border-radius:8px;background:#fbfaf7}

body{font-family:Lato,system-ui,sans-serif}
.legend{display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.85rem;color:#3d444d;margin:.4rem 0 .2rem}
.legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:.35rem;vertical-align:-1px}
svg .dot:hover circle:first-of-type{r:8.5}
table{margin:1rem 0;font-size:.85rem} table caption{caption-side:top;text-align:left;color:var(--text-2);padding-bottom:.4rem}
table td,table th{padding:.25rem .55rem;text-align:right;white-space:nowrap} table td:first-child,table th:first-child{text-align:left}
td.refc{background:rgba(110,119,129,.09)} tr.mean td{font-weight:600;border-top:1px solid var(--border)}
table.time th.cg{text-align:center;border-bottom:1px solid var(--border)}
table.time td:nth-child(2n+2),table.time th.cg{border-left:1px solid var(--border)}
.dd{font-size:.9em} .dd.pos{color:#1c7ed6} .dd.neg{color:#e03131}
.hleg{display:flex;flex-wrap:wrap;gap:.7rem;align-items:center;font-size:.82rem;color:#3d444d;margin:.6rem 0}
.hleg .hl{font-weight:700;margin-right:.2rem} .hleg .sw{display:inline-block;width:18px;height:12px;border-radius:2px;margin-right:.3rem;vertical-align:-2px}
.hm{border:1px solid var(--border);border-radius:8px;margin:.9rem 0;overflow:hidden}
.hmh{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;padding:.45rem .8rem;background:#f6f8fa;border-bottom:1px solid var(--border);font-size:.88rem}
.hmh span{color:#57606a}
.dist{display:flex;align-items:center;gap:.7rem;padding:.4rem .8rem;border-bottom:1px solid var(--border);font-size:.8rem;color:#57606a}
.dist .dl{width:8.5rem;flex:none} .dist .db{flex:1;display:flex;height:12px;border:1px solid #d0d7de;border-radius:3px;overflow:hidden}
.dist .db span{display:block;height:100%} .dist .db span+span{box-shadow:inset 1px 0 #fff}
.hmt{padding:.7rem .8rem;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.75}
.hmt.prose{font-size:.95rem} .hmt.mono{font:12.5px/1.75 ui-monospace,Menlo,monospace}
.hmt .t{border-radius:2px;padding:1px 0} .hmt .t:hover{outline:2px solid #1f2328;outline-offset:0}
.hmt .first{outline:1px dashed #a3a9b0}
"""


def video_seconds(path):
    """A video's length in seconds, from ffmpeg's header line (imageio-ffmpeg's binary)."""
    import re as _re
    import subprocess
    import imageio_ffmpeg
    err = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", path], capture_output=True, text=True).stderr
    h, m, sec = _re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return 3600 * int(h) + 60 * int(m) + float(sec)


def page():
    d = json.loads(RES.read_text())
    T, R = d["texts"], d["results"]
    by = {t["key"]: t for t in T}
    gm = {n: gmean([ratio(t, R[t["key"]][n]) for t in T]) for n in ORDER}
    a = R["alice"]
    al = ratio(by["alice"], a["ilogs"]), ratio(by["alice"], a["paq8px -8"]), ratio(by["alice"], a["gzip -9"])
    post = ratio(by["post"], R["post"]["ilogs"]), ratio(by["post"], R["post"]["paq8px -8"])
    ag = ratio(by["agent"], R["agent"]["ilogs"]), ratio(by["agent"], R["agent"]["paq8px -8"])
    import re
    hm, cheap, syn, wrd = {}, {}, {}, {}
    for k, _, t in d["heatmap"]:
        b = [(p, x) for p, x in t if x is not None]
        hm[k] = sum(x for _, x in b) / len(b)
        cheap[k] = 100 * sum(1 for _, x in b if x < 1) / len(b)  # share of tokens under 1 bit
        sy = [x for p, x in b if re.fullmatch(r"[\W_]+", p)]  # punctuation, quotes, escapes & spaces only
        wo = [x for p, x in b if not re.fullmatch(r"[\W_]+", p)]
        syn[k], wrd[k] = sum(sy) / len(sy), sum(wo) / len(wo)
    books = [t for t in T if t["key"] not in ("post", "agent")]
    bk = gmean([ratio(t, R[t["key"]]["ilogs"]) / ratio(t, R[t["key"]]["paq8px -8"]) for t in books])
    from ilogs_research.demo_video import DATA as VDATA  # the video's opening: model bits against 8 bits per character
    vt = json.loads(VDATA.read_text())["tokens"]
    from ilogs_research.cli_demo import DATA as CDATA  # Video 2: the recorded command-line session
    cs = json.loads(CDATA.read_text())
    st = {x["cmd"]: x for x in cs["steps"]}
    cl = dict(before=cs["steps"][0]["bytes"]["alice.txt"], after=st["ilogs --rm alice.txt"]["bytes"]["alice.txt.ilog"], gpu=cs["gpu"],
              zip=st["ilogs --rm alice.txt"]["s"], unzip=st["ilogs --decompress alice.txt.ilog"]["s"], total=video_seconds("media/alice_cli.mp4"), total_job=sum(x["s"] for x in cs["steps"]))
    assert cs["exact"]
    from ilogs_research import fig1_video as f1  # Video 3: speedups of the top main-model point over four baselines, as Fig. 1
    f1t, f1b = f1.times()
    f1n = ["paq8px -8", "Yan et al. with Qwen2.5-7B", "tufazip v2", "llama-zip with Llama-3.1-8B (its fastest model)"]
    f1s = ", ".join(f"{f1.fmt(b / f1t)} faster than {n}" for n, b in zip(f1n, f1b))
    from ilogs_research import report_00 as r00
    f1y = {p["src"]: p["y"] for p in r00.data(None, 8)[4]}[tuple(f1.TOP[1])]
    from ilogs_research.demo_video_render import headline
    hd = headline()  # the blog post's 1 GB numbers, as shown in the video
    vr = 8 * sum(len(t["t"]) for t in vt) / sum(t["bits"] for t in vt if t["bits"] is not None)
    body = f"""<nav class=topnav><a href="{BLOG_URL}">&larr; Blog post</a></nav>
<h1>ilogs demos: books, a new text & an agent log</h1>
<p class=box><b>Summary.</b> We compressed four short Project Gutenberg books, the text of our blog post & one coding-agent session with
gzip, xz, zstd, paq8px & ilogs. ilogs compresses <i>Alice's Adventures in Wonderland</i> {al[0]:.1f}x ({al[1]:.1f}x for paq8px -8, {al[2]:.1f}x for gzip),
& the four books {bk:.2f}x better than paq8px -8 on average. The books are famous, so the model may have seen them, but the gain holds on our
blog post, written after the model was trained: {post[0]:.1f}x against {post[1]:.1f}x for paq8px -8. The coding-agent session compresses best, {ag[0]:.1f}x
({ag[1]:.1f}x for paq8px -8): in Fig. <a href="#fig-2">2</a>, {cheap["agent"]:.0f}% of its tokens cost under one bit, against {cheap["alice"]:.0f}% for Alice & {cheap["post"]:.0f}% for the post.
Every round trip was exact. Generated {d["date"]} ET.</p>
<ul class=lead>
<li><b>Texts.</b> The books as downloaded from <a href="https://www.gutenberg.org/">Project Gutenberg</a> (plain text, licence header included);
the reader-visible text of the <a href="{BLOG_URL}">blog post</a>; one session of the <a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a> benchmark sample (JSONL), which the model never trained on.</li>
<li><b>Compressors.</b> gzip -9, xz -9e, zstd -19, paq8px -8 (the strongest classical compressor in the blog post) & ilogs through its Python API with the
default model (<a href="https://huggingface.co/imodels/ilogs-lm">ilogs-lm</a>) & the long-window model (<a href="https://huggingface.co/imodels/ilogs-lm-long">ilogs-lm-long</a>, <code>--long</code>).</li>
</ul>

<figure id=video-1><video controls playsinline muted preload=metadata poster="media/alice_poster.png" src="media/alice_ilogs.mp4"></video>
<figcaption><b>Video 1.</b> ilogs in 34 s. It opens with the headline result: 1 GB of agent logs & Wikipedia (1/4 & 3/4) zipped & unzipped in
{hd["il"][1]:.0f} min on one H100 at a {hd["il"][0]:.1f}x ratio, against {hd["paq"][1] / 60:.1f} h for paq8px -8 ({hd["paq"][0]:.1f}x) & {hd["ts"][1] / 60:.0f} h for
the LLM compressor <a href="https://bellard.org/ts_zip/">ts_zip</a> ({hd["ts"][0]:.1f}x), as in the <a href="{BLOG_URL}">blog post</a>'s Fig. 1. Then one example:
the released model reads the first page of <i>Alice's Adventures in Wonderland</i>, showing its five top guesses & the bits each token costs
(the scale of Fig. <a href="#fig-2">2</a>); the model's bits alone make that page {vr:.1f}x smaller, & the whole book's archive, which also packs
token pairs & side streams, is {al[0]:.1f}x smaller (Table <a href="#tab-1">1</a>). Made by <code>ilogs_research.demo_video</code>.</figcaption></figure>

<figure id=video-2><video controls playsinline muted preload=metadata poster="media/alice_cli_poster.png" src="media/alice_cli.mp4"></video>
<figcaption><b>Video 2.</b> The command line on the same book ({cl["total"]:.0f} s), trimmed to its title & story (no Project Gutenberg
header, contents or license), with a short green note beside each output on what it shows: <code>ls -lh</code> & <code>head</code>, <code>ilogs --rm alice.txt</code>
to zip it (the original is deleted once the archive checks out), the archive's size, <code>ilogs --decompress</code>, then the same lines
again: {cl["before"]:,} bytes to {cl["after"]:,} ({cl["before"] / cl["after"]:.1f}x smaller), restored byte for byte (checked against the
original). A real session on one {E(cl["gpu"])}, replayed with its recorded output, except that <code>ls -lh</code> lines show only the size &
name. The zip ({cl["zip"]:.1f} s) & unzip ({cl["unzip"]:.1f} s)
waits, which include loading the model, play 2x faster (marked in the window). Made by <code>ilogs_research.cli_demo</code>.</figcaption></figure>

<figure id=video-3><video controls playsinline muted preload=metadata poster="media/fig1_speedup_poster.png" src="media/fig1_speedup.mp4"></video>
<figcaption><b>Video 3.</b> The <a href="{BLOG_URL}">blog post</a>'s Fig. 1 ({video_seconds("media/fig1_speedup.mp4"):.0f} s): compression ratio against zip + unzip
time for 1 GB on one H100 (log scale). The top point of the main model's curve (32K-event segments: {f1y:.1f}x in {f1t / 60:.1f} min)
gets a pink border, & a dashed line at its ratio sweeps right. At each of four baselines a line drops (or rises) to the point, its border turns pink & a label gives how
many times faster ilogs zips & unzips 1 GB: {f1s}. Speedup = baseline zip + unzip time / ilogs zip + unzip time, both as plotted in Fig. 1.
Voyage AI logo bottom right. Made by <code>ilogs_research.fig1_video</code> from the built post.</figcaption></figure>

<h2 id=sec-1>1. Compression ratio of each text</h2>
<figure id=fig-1>{fig_ratio(T, R)}<figcaption><b>Fig. 1.</b> Compression ratio of each text with each compressor (higher is better). Gray: classical compressors,
with ticks for gzip, xz & zstd & a dot for paq8px -8; blue: ilogs & its long-window model. The thin line runs from paq8px -8 to the long-window model.
Hover over a mark for its ratio, byte count & times.</figcaption></figure>
{table_ratio(T, R)}
<details class=more><summary>Zip & unzip times (Table <a href="#tab-2">2</a>)</summary>{table_time(T, R, d)}</details>

<h2 id=sec-2>2. Where the bits go</h2>
<p>An arithmetic coder spends about -log<sub>2</sub>&nbsp;p bits on a token the model gives probability p, so a confident model makes a short
file. Fig. <a href="#fig-2">2</a> colors each token by those bits, as the released model computes them in its exact integer form: light tokens are
nearly free & dark ones carry the information. In all three passages, word endings & common phrases are light, while names, numbers & new ideas
are dark. Alice costs {hm["alice"]:.1f} bits per token on average against {hm["post"]:.1f} for the blog post, which the model cannot have seen, so
familiarity helps but does not make the book free. The agent log's syntax is the cheapest text here: its quotes, brackets, escapes & spaces average
{syn["agent"]:.1f} bits per token against {wrd["agent"]:.1f} for its words, & {cheap["agent"]:.0f}% of its tokens cost under one bit.</p>
<figure id=fig-2>{heat(d["heatmap"])}<figcaption><b>Fig. 2.</b> Bits the coder spends on each token of three passages (first 1,400 characters of each), from the
released default model in integer arithmetic, each passage coded from its first token (outlined, not scored) with only the passage as context. Darker
is more bits; hover over a token for its exact cost. The archive also packs common token pairs & moves repeats & IDs to side streams, which this view leaves out.</figcaption></figure>

<h2 id=sec-3>3. Link preview</h2>
<figure id=fig-3><img src="media/og_card.png" alt="The blog post's link card: Fig. 1" style="display:block;width:100%;max-width:900px;margin:0 auto;border:1px solid var(--border);border-radius:8px">
<figcaption><b>Fig. 3.</b> The image X, LinkedIn & Slack show for a link to the <a href="{BLOG_URL}">blog post</a> (1200 x 630, X's large card): the
post's Fig. 1 without its caption, rendered from the built post by <code>ilogs_research.og_card</code>.
X overlays the post's title on the card's bottom left, so that strip stays empty.</figcaption></figure>

<details class=more><summary>Computational cost</summary><p>One job on one H100 (job {d.get("job")}, {E(str(d.get("host")))}): the classical compressors on the CPU
& both ilogs models on the GPU over {sum(t["bytes"] for t in T) / 1e6:.1f} MB, plus the three heatmap passages; a few minutes in all.
Video 1's token guesses: one H100 for under a minute. Video 2's session: one H100 for {cl["total_job"]:.0f} s. Frames render on the CPU with Playwright.</p></details>
<details class=more><summary>Reproducibility</summary><pre class=prompt>In /data/chandan.singh/misc/ilogs/research/compress_v1, rebuild the ilogs demo page (demos.html).
Inputs: Project Gutenberg books 11, 5200, 1342 & 2701 (https://www.gutenberg.org/cache/epub/N/pgN.txt) saved as
/data20/chandan.singh/data/gutenberg/{{alice,metamorphosis,pride_and_prejudice,moby_dick}}.txt; the blog post's text (index.html, prose only);
data/pairlogs/sample/entire-16081664a17650a2.jsonl. Run slurm_scripts/il00_demos.sh (one H100: ilogs_research/demos.py run, which times
gzip -9, xz -9e, zstd -19, paq8px -8 and ilogs.compress / ilogs.decompress with both released coders, zip and unzip separately, checks every
round trip, and scores three 1,400-character passages with ilogs.engine.intv3_ref.IntV3 to get per-token bits), then
.venv/bin/python -m ilogs_research.demos page (ilogs_research/demos_page.py) to write demos.html from
data/benchmarks/results/demos/demos.json. Render it with Playwright and check the figures.
Videos: python -m ilogs_research.demo_video data (one GPU) then render (Video 1, media/alice_ilogs.mp4); sbatch slurm_scripts/il00_cli_demo.sh
(records the real command-line session to data/benchmarks/results/demos/alice_cli.json) then python -m ilogs_research.cli_demo render
(Video 2, media/alice_cli.mp4); python -m ilogs_research.fig1_video after building index.html (Video 3, media/fig1_speedup.mp4). Link card: python -m ilogs_research.og_card after building index.html (media/og_card.png).</pre></details>"""
    html_ = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ilogs demos</title><link rel=stylesheet href="reports/theme.css"><style>{CSS}</style></head><body><main>{body}</main></body></html>"""
    OUT.write_text(html_)
    print("wrote", OUT)
