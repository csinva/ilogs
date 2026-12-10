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
        if kind.startswith("v16") and label.startswith("v16") and len(d) == len(P):
            add(f"ilogs-gpu-{label.replace(' ', ', ')} segments", "gb", d)
            gb[label] = dict(pts[f"ilogs-gpu-{label.replace(' ', ', ')} segments"], col=L.COL.get(kind, "#888"), model=label.split(" ")[0],
                             seg=int(label.split(" ")[1].rstrip("K")) * 1024)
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
    path = path_points(L, P, pts["ilogs-gpu-v1"])
    for lab, short, ml, what in (("v16.8 8K", "v16.8", "", "one archive per GB, per-archive norm gains, 256-token windows"),
                                 ("v16.8-l18 8K", "l18", "today", "18 layers (two dropped, healed)")):
        if lab in gb:
            path.append(dict(name="ilogs-gpu-" + lab.replace(" 8K", "-s8k"), short=short, label=ml, what=what, unzip=gb[lab]["unzip"], ratio=gb[lab]["ratio"]))
    import json
    mac = min(r["hours_per_gb"] for r in json.load(open(L.MACGB))["runs"] if r["version"].startswith("ilogs-gpu-v16.8-l18"))
    return dict(pts=pts, fast=fast, best=best, gb=gb, path=path, mac=mac, small={k: (gm(v), min(v), max(v), len(v)) for k, v in small.items() if v},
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
                      "compression ratio (higher is better)", d["tick"], 2, H=490) for k in ("zip", "unzip")]
    leg = "".join(f'<span style="display:inline-flex;align-items:center;gap:5px;margin-right:16px;font-size:13px;color:var(--text-2)">'
                  f'<i style="width:10px;height:10px;border-radius:50%;background:{c};display:inline-block"></i>{k}</span>'
                  for k, c in (("classical compressors, 8 CPU cores", col["classical"]), ("gptzip&rsquo;s loop, Qwen3-0.6B-Base, one H100", col["gptzip"]),
                               ("ilogs-gpu-v1: stock Qwen3-0.6B-Base in vLLM, one H100", col["v1"]), ("ilogs today, one H100", col["gb"])))
    ins = [fig_inset(d, k) for k in ("zip", "unzip")]
    seen = {}
    for g in d["gb"].values():
        seen.setdefault(g["model"], g["col"])
    leg2 = "".join(f'<span style="display:inline-flex;align-items:center;gap:4px;margin-right:12px;font-size:12px;color:var(--text-2)">'
                   f'<i style="width:14px;height:2px;background:{c};display:inline-block"></i>{E(m)}</span>' for m, c in seen.items())
    return (f'<div style="margin:.2rem 0">{leg}</div><div style="display:flex;gap:12px">' +
            "".join(f'<div style="flex:1 1 0;min-width:0;position:relative">{p}<div class=inset>{i}</div></div>' for p, i in zip(panels, ins)) +
            f'</div><div style="margin:.3rem 0 0;font-size:12px;color:var(--text-3)">Insets, ilogs versions on a linear time axis '
            f'(one line per model, dots at 32K, 16K and 8K-token segments): {leg2}</div>')


def fig_inset(d, key):
    """Inset of Fig. 2: the v16 GB-archive points on a linear time axis (zip: minutes, unzip: hours), one line per model."""
    G = list(d["gb"].values())
    div, unit = (60, "min") if key == "zip" else (3600, "h")
    xs = [g[key] / div for g in G]; ys = [g["ratio"] for g in G]
    W, H, L0, R0, T0, B0 = 210, 156, 34, 14, 19, 27
    x0, x1 = math.floor(min(xs) * 0.95), math.ceil(max(xs) * 1.03)
    y0, y1 = math.floor(min(ys) * 10 - 1) / 10, math.ceil(max(ys) * 10 + 1) / 10
    X = lambda v: L0 + (v - x0) / (x1 - x0) * (W - L0 - R0)
    Y = lambda v: T0 + (y1 - v) / (y1 - y0) * (H - T0 - B0)
    o = [f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="5" fill="var(--surface-0)" stroke="var(--border)"/>',
         f'<text x="{L0}" y="12" font-size="11" font-weight="600" fill="var(--text-2)">ilogs, linear scale</text>']
    xstep = next(s for s in (1, 2, 5, 10, 15, 20, 30) if (x1 - x0) / s <= 4)
    for v in range(int(math.ceil(x0 / xstep) * xstep), int(x1) + 1, xstep):
        o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T0}" y2="{H - B0}" stroke="var(--track)"/>'
                 f'<text x="{X(v):.1f}" y="{H - B0 + 11}" text-anchor="middle" font-size="10" fill="var(--text-3)">{v} {unit}</text>')
    v = y0
    while v <= y1 + 1e-9:
        if round(v * 10) % 2 == 0:
            o.append(f'<line x1="{L0}" x2="{W - R0}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                     f'<text x="{L0 - 3}" y="{Y(v) + 3:.1f}" text-anchor="end" font-size="10" fill="var(--text-3)">{v:.1f}x</text>')
        v = round(v + 0.1, 1)
    o.append(f'<text x="{(L0 + W - R0) / 2}" y="{H - 4}" text-anchor="middle" font-size="10" fill="var(--text-3)">{key} time per GB</text>')
    by = {}
    for g in G:
        by.setdefault(g["model"], []).append(g)
    for m, gs in by.items():
        gs.sort(key=lambda g: -g["seg"])
        if len(gs) > 1:
            o.append(f'<polyline fill="none" stroke="{gs[0]["col"]}" stroke-width="1.5" points="' +
                     " ".join(f'{X(g[key] / div):.1f},{Y(g["ratio"]):.1f}' for g in gs) + '"/>')
        for g in gs:
            tip = f'{m}, {g["seg"] // 1024}K segments: ratio {g["ratio"]:.2f}, zip {hours(g["zip"])}, unzip {hours(g["unzip"])} per GB'
            o.append(f'<circle cx="{X(g[key] / div):.1f}" cy="{Y(g["ratio"]):.1f}" r="3.2" fill="{g["col"]}" stroke="var(--surface-0)">'
                     f'<title>{E(tip)}</title></circle>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="inset: ilogs versions, linear {key} time" style="font-family:system-ui,sans-serif">{"".join(o)}</svg>'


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


# ---- diagrams (inline SVG, theme colours; hover a part for its detail) ----
ARROW = ('<defs><marker id="{id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker></defs>')


def _svg(W, H, label, body):
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(label)}" '
            f'style="max-width:{W}px;font:12px system-ui,sans-serif">{body}</svg>')


def _box(x, y, w, h, title, sub, tip, hl=False):
    fill = "var(--callout)" if hl else "var(--surface-0)"
    s = (f'<g><title>{E(tip)}</title><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="var(--border)"/>'
         f'<text x="{x + w / 2}" y="{y + (h / 2 - 3 if sub else h / 2 + 4)}" text-anchor="middle" font-weight="600" fill="var(--text-1)">{E(title)}</text>')
    if sub:
        s += f'<text x="{x + w / 2}" y="{y + h / 2 + 13}" text-anchor="middle" font-size="11" fill="var(--text-2)">{E(sub)}</text>'
    return s + "</g>"


def _arrow(x1, y1, x2, y2, mid="a0", c="var(--text-3)"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="2" marker-end="url(#{mid})"/>'


def fig_how():
    """Fig. 1: zip runs the model once over the text; unzip runs it once per token, feeding each decoded token back in."""
    W, H, w, h = 800, 250, 136, 50
    xs = [6, 168, 330, 492, 654]
    o = [ARROW.format(id="a0", c="var(--text-3)"), ARROW.format(id="a1", c="var(--accent)"),
         '<text x="6" y="16" font-weight="600" fill="var(--text-1)">Zip</text>',
         '<text x="6" y="146" font-weight="600" fill="var(--text-1)">Unzip</text>']
    zip_ = [("text", "1 GB of logs", "the input bytes"), ("tokens", "token ids", "the tokenizer splits the text into token ids"),
            ("model", "all tokens at once", "one forward pass scores every token of a segment, as in training"),
            ("probabilities", "of each real token", "the probability the model gave to the token that actually came next"),
            ("arithmetic coder", "-> bits", "a token with probability p costs about log2(1/p) bits")]
    for i, (t, s, tip) in enumerate(zip_):
        o.append(_box(xs[i], 26, w, h, t, s, tip, hl=t in ("model", "arithmetic coder")))
        if i:
            o.append(_arrow(xs[i] - 24, 51, xs[i] - 3, 51))
    unz = [("bits", "the archive", "the compressed bytes"), ("arithmetic decoder", "finds the token", "the decoder finds which token's interval holds the code value"),
           ("next token", "appended to text", "the recovered token, which is also the model's next input"),
           ("model", "one token per step", "the same weights as the encoder; one step per token, with a KV cache"),
           ("probabilities", "same as at zip", "bit-identical to the encoder's, or decoding fails (Sec. 4)")]
    for i, (t, s, tip) in enumerate(unz):
        o.append(_box(xs[i], 156, w, h, t, s, tip, hl=t in ("model", "arithmetic decoder")))
        if 0 < i < 4:
            o.append(_arrow(xs[i] - 24, 181, xs[i] - 3, 181))
    o.append(_arrow(xs[4] - 24, 181, xs[4] - 3, 181))
    o.append(f'<path d="M {xs[4] + w / 2} {156 + h} L {xs[4] + w / 2} 234 L {xs[1] + w / 2} 234 L {xs[1] + w / 2} {158 + h}" fill="none" '
             'stroke="var(--accent)" stroke-width="2" marker-end="url(#a1)"/>'
             f'<text x="{(xs[1] + xs[4] + w) / 2}" y="229" text-anchor="middle" fill="var(--accent)">repeat once per token</text>'
             f'<line x1="{xs[2] + w / 2}" y1="{26 + h + 2}" x2="{xs[3] + w / 2}" y2="154" stroke="var(--text-3)" stroke-dasharray="4 3"/>'
             f'<text x="{(xs[2] + xs[3]) / 2 + w / 2 + 12}" y="118" fill="var(--text-2)">same fixed weights</text>')
    return _svg(W, H, "how zip and unzip use the model", "".join(o))


def fig_segments():
    """Fig. 3: zip fills every position of a segment in one pass; unzip adds one token to every segment per GPU step."""
    W, H, n, rows, c = 780, 150, 14, 4, 15
    o = []
    for side, x0, title in ((0, 10, "Zip: one forward pass per segment"), (1, 400, "Unzip: one GPU step per token")):
        o.append(f'<text x="{x0}" y="16" font-weight="600" fill="var(--text-1)">{title}</text>')
        for r in range(rows):
            for j in range(n):
                done = side == 0 or j < 5
                cur = side == 1 and j == 5
                fill = "var(--bar)" if done else ("var(--accent)" if cur else "var(--track)")
                op = ' fill-opacity="0.85"' if done else ""
                tip = (f"segment {r + 1}, token {j + 1}: scored in the same pass" if side == 0 else
                       f"segment {r + 1}, token {j + 1}: " + ("decoded" if done else "decoded in the current step" if cur else "not decoded yet"))
                o.append(f'<rect x="{x0 + j * (c + 2) + 80}" y="{30 + r * (c + 4)}" width="{c}" height="{c}" rx="2" fill="{fill}"{op}>'
                         f'<title>{tip}</title></rect>')
            o.append(f'<text x="{x0 + 74}" y="{30 + r * (c + 4) + 12}" text-anchor="end" fill="var(--text-2)" font-size="11">segment {r + 1}</text>')
        o.append(f'<text x="{x0 + 80}" y="{30 + rows * (c + 4) + 14}" fill="var(--text-3)" font-size="11">'
                 + ("all positions known, scored together" if side == 0 else "step 6 decodes token 6 of every segment") + "</text>")
    o.append(f'<text x="400" y="{H - 8}" fill="var(--text-2)" font-size="11">In practice thousands of segments share each step.</text>')
    return _svg(W, H, "zip and unzip over segments", "".join(o))


def fig_path(d):
    """Fig. 4: estimated unzip hours per GB of each version at 8,192-token segments (log scale), milestones labelled."""
    P = d["path"]
    W, H, L0, R0, T0, B0 = 780, 290, 46, 12, 34, 52
    lo, hi = math.log(1.2 * 3600), math.log(24 * 3600)
    y = lambda s: T0 + (hi - math.log(s)) / (hi - lo) * (H - T0 - B0)
    step = (W - L0 - R0) / len(P)
    x = lambda i: L0 + step * (i + 0.5)
    o = []
    for t in (1.5, 2, 3, 5, 10, 20):
        yy = y(t * 3600)
        o.append(f'<line x1="{L0}" x2="{W - R0}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="var(--track)"/>'
                 f'<text x="{L0 - 5}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--text-3)" font-size="11">{t:g} h</text>')
    o.append(f'<text x="12" y="{(T0 + H - B0) / 2}" transform="rotate(-90 12 {(T0 + H - B0) / 2})" text-anchor="middle" '
             'fill="var(--text-3)" font-size="11">unzip time per GB (log)</text>')
    o.append('<polyline fill="none" stroke="var(--text-3)" stroke-width="1.5" points="' +
             " ".join(f"{x(i):.1f},{y(p['unzip']):.1f}" for i, p in enumerate(P)) + '"/>')
    for i, p in enumerate(P):
        hl = bool(p["label"])
        tip = f"{p['name']}: unzip {p['unzip'] / 3600:.1f} h per GB, ratio {p['ratio']:.2f}. {p['what']}"
        o.append(f'<g><title>{E(tip)}</title><circle cx="{x(i):.1f}" cy="{y(p["unzip"]):.1f}" r="{6 if hl else 4.5}" '
                 f'fill="{"var(--accent)" if hl else "var(--surface-0)"}" stroke="{"var(--accent)" if hl else "var(--text-3)"}" stroke-width="1.5"/></g>')
        o.append(f'<text x="{x(i):.1f}" y="{H - B0 + 16}" text-anchor="middle" font-size="11" fill="var(--text-2)">{E(p["short"])}</text>')
        if hl:
            up = p["short"] != "v6"
            ly = y(p["unzip"]) + (-12 if up else 20)
            anc = "start" if i == 0 else "end" if i == len(P) - 1 else "middle"
            xx = x(i) - 6 if i == 0 else x(i) + 4 if i == len(P) - 1 else x(i)
            o.append(f'<text x="{xx:.1f}" y="{ly:.1f}" text-anchor="{anc}" font-size="11" font-weight="600" fill="var(--text-1)">{E(p["label"])}</text>')
    o.append(f'<text x="{L0}" y="{H - 10}" fill="var(--text-3)" font-size="11">version (left to right in time); ratio rises from '
             f'{P[0]["ratio"]:.1f} (v1) to {P[-1]["ratio"]:.1f} (today)</text>')
    return _svg(W, H, "unzip time per GB by version", "".join(o))


def fig_determinism(d):
    """Fig. 5: why floats differ, the three fixes, and the devices that decode the integer model's archives bit for bit."""
    W, H = 780, 250
    o = [ARROW.format(id="a2", c="var(--text-3)"),
         '<text x="6" y="18" fill="var(--text-1)" font-weight="600">The problem</text>'
         '<text x="110" y="18" fill="var(--text-2)">floating-point sums depend on order: '
         '(0.1 + 0.2) + 0.3 = 0.6000000000000001 but 0.1 + (0.2 + 0.3) = 0.6</text>']
    steps = [("1. batch-invariant vLLM", "v1", "same bits at any batch size",
              "vLLM's batch-invariant mode fixes each kernel's summation order; decode steps 2.3x slower than stock"),
             ("2. fixed kernel tiles", "v8", "same bits for zip, unzip and drafts",
              "our Triton engine uses one tile shape and one attention order for every batch: 0 of 2,404 rows differ"),
             ("3. integer model", "v12 onward", "same bits on any device",
              "int8 matrix multiplies, int8 K/V, integer softmax and CDF; integer sums are exact in any order")]
    xs = [6, 268, 530]
    for i, (t, v, s, tip) in enumerate(steps):
        o.append(f'<g><title>{E(tip)}</title><rect x="{xs[i]}" y="40" width="244" height="66" rx="6" '
                 f'fill="{"var(--callout)" if i == 2 else "var(--surface-0)"}" stroke="var(--border)"/>'
                 f'<text x="{xs[i] + 12}" y="62" font-weight="600" fill="var(--text-1)">{E(t)}</text>'
                 f'<text x="{xs[i] + 232}" y="62" text-anchor="end" font-size="11" fill="var(--text-3)">{E(v)}</text>'
                 f'<text x="{xs[i] + 12}" y="88" fill="var(--text-2)">{E(s)}</text></g>')
        if i:
            o.append(_arrow(xs[i] - 17, 73, xs[i] - 3, 73, "a2"))
    o.append('<text x="6" y="140" fill="var(--text-1)" font-weight="600">Decodes the H100&#8217;s archives bit for bit</text>')
    dev = [("H100", "CUDA engine"), ("Linux CPU", "int64 reference"), ("MacBook CPU", "Apple M5 Max"),
           ("MacBook MPS", "PyTorch, Apple GPU"), ("MacBook Metal", f"our kernels, {d['mac']:.0f} h per GB")]
    for i, (t, s) in enumerate(dev):
        x0 = 6 + i * 155
        o.append(f'<g><title>{E(t)}: {E(s)}</title><rect x="{x0}" y="152" width="146" height="54" rx="6" fill="var(--surface-0)" stroke="var(--border)"/>'
                 f'<text x="{x0 + 10}" y="174" font-weight="600" fill="var(--text-1)"><tspan fill="var(--good)">&#10003;</tspan> {E(t)}</text>'
                 f'<text x="{x0 + 10}" y="194" font-size="11" fill="var(--text-2)">{E(s)}</text></g>')
    o.append('<text x="6" y="236" font-size="11" fill="var(--text-3)">The archive header carries the integer model&#8217;s sha256, '
             'so a decoder can check it has the right model.</text>')
    return _svg(W, H, "three steps to deterministic decoding", "".join(o))


PATH = [  # Fig. 4: (version, loader, best-run fn, short x label, milestone label or "", what changed)
    ("ilogs-gpu-v2", "load_v2", "v2_best", "v2", "", "CUDA graphs and n-gram drafts in vLLM"),
    ("ilogs-gpu-v3", "load_v3", "v3_best", "v3", "", "CDF, range decoder and drafter on the GPU"),
    ("ilogs-gpu-v5", "load_v5", "v5_best", "v5", "", "copies of repeated lines (dedup, hoist)"),
    ("ilogs-gpu-v6", "load_v6", "v6_best", "v6", "smaller model", "12-layer prune of Qwen3-0.6B-Base, fine-tuned"),
    ("ilogs-gpu-v7", "load_v6", "v7_best", "v7", "", "the pruned model retrained (ilogs-lm-0.02)"),
    ("ilogs-gpu-v8", "load_v8", "v8_best", "v8", "own engine", "our Triton engine instead of vLLM"),
    ("ilogs-gpu-v9", "load_v9", "v9_best", "v9", "", "18 layers trained on long segments"),
    ("ilogs-gpu-v10", "load_v10", "v10_best", "v10", "windows", "most layers attend to a sliding window"),
    ("ilogs-gpu-v11", "load_v11", "v11_best", "v11", "", "20 layers, more training data"),
    ("ilogs-gpu-v12", "load_v12", "v12_best", "v12", "integer", "the model in integer arithmetic (exact on any device)"),
    ("ilogs-gpu-v13", "load_v14", "v13_best", "v13", "", "a faster integer engine"),
    ("ilogs-gpu-v14.1", "load_v14", "v141_best", "v14.1", "", "int-v3 model, full vocabulary"),
    ("ilogs-gpu-v15.3", "load_v15", "v153_best", "v15.3", "", "healed with splice markers"),
]


def path_points(L, P, v1):
    """Unzip time per GB and ratio of each version at 8,192-token segments (mean of the parts' per-GB estimates; only exact runs)."""
    def pt(g):
        nb = sum(f["bytes"] for f in g["files"].values())
        return gm([f["ratio"] for f in g["files"].values()]), g["load_s"] + g["batch"]["unzip_s"] / nb * 1e9, g["batch"]["roundtrip"]
    out = [dict(name="ilogs-gpu-v1", short="v1", label="stock model", what="stock Qwen3-0.6B-Base in batch-invariant vLLM",
                unzip=v1["unzip"], ratio=v1["ratio"])]
    cache = {}
    for name, ld, fn, short, lab, what in PATH:
        VV = cache.setdefault(ld, getattr(L, ld)())
        runs = {p: getattr(L, fn)(VV, p, 8192) for p in P}
        if not all(runs.values()):
            continue
        q = [pt(runs[p][0]) for p in P]
        if all(x[2] for x in q):
            out.append(dict(name=name, short=short, label=lab, what=what, unzip=sum(x[1] for x in q) / len(q), ratio=gm([x[0] for x in q])))
    return out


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
    F, B, V1, GZ = pts[d["fast"]], pts[d["best"]], pts["ilogs-gpu-v1"], pts.get("gptzip loop")
    pq, zs = pts["paq8px -8LT"], pts["zstd -19 --long"]
    en, pl = P  # enwik8, pairlogs
    sa, sl = d["small"]["agent sessions"], d["small"]["Loghub logs"]
    fname = d["fast"].replace("ilogs-gpu-", "ilogs ")
    bname = d["best"].replace("ilogs-gpu-", "ilogs ")
    lo_pl, hi_pl = sorted((F["parts"][pl], B["parts"][pl]))
    lo_en, hi_en = sorted((F["parts"][en], B["parts"][en]))
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ilogs: Lossless, efficient compression with an LLM</title><link rel=stylesheet href="theme.css"><style>
table.text td:nth-child(3){{min-width:30ch;max-width:58ch}} ol.steps li{{margin:.25rem 0;max-width:80ch}} p{{max-width:80ch}}
.callout p{{margin:.3rem 0}} .inset{{position:absolute;left:55%;bottom:10.5%;width:43%}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>00. ilogs: Lossless, efficient compression with an LLM</h1>
<p class=box><b>Summary.</b> ilogs is a lossless compressor for AI-agent logs. A small language model predicts each next token,
and an arithmetic coder stores the token that actually came next. On one H100, our fastest version compresses 1 GB in
{hours(F['zip'])} and decompresses it in {hours(F['unzip'])}. Its compression ratio is {F['parts'][pl]:.1f} on coding-agent
sessions and {F['parts'][en]:.1f} on Wikipedia. paq8px, the best classical compressor we tried, gets {pq['parts'][pl]:.1f} and
{pq['parts'][en]:.1f} and needs about {hours(pq['unzip'])} per GB in each direction. Archives made on the H100 also decompress
exactly on a MacBook. Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> store large amounts of agent logs in as few bytes as we can, fast enough that 1 GB is practical on one GPU.</li>
<li><b>Data:</b> 1 MB pieces of Wikipedia (8 slices of <a href="https://mattmahoney.net/dc/textdata.html">enwik8</a>) and of
6 coding-agent sessions (PairLogsLong, from <a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a>). The model
never saw either during training.</li>
<li><b>Hardware:</b> one H100 for every ilogs number; one CPU job with 8 cores (Intel Xeon Platinum 8468V) for the classical
compressors; a MacBook (Apple M5 Max) for the decoding checks.</li>
<li><b>More detail:</b> all runs in <a href="{R01}">report 01</a>, the plan and version history in <a href="{R01B}">report 01b</a>,
model training in <a href="{R02}">report 02</a>.</li>
</ul>

<h2 id=sec-1>1. How it works</h2>
<p>A language model reads text and gives a probability to every token that could come next. An arithmetic coder turns those
probabilities into bits. A token the model gave probability <i>p</i> costs about log<sub>2</sub>(1/<i>p</i>) bits, so when the
model guesses well, the text gets very small.</p>
<p>To decompress, we run the same model again. The decoder reads enough bits to recover the first token, feeds it to the model,
gets the same probabilities the encoder saw, recovers the second token, and so on (<a href="#fig-1">Fig. 1</a>). The coder adds
almost nothing on top of the model: on a GPT-2 test it wrote 716 bits where the model&rsquo;s cross-entropy was 716.8 bits. The
model decides how small the file gets, and how fast the model runs decides how long it takes.</p>
<figure id=fig-1><figcaption>Fig. 1. How zip and unzip use the model.</figcaption><div class=sub>Zip scores the whole text in
one pass. Unzip has to go one token at a time, because each token is the model&rsquo;s input for the next one. Both sides use
the same fixed weights. Shaded boxes do the work; hover a box for details.</div>{fig_how()}</figure>
<p>We only run the model. We never train it on the file being compressed. Both sides come with the same weights:
<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>, pruned to 18 or 20 layers and fine-tuned once on
agent logs and web text (<a href="{R02}">report 02</a>). The test files were not part of that training data. The one thing we
fit per archive is a set of 47K normalization gains, which takes about 2 minutes per GB and adds 33 to 66 KB to the header.</p>
<p>This is the main difference from the programs at the top of the <a href="https://en.wikipedia.org/wiki/Hutter_Prize">Hutter
Prize</a> benchmark (<a href="{LTCB}">enwik9</a>, 1 GB of Wikipedia). <a href="{TUFA}">tufazip</a>, for example, trains a
163M-parameter transformer on the file while compressing it, and the decoder repeats the same training, so the model ends up
memorizing the data. That pays off on a single fixed file, but decompressing the 1 GB reportedly takes about 7.5 days on two
B200 GPUs. We want one fixed model that handles many different files. (We also tried the Hutter Prize setting as a side
project: <a href="{HP}">Hutter Prize report 01</a>.)</p>

<h2 id=sec-2>2. How it compares</h2>
<figure id=fig-2><figcaption>Fig. 2. Compression ratio against the time to zip (left) and unzip (right) 1 GB.</figcaption>
<div class=sub>Classical compressors, gptzip&rsquo;s original loop, ilogs-gpu-v1 (the stock model in vLLM) and today&rsquo;s
fastest ({E(fname)}) and best-ratio ({E(bname)}) versions of ilogs. y: ratio (original / compressed bytes), the geometric mean of
the Wikipedia and agent-log ratios in <a href="#tab-1">Table 1</a>. x: the mean of the two estimated times per GB, log scale
(model load once plus the measured time per byte, scaled to 10<sup>9</sup> bytes). Up and to the left is better. The insets zoom in on the ilogs v16 versions
with a linear time axis (zip in minutes, unzip in hours), one line per model over 32K, 16K and 8K-token segments, as in
<a href="{R01}#fig-2a">report 01, Fig. 2a</a>, which also has every older version.</div>{fig_tradeoff(d)}</figure>
<p>On the same 1 MB inputs, ilogs reaches a ratio of {F['ratio']:.1f} to {B['ratio']:.1f}, against {pq['ratio']:.1f} for
paq8px (<a href="#fig-2">Fig. 2</a>, <a href="#tab-1">Table 1</a>). It is also about {pq['unzip'] / F['unzip']:.0f}x faster
than paq8px. The tools that finish in seconds, such as zstd and xz, stop around {zs['ratio']:.1f}.</p>
<p>Logs are where this works best. Agent sessions repeat the same commands, file paths and tool output over and over, and the
model learns to expect them. ilogs gets {lo_pl:.1f} to {hi_pl:.1f} on the agent sessions and {lo_en:.1f} to {hi_en:.1f} on
Wikipedia. The gap to classical compressors is widest on short inputs, where they have little earlier text to copy from. On
10 KB pieces, our best ratio is {sa[0]:.2f}x the best classical ratio on agent sessions and {sl[0]:.2f}x on Loghub system
logs (<a href="{R01}#tab-5">report 01, Table 5</a>). On 1 MB inputs paq8px finds more of the repeats, and our lead over it is
smaller on logs ({F['parts'][pl] / pq['parts'][pl]:.2f}x) than on Wikipedia ({F['parts'][en] / pq['parts'][en]:.2f}x).</p>
{tab_results(d)}
<p>Speed is where most of the work went. Coding with gptzip&rsquo;s original loop, one model call per token, would take
{hours(GZ['zip'])} per GB in each direction. Running the stock model in large batches on vLLM (v1) brought that to
{hours(V1['zip'])} to zip and {hours(V1['unzip'])} to unzip. Today it is {hours(F['zip'])} and {hours(F['unzip'])}, with a
{100 * (F['ratio'] / V1['ratio'] - 1):.0f}% better ratio than v1.</p>

<h2 id=sec-3>3. Where the speed came from</h2>
<p>Compressing is the easy direction. The encoder already has every token, so it can score a whole segment in one forward
pass, the way a model is trained. Decompressing is harder: the decoder doesn&rsquo;t know token 2 until it has decoded token 1.
So we cut the input into independent segments and decode thousands of them together. Each GPU step adds one token to every
segment (<a href="#fig-3">Fig. 3</a>), and the job is to make each step cheap.</p>
<figure id=fig-3><figcaption>Fig. 3. Zip and unzip over segments.</figcaption><div class=sub>Four segments of 14 tokens,
as a sketch. Blue: tokens done; dark blue: the current unzip step; gray: not decoded yet.</div>{fig_segments()}</figure>
<p><a href="#fig-4">Fig. 4</a> follows unzip time through the versions at the same segment length. Four changes did most of the
work: a smaller model (v6), our own engine instead of vLLM (v8), attention over a sliding window of recent tokens (v10, then
shorter windows in v16), and keeping the coder on the GPU so a step never waits for the CPU (v3). The jumps up are deliberate.
v7 and v9 bought back ratio with bigger or longer-trained models, and v12 switched to integer arithmetic, which costs 11 to 19%
in speed but makes the archives decode on any device (<a href="#sec-4">Sec. 4</a>).</p>
<figure id=fig-4><figcaption>Fig. 4. Unzip time per GB for each version, at 8,192-token segments.</figcaption><div class=sub>
Estimated hours to unzip 1 GB on one H100 (mean of the enwik8 and PairLogsLong estimates, log scale); filled dots mark the
changes named in the text. From v15.4 on, inputs go into one archive per GB, so the last two points are not quite the same
setup as the rest. Hover a dot for its ratio and what changed.</div>{fig_path(d)}</figure>
<details class=more><summary>Table 2: the six biggest speed-ups, with the measured numbers</summary>
{tab_opt(d)}</details>

<h2 id=sec-4>4. Getting the same bits on every machine</h2>
<p>The decoder has to compute exactly the probabilities the encoder used, down to the last bit. If one probability is off by
a single bit, the decoder can pick the wrong token, and everything after it comes out wrong.</p>
<p>GPUs don&rsquo;t give you this for free. Floating-point addition depends on the order of the terms, and a GPU kernel picks
its order based on the shapes it gets. Those shapes differ between compressing (many tokens per call) and decompressing (one
token per segment per call). We fixed this in three steps (<a href="#fig-5">Fig. 5</a>):</p>
<ol class=steps>
<li><b>Batch-invariant vLLM (v1).</b> vLLM has a mode that fixes the summation order of every kernel. With it, scoring a
prompt in one pass matched decoding it token by token at all 512 positions we tested. Decoding got 2.3x slower
(<a href="{R01}#tab-8">report 01, Table 8</a>).</li>
<li><b>Fixed tiles in our own engine (v8).</b> Our Triton kernels always use the same tile shape and attention order,
whatever the batch. Zip, unzip and the check of speculative drafts then agreed on every row: 0 of 2,404 differed
(<a href="{R01B}">report 01b</a>).</li>
<li><b>An integer model (v12 on).</b> We trained the model to tolerate quantization, then converted every operation to
integers: int8 matrix multiplies, int8 keys and values, an integer polynomial for the exponential in attention, and an
integer CDF for the coder. Integer sums give the same answer in any order, so the hardware no longer matters.</li>
</ol>
<figure id=fig-5><figcaption>Fig. 5. Three steps to exact decoding, and where the integer model has been checked.</figcaption>
<div class=sub>Top: what each step made identical. Bottom: devices that decode the H100&rsquo;s archives to the same tokens.
Hover a box for details.</div>{fig_determinism(d)}</figure>
<div class=callout id=mac><p><b>Tested on Mac and CPU.</b> We check the integer model away from the H100 too. An int64
reference forward on a Linux CPU produces the same logits as the CUDA engine. Archives compressed on the H100 decompress bit for
bit on a MacBook (Apple M5 Max) on its CPU, through PyTorch MPS, and with our own Metal kernels (50 of 50 files in one test,
and each new model is checked again). The Metal decoder is fast enough to use: it decompresses v16.8-l18 archives at about
{d['mac']:.0f} h per GB, measured on 64 MB of AgentTrove agent traces (<a href="{R01}#fig-2b">report 01, Fig. 2b</a>).</p></div>

<h2 id=sec-5>5. Next</h2>
<p>Unzip still takes {hours(F['unzip'])} per GB. Our target is 25 to 30 minutes, about {F['unzip'] / 1800:.1f}x to
{F['unzip'] / 1500:.1f}x faster, giving up a little ratio if we have to and without making zip slower. The plan is in
<a href="{R01B}">report 01b, Sec. 0</a>.</p>

<details class=more><summary>Appendix: the coding loop we started from, and our early changes to it</summary>
<p>ilogs started from <a href="https://github.com/jxmorris12/gptzip">jxmorris12/gptzip</a> (commit <code>1c3a8e7</code>,
Apache-2.0). Its coding loop:</p>
<figure id=fig-6><figcaption>Fig. 6. One iteration per token; encoder and decoder run the same loop.</figcaption>
<div class=sub>Shaded: the step that costs time (the model forward) and the step that fixes the bit format (the range coder). Hover a
box for its detail.</div>{fig_pipeline()}</figure>
<ol class=steps>
<li><b>Model forward</b> on the previous token (BOS first) with the KV cache, then a softmax over the vocabulary.</li>
<li><b>Integer CDF</b> (<code>native/cdf.c</code>): scale the probabilities to a total of 2<sup>30</sup> counts, at least 2 per
token, so no token gets zero width.</li>
<li><b>Range coder</b> (<code>native/range.c</code>): 32-bit bounds with E1/E2/E3 renormalization. The encoder narrows the interval to
the token&rsquo;s slice; the decoder finds the slice that holds the code value, which gives the token.</li>
</ol>
<p>Every token keeps an interval of at least 2 integers and the bounds cannot overflow, so the coder is lossless. It takes under
1% of run time. <a href="#tab-3">Table 3</a> lists the early changes to this loop on CPU; the GPU coder and its versions are in
<a href="{R01B}">report 01b</a>.</p>
{tab_changes()}
</details>

<details><summary>Computational cost</summary><p>None: this report runs nothing. It reads the results of report 01&rsquo;s runs
(costs in <a href="{R01}#cost">report 01, Computational cost</a>).</p></details>
<details><summary>Reproducibility</summary>
<p>Regenerate: <code>.venv/bin/python -m ilogs.report_00</code>.</p>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write reports/00_overview.html with a generator ilogs/report_00.py: a short blog post on ilogs in plain language, high level first. Sections: (1) how it works, with a zip/unzip diagram; say early that ilogs only runs inference with fixed weights (only per-archive norm gains are fit) and contrast it in one sentence with Hutter Prize compressors such as tufazip, which train on the file as they code and so memorize it; (2) how it compares: the ratio vs zip / unzip time per GB scatter and a small table (enwik8 and PairLogsLong ratios as multiples of paq8px -8LT, zip and unzip per GB) for zstd, paq8px, gptzip's loop, ilogs-gpu-v1 and the fastest and best-ratio v16 GB-archive points, read with data/benchmarks/long_bench_table.py (load_classical, load_gpu, gb_points(load_v15()), results/gptzip_estimate), plus the 10 KB multiples from data/benchmarks/sec1_data.py; (3) where the speed came from: a segment diagram, a chart of each version's unzip time per GB at 8,192-token segments (the vN_best loaders of long_bench_table, then the v16.8 GB points) and a collapsed table of the biggest speed-ups quoting ilogs/versions.py; (4) GPU determinism: a diagram of batch-invariant vLLM, fixed tiles, integer model, plus a note on the Linux CPU and MacBook (CPU, MPS, Metal) checks with the Mac unzip time from data/benchmarks/results/mac/mac_per_gb_runs.json; (5) next: 25-30 min unzip per GB (report 01b Sec. 0). Keep gptzip's coding loop and the early change table in a collapsed appendix. Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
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
