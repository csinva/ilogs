"""Render research/aug-linear/reports/01_auglinear_vs_luxical.html from the result JSONs, then rebuild reports/index.html.

Inputs (all under research/aug-linear/results/):
  probe/<emb>/<task>__<head>[__tag].json   classification probes (al.run_probe)
  speed/*.json                              throughput (al.speed, job ilal01-speed)
  costs.json                                GPU seconds / MFU per stage (collected by this script from /data20 when present)
  ngram_stats.json                          unique n-grams per task (collected from /data20 when present)
  .venv/bin/python report_01.py
"""

import datetime
import glob
import html
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "reports" / "01_auglinear_vs_luxical.html"
WORK = Path("/data20/chandan.singh/cache/aug-linear")
MODELS_DIR = Path("/data20/chandan.singh/models/aug-linear")
E = html.escape

TASKS = ["fineweb_edu", "amazon_products", "arxiv_subject", "language_id", "programming_language_id", "book_genres",
         "goemotions", "stackoverflow_tags"]
TNAME = {"fineweb_edu": "Binarized FineWeb-Edu", "amazon_products": "Amazon Products", "arxiv_subject": "arXiv Subject",
         "language_id": "Language ID", "programming_language_id": "Prog. Language ID", "book_genres": "Book Genres",
         "goemotions": "GoEmotions", "stackoverflow_tags": "StackOverflow Tags"}
TSHORT = {"fineweb_edu": "FW-Edu", "amazon_products": "Amazon", "arxiv_subject": "arXiv", "language_id": "Lang ID",
          "programming_language_id": "Prog Lang", "book_genres": "Books", "goemotions": "GoEmo", "stackoverflow_tags": "SO Tags"}
TMETA = {"fineweb_edu": (2, "binary", "Gini", "373,939 / 46,742 / 46,743"),
         "amazon_products": (9, "multiclass", "Macro-F1", "359,916 / 44,990 / 44,990"),
         "arxiv_subject": (40, "multiclass", "Macro-F1", "400,000 / 50,000 / 50,000"),
         "language_id": (10, "multiclass", "Macro-F1", "401,049 / 49,391 / 49,556"),
         "programming_language_id": (10, "multiclass", "Macro-F1", "400,049 / 49,156 / 50,781"),
         "book_genres": (16, "multilabel", "Micro-F1", "5,394 / 1,767 / 1,809"),
         "goemotions": (18, "multilabel", "Micro-F1", "29,367 / 6,276 / 6,283"),
         "stackoverflow_tags": (100, "multilabel", "Micro-F1", "400,000 / 50,000 / 50,000")}
PAPER = {  # Luxical 2.0 (arXiv 2612.17639) Table 2, test
    "Luxical-Two": [0.910, 0.689, 0.729, 0.988, 0.974, 0.671, 0.486, 0.696],
    "sklearn TF-IDF": [0.867, 0.704, 0.754, 0.982, 0.967, 0.633, 0.530, 0.654],
    "fastText": [0.867, 0.748, 0.740, 0.954, 0.977, 0.641, 0.516, 0.646],
    "Qwen3-Emb-0.6B": [0.913, 0.683, 0.764, 0.986, 0.974, 0.680, 0.525, 0.723],
}
MODELS = [("voyage-4-nano", "voyage-4-nano", "https://huggingface.co/voyageai/voyage-4-nano"),
          ("qwen3-emb-0.6b", "Qwen3-Emb-0.6B", "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B")]
H100_NODE_GPUS = 8


# ---------------------------------------------------------------------------------------------- data
def probes():
    out = {}
    for f in glob.glob(str(RES / "probe" / "*" / "*.json")):
        d = json.load(open(f))
        emb = Path(f).parent.name
        key = (emb, Path(f).stem.split("__", 1)[1])
        out.setdefault(key, {})[d["task"]] = d
    return out


def collect_costs():
    """Copy GPU-time / MFU stats from /data20 into results/ (small JSON), so the report regenerates without /data20."""
    if not WORK.exists():
        return json.load(open(RES / "costs.json")), json.load(open(RES / "ngram_stats.json"))
    costs = {"embed": {}, "finetune": {}}
    for f in glob.glob(str(WORK / "emb" / "*" / "*" / "embed_stats.json")):
        p = Path(f)
        costs["embed"][f"{p.parent.parent.name}/{p.parent.name}"] = json.load(open(f))
    for f in glob.glob(str(MODELS_DIR / "*" / "finetune_info.json")):
        costs["finetune"][Path(f).parent.name] = json.load(open(f))
    ng = {}
    for t in TASKS:
        f = WORK / "ngrams" / f"{t}_n2" / "stats.json"
        if f.exists():
            ng[t] = json.load(open(f))
    # Slurm GPU time: sacct does not record GRES here; our jobs asked for 2 GPUs with 40 CPUs and 1 GPU otherwise.
    out = subprocess.run(["sacct", "-u", os.environ["USER"], "-S", "2026-12-14", "-X", "-n", "-P", "-o",
                          "JobID,JobName,ElapsedRaw,ReqTRES"], capture_output=True, text=True).stdout
    costs["slurm"] = []
    for line in out.splitlines():
        jid, name, sec, tres = line.split("|")
        if name.startswith("ilal01"):
            costs["slurm"].append({"job": jid, "name": name, "sec": int(sec), "gpus": 2 if "cpu=40," in tres else 1})
    RES.mkdir(exist_ok=True)
    json.dump(costs, open(RES / "costs.json", "w"), indent=1)
    json.dump(ng, open(RES / "ngram_stats.json", "w"), indent=1)
    return costs, ng


def speeds():
    return {Path(f).stem: json.load(open(f)) for f in glob.glob(str(RES / "speed" / "*.json"))}


# ---------------------------------------------------------------------------------------------- helpers
def dd(x, ref, digits=3):
    d = x - ref
    if abs(d) < 0.5 * 10 ** -digits:
        return ' <span class="dd">(0)</span>'
    cls = "pos" if d > 0 else "neg"
    return f' <span class="dd {cls}">({d:+.{digits}f})</span>'


def col_vals(P, key):
    return {t: P[key][t]["test"] for t in P.get(key, {})}


def mean_cell(vals, n_all=8):
    if not vals:
        return "&ndash;", None
    m = sum(vals.values()) / len(vals)
    star = "" if len(vals) == n_all else f"<sup>{len(vals)}</sup>"
    return f"{m:.3f}{star}", m


def table_scores(P, cols, ref_key, cap, tid):
    """cols: list of (label, dict task->score or None, is_ref, link). Diffs vs ref column (our Luxical-Two)."""
    ref = col_vals(P, ref_key)
    head = "".join(f"<th>{lab}</th>" for lab, _, _ in cols)
    rows = []
    for t in TASKS:
        cells = []
        for lab, vals, is_ref in cols:
            if t not in vals:
                cells.append("<td>&ndash;</td>")
                continue
            v = vals[t]
            cls = ' class=rc' if is_ref else ""
            cells.append(f"<td{cls}>{v:.3f}{'' if is_ref or t not in ref else dd(v, ref[t])}</td>")
        rows.append(f"<tr><td>{TNAME[t]} <span class=note>({TMETA[t][2]})</span></td>{''.join(cells)}</tr>")
    mcells = []
    rm = sum(ref.values()) / len(ref) if len(ref) == 8 else None
    for lab, vals, is_ref in cols:
        txt, m = mean_cell(vals)
        # mean diffs only over the tasks both columns have
        common = [t for t in vals if t in ref]
        diff = "" if is_ref or not common else dd(sum(vals[t] for t in common) / len(common),
                                                   sum(ref[t] for t in common) / len(common))
        mcells.append(f"<td{' class=rc' if is_ref else ''}><b>{txt}</b>{diff}</td>")
    rows.append(f"<tr class=mean><td><b>Mean (classification score)</b></td>{''.join(mcells)}</tr>")
    return (f'<div class=wide><table id={tid}><caption>{cap}</caption><tr><th>task (metric)</th>{head}</tr>'
            f'{"".join(rows)}</table></div>')


def bar_fig(items, fid, cap, sub):
    """Horizontal bars of the mean classification score. items: list of (label, value, group, tooltip)."""
    W, rowh, L, R = 760, 22, 250, 70
    H = rowh * len(items) + 34
    lo, hi = 0.55, 0.82
    X = lambda v: L + (min(max(v, lo), hi) - lo) / (hi - lo) * (W - L - R)
    col = {"ref": "var(--text-3)", "paper": "var(--track)", "aug": "var(--bar)", "augft": "var(--accent)"}
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(cap)}" style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for k in range(6):
        v = lo + k * (hi - lo) / 5
        o.append(f'<line x1="{X(v):.1f}" y1="4" x2="{X(v):.1f}" y2="{H - 24}" stroke="var(--track)"/>'
                 f'<text x="{X(v):.1f}" y="{H - 8}" text-anchor="middle" fill="var(--text-3)">{v:.3f}</text>')
    for i, (lab, v, g, tip) in enumerate(items):
        y = 6 + i * rowh
        o.append(f'<g><title>{E(tip)}</title><text x="{L - 8}" y="{y + 14}" text-anchor="end" fill="var(--text-2)">{E(lab)}</text>'
                 f'<rect x="{L}" y="{y + 3}" width="{X(v) - L:.1f}" height="{rowh - 8}" rx="3" fill="{col[g]}" '
                 f'stroke="{"var(--text-3)" if g == "paper" else "none"}"/>'
                 f'<text x="{X(v) + 5:.1f}" y="{y + 14}" fill="var(--text-1)">{v:.3f}</text></g>')
    o.append("</svg>")
    return f'<figure id={fid}>{"".join(o)}<figcaption><b>Fig. {fid.split("-")[1]}.</b> <span style="font-weight:400">{cap}</span><div class=sub style="font-weight:400">{sub}</div></figcaption></figure>'


def scatter_fig(pts, lines, fid, cap, sub):
    """Mean score (y) against throughput (x, log scale). pts: (label, MiB/s, score, kind, tooltip, (dx, dy, anchor));
    kind: ref (Luxical-Two), cpu / gpu (Aug-Linear on CPU / H100), pub (Aug-Linear as published). lines: (label, score)."""
    import math
    import re
    W, H, L, R, T, B = 760, 430, 56, 24, 12, 40
    x0, x1, y0, y1 = 0.2, 80.0, 0.69, 0.79
    X = lambda v: L + (math.log10(v) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) * (W - L - R)
    Y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(re.sub('<[^>]+>', ' ', cap))}" style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for v in (0.2, 0.5, 1, 2, 5, 10, 20, 50):
        o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{X(v):.1f}" y="{H - B + 15}" text-anchor="middle" fill="var(--text-3)">{v:g}</text>')
    for k in range(6):
        v = y0 + k * (y1 - y0) / 5
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:.2f}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" fill="var(--text-2)">throughput, MiB of raw text per second (log scale)</text>'
             f'<text transform="translate(13,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)">mean score, 8 tasks</text>')
    for lab, v in lines:
        o.append(f'<g><title>{E(lab)}: {v:.3f} (paper; speed not measured here)</title><line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" '
                 f'y2="{Y(v):.1f}" stroke="var(--text-3)" stroke-dasharray="4 3"/><text x="{L + 4}" y="{Y(v) - 4:.1f}" '
                 f'fill="var(--text-3)" font-size="11">{E(lab)} {v:.3f}</text></g>')
    col = {"ref": "var(--text-2)", "cpu": "var(--accent)", "gpu": "var(--accent)", "pub": "var(--bar)"}
    for lab, x, v, kind, tip, (dx, dy, anc) in pts:
        cx, cy = X(x), Y(v)
        mark = (f'<rect x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" height="10" fill="{col[kind]}"/>' if kind in ("gpu", "pub")
                else f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col[kind]}"/>')
        o.append(f'<g><title>{E(tip)}</title>{mark}<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anc}" '
                 f'fill="var(--text-1)" font-size="11.5">{E(lab)} {v:.3f}</text></g>')
    o.append("</svg>")
    return f'<figure id={fid}>{"".join(o)}<figcaption><b>Fig. {fid.split("-")[1]}.</b> <div style="font-weight:400;display:inline">{cap}</div><div class=sub style="font-weight:400">{sub}</div></figcaption></figure>'


# ---------------------------------------------------------------------------------------------- render
def render():
    P = probes()
    costs, ng = collect_costs()
    S = speeds()
    tz = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).strftime("%Y-%m-%d %H:%M")
    lux = col_vals(P, ("luxical-two", "mlp"))
    lux_mean = sum(lux.values()) / len(lux)
    paper_lux = sum(PAPER["Luxical-Two"]) / 8

    # ---- performance: one row per configuration, task columns, diffs vs our Luxical-Two run
    ref = lux
    MLAB = {m: lab for m, lab, _ in MODELS}
    VAR = {"": "sum", "len": "mean", "l2": "sum, L2", "tfidf_l2": "TF-IDF, L2", "len_v2": "mean, n-gram dictionary only", "tfidf_l2_v2": "TF-IDF, L2, n-gram dictionary only"}

    def cfg_label(emb, tag):
        base = emb.removesuffix("-ft")
        ft = "fine-tuned" if emb.endswith("-ft") else "base"
        return f"{MLAB.get(base, base)} <span class=note>{ft}, {VAR.get(tag, tag)}</span>"

    def row(label, vals, cls="", diff=True):
        cells = []
        for t in TASKS:
            if t not in vals:
                cells.append("<td>&ndash;</td>")
            else:
                cells.append(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t]) if diff else ''}</td>")
        common = [t for t in vals if t in ref]
        if vals:
            m = sum(vals.values()) / len(vals)
            sup = "" if len(vals) == 8 else f"<sup>{len(vals)}</sup>"
            md = dd(m, sum(ref[t] for t in common) / len(common)) if diff and common else ""
            mc = f"<td class=mcol><b>{m:.3f}</b>{sup}{md}</td>"
        else:
            mc = "<td class=mcol>&ndash;</td>"
        return f"<tr{cls}><td>{label}</td>{mc}{''.join(cells)}</tr>"  # mean column first

    head = "".join(f"<th title='{TNAME[t]}'>{TSHORT[t]}<br><span class=note>{TMETA[t][2]}</span></th>" for t in TASKS)
    sep = lambda txt: f'<tr class=sep><td colspan=10><b>{txt}</b></td></tr>'
    rows = [row("Luxical-Two <span class=note>ours, MLP head</span>", lux, " class=ref", diff=False),
            row("Luxical-Two <span class=note>paper</span>", dict(zip(TASKS, PAPER["Luxical-Two"])))]
    for k in ("Qwen3-Emb-0.6B", "sklearn TF-IDF", "fastText"):
        rows.append(row(f"{k} <span class=note>paper</span>", dict(zip(TASKS, PAPER[k]))))
    P1_ENC = ("voyage-4-nano", "qwen3-emb-0.6b")
    groups = {"linear": [], "mlp": []}
    for (emb, key) in P:
        if emb == "luxical-two":
            continue
        head_, _, tag = key.partition("__")
        # Table 2 / Fig. 2 / summary cover the phase-1 grid only; Sec. 3.2 runs (4B, 8B, bags, lr tags) have their own tables
        if "v2" in tag or emb.removesuffix("-ft") not in P1_ENC or tag not in ("", "len", "l2", "tfidf_l2"):
            continue
        groups[head_].append((emb, tag))
    order_m = {m: i for i, (m, _, _) in enumerate(MODELS)}
    order_t = {"": 0, "len": 1, "l2": 2, "tfidf_l2": 3}
    keyf = lambda x: (order_m.get(x[0].removesuffix("-ft"), 9), x[0].endswith("-ft"), order_t.get(x[1], 9))
    TOG = ("cursor:pointer;display:inline-block;min-width:1.1em;text-align:center;margin-left:.3em;padding:0 .25em;"
           "border:1px solid var(--accent);border-radius:4px;color:var(--accent);font-weight:700;line-height:1.2;user-select:none")

    def grp(key, title, items):
        """Collapsible block: header row = best configuration over all 8 tasks; + shows every configuration."""
        full = [(l, v) for l, v in items if len(v) == 8]
        if not full:
            return []
        bl, bv = max(full, key=lambda x: sum(x[1].values()))
        tog = (f"<span class=xtoggle title='show all {len(items)} configurations' style='{TOG}' "
               f"onclick=\"var o=this.textContent=='+';document.querySelectorAll('tr[data-g={key}]').forEach("
               f"function(r){{r.hidden=!o}});this.textContent=o?'\u2212':'+'\">+</span>")
        out = [f'<tr class=sep><td colspan=10>{title}{tog}</td></tr>',
               row(f"{bl} <span class=note>best of block</span>", bv, " class=grp")]
        out += [row(l, v, f" data-g={key} hidden") for l, v in items]
        return out

    g_lin = [(cfg_label(e, t), col_vals(P, (e, "linear" + (f"__{t}" if t else "")))) for e, t in sorted(groups["linear"], key=keyf)]
    g_mlp = [(cfg_label(e, t), col_vals(P, (e, "mlp" + (f"__{t}" if t else "")))) for e, t in sorted(groups["mlp"], key=keyf)]

    # ---- larger encoders (Table 4) and the linear head (Table 5)
    from al.select import load as sel_load, select as sel, select_multi as sel_multi

    def tv(r):
        return {t: x[0] for t, x in r.items()}

    def v2_of(r):
        """v2 test scores of the configurations chosen on v1 validation (r values: (test, val, 'emb:tag' or 'tag'))."""
        out = {}
        for t, (_, _, g) in r.items():
            e, tag = g.split(":") if ":" in g else (None, g)
            d = sel_load(e).get(f"linear__{tag}_v2", {}) if e else {}
            if t in d:
                out[t] = d[t]["test"]
        return out

    srows = [rows[0]]
    for m, lab in (("qwen3-emb-0.6b", "Qwen3-Embedding-0.6B"), ("qwen3-emb-4b", "Qwen3-Embedding-4B"),
                   ("qwen3-emb-8b", "Qwen3-Embedding-8B")):
        srows.append(row(f"{lab} <span class=note>linear model</span>", tv(sel(m))))
    for m, lab in (("qwen3-emb-0.6b", "Qwen3-Embedding-0.6B"), ("qwen3-emb-4b", "Qwen3-Embedding-4B"),
                   ("qwen3-emb-8b", "Qwen3-Embedding-8B")):
        srows.append(row(f"{lab} <span class=note>MLP head</span>", col_vals(P, (m, "mlp__len"))))
    tab5x = (f'<div class=wide><table id=tab-4><caption><b>Table 4.</b> Larger encoders, off the shelf: Qwen3-Embedding at '
             f'0.6B, 4B and 8B parameters, each truncated to its 1,024-d Matryoshka prefix so every model gives the same '
             f'feature width. Mean pooling; for the linear model the learning rate (1e-2, 3e-3 or 1e-3) is chosen per task '
             f'on validation. Test scores; diffs against our Luxical-Two run (shaded).</caption><tr><th>configuration</th>'
             f'<th class=mcol>mean</th>{head}</tr>{"".join(srows)}</table></div>')

    best_multi = sel_multi(["qwen3-emb-0.6b-ft", "qwen3-emb-0.6b-bag"])
    best4 = sel_multi(["qwen3-emb-0.6b-ft", "qwen3-emb-0.6b-bag", "qwen3-emb-4b-bag"]) if sel("qwen3-emb-4b-bag") else {}
    ENC_SHORT = {"qwen3-emb-0.6b": "", "qwen3-emb-0.6b-ft": "0.6B doc", "qwen3-emb-0.6b-bag": "0.6B bags", "qwen3-emb-4b-bag": "4B bags"}
    LR_SHORT = {"len": "lr 1e-2", "len_lr3e-3": "lr 3e-3", "len_lr1e-3": "lr 1e-3"}

    def picks(r):
        """Per-task note of what validation picked: 'emb:tag' or 'tag' -> e.g. '4B bags, lr 1e-3'."""
        out = {}
        for t, (_, _, g) in r.items():
            e, tag = g.split(":") if ":" in g else ("", g)
            out[t] = ", ".join(x for x in (ENC_SHORT.get(e, e), LR_SHORT.get(tag, tag)) if x)
        return out

    bags_for = ", ".join(TSHORT[t] for t in TASKS if t in best_multi and best_multi[t][2].startswith("qwen3-emb-0.6b-bag"))
    # (name, setup, test scores, per-task picks or None, bold)
    ladder = [
        ("Aug-Linear as published", "The original recipe: voyage-4-nano off the shelf embeds every word 1-2-gram; the document "
         "vector is the <b>sum</b> of its n-gram embeddings; a linear model is trained on it with learning rate 1e-2 (the value "
         "Luxical's probe uses for its MLP head).", col_vals(P, ("voyage-4-nano", "linear")), None, False),
        ("other encoder", "Same, with Qwen3-Embedding-0.6B off the shelf as the encoder.",
         col_vals(P, ("qwen3-emb-0.6b", "linear")), None, False),
        ("mean pooling", "Divide the sum by the document's number of n-grams (<b>mean</b>), so long documents no longer get "
         "larger feature values. Still one coefficient per n-gram.", col_vals(P, ("qwen3-emb-0.6b", "linear__len")), None, False),
        ("learning rate per task", "Train the linear model with learning rates 1e-2, 3e-3 and 1e-3, and keep, for each task, "
         "the one with the best validation score (shown under each task).", tv(sel("qwen3-emb-0.6b")), picks(sel("qwen3-emb-0.6b")), False),
        ("fine-tune on documents", "Before embedding the n-grams, fine-tune the encoder on the task's train documents (whole "
         "documents, mean pooling and a linear layer, one epoch), as in the Aug-Linear paper. Learning rate chosen as in row 4.",
         tv(sel("qwen3-emb-0.6b-ft")), picks(sel("qwen3-emb-0.6b-ft")), False),
        ("fine-tune on n-gram bags", "Instead of row 5, fine-tune the encoder as an Aug-Linear model: for each train document, "
         "64 of its n-grams are sampled in proportion to their counts, each embedded alone, averaged, then a linear layer. The "
         "encoder is trained on the same kind of input it sees when building features (single n-grams).",
         tv(sel("qwen3-emb-0.6b-bag")), picks(sel("qwen3-emb-0.6b-bag")), False),
        ("best of rows 5 and 6", f"For each task, keep whichever of rows 5 and 6 has the better validation score (bags won on "
         f"{bags_for}).", tv(best_multi), picks(best_multi), True),
        ("same, n-gram dictionary only", "Row 7's models, but test n-grams never seen in train are dropped: prediction becomes a "
         "lookup in a table of one coefficient per train n-gram, with no LM at test time (the fast variant in "
         "<a href=\"#fig-1\">Fig. 1</a>).", v2_of(best_multi), None, False),
    ]
    if best4:
        ladder += [
            ("4B, n-gram bags", "Row 6 with the larger Qwen3-Embedding-4B as the encoder.",
             tv(sel("qwen3-emb-4b-bag")), picks(sel("qwen3-emb-4b-bag")), False),
            ("best of rows 5, 6 and 9", "For each task, keep whichever of rows 5, 6 and 9 has the best validation score.",
             tv(best4), picks(best4), True),
            ("same, n-gram dictionary only", "Row 10's models with test n-grams unseen in train dropped, as in row 8.",
             v2_of(best4), None, True),
        ]

    def lrow(k, name, setup, vals, pk, bold):
        if not vals:
            return ""
        m = sum(vals.values()) / len(vals)
        mc = f"<td class=mcol><b>{m:.3f}</b>{'' if len(vals) == 8 else f'<sup>{len(vals)}</sup>'}{dd(m, lux_mean)}</td>"
        cells = "".join(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t])}{f'<span class=pick>{pk[t]}</span>' if pk and t in pk else ''}</td>"
                        if t in vals else "<td>&ndash;</td>" for t in TASKS)
        nm = f"<b>{name}</b>" if bold else name
        return f"<tr><td class=num>{k}</td><td class=lname>{nm}</td>{mc}<td class=setup>{setup}</td>{cells}</tr>"

    lux_cells = "".join(f"<td>{lux[t]:.3f}</td>" for t in TASKS)
    tab6 = (f'<div class=wide><table id=tab-5><caption><div class=capw><b>Table 5.</b> Step by step from the published Aug-Linear recipe to '
            f'the best <b>linear</b> Aug-Linear model (one coefficient per n-gram). Rows 1-6 each change one thing relative '
            f'to the row above (row 6 replaces row 5); rows 7-11 combine earlier rows. All rows embed word 1-2-grams and re-embed '
            f'unseen test n-grams with the LM, except rows 8 and 11. <b>"Validation score"</b>: there is no new split. Each '
            f'task comes with fixed train, validation and test splits (<a href="#tab-1">Table 1</a>); every model is trained '
            f'on train, choices (learning rate, which fine-tuned encoder) are made per task on the validation score, as early '
            f'stopping already does, and only the test score of the chosen option is shown. <b>mean</b>: average test score '
            f'over the 8 tasks; diffs in parentheses against our Luxical-Two run (shaded; blue higher, red lower). Per-task '
            f'scores are to the right (scroll); small gray text under a score is what validation picked for that task.'
            f'</div></caption><tr><th>#</th><th>step</th><th class=mcol>mean</th><th>setup</th>{head}</tr>'
            f'<tr class=ref><td></td><td>Luxical-Two <span class=note>ours, MLP head</span></td><td class=mcol><b>{lux_mean:.3f}</b></td>'
            f'<td class=setup>The reference: Luxical-Two vectors with its 2-layer MLP head.</td>{lux_cells}</tr>'
            f'{"".join(lrow(k + 1, *r) for k, r in enumerate(ladder))}</table></div>')
    lin_best = sum(tv(best_multi).values()) / len(best_multi) if len(best_multi) == 8 else None
    lin_best_v2 = v2_of(best_multi)
    lin_best_v2 = sum(lin_best_v2.values()) / 8 if len(lin_best_v2) == 8 else None
    chosen = {t: g.split(":")[0].rsplit("-", 1)[-1] for t, (_, _, g) in best_multi.items()}
    b4 = sel_multi(["qwen3-emb-0.6b-ft", "qwen3-emb-0.6b-bag", "qwen3-emb-4b-bag"]) if sel("qwen3-emb-4b-bag") else {}
    lin4 = sum(tv(b4).values()) / 8 if len(b4) == 8 else None
    lin4_v2 = v2_of(b4) if b4 else {}
    lin4_v2 = sum(lin4_v2.values()) / 8 if len(lin4_v2) == 8 else None
    use4 = [TSHORT[t] for t in TASKS if t in b4 and b4[t][2].startswith("qwen3-emb-4b-bag")]
    s4bag = sum(tv(sel("qwen3-emb-4b-bag")).values()) / 8 if len(sel("qwen3-emb-4b-bag")) == 8 else None

    def mn(r):
        return sum(r.values()) / len(r) if len(r) == 8 else float("nan")

    s06, s4, s8 = mn(tv(sel("qwen3-emb-0.6b"))), mn(tv(sel("qwen3-emb-4b"))), mn(tv(sel("qwen3-emb-8b")))
    s06d = mn(col_vals(P, ("qwen3-emb-0.6b", "linear__len")))
    sft, sbag = mn(tv(sel("qwen3-emb-0.6b-ft"))), mn(tv(sel("qwen3-emb-0.6b-bag")))
    bag_better = [TSHORT[t] for t in TASKS if chosen.get(t) == "bag"]
    sec32_4b = (f""" The same bag fine-tuning on Qwen3-Embedding-4B gives {s4bag:.3f} on its own (against {s4:.3f} for 4B
off the shelf), and choosing among 0.6B documents, 0.6B bags and 4B bags per task on validation (4B bags for
{', '.join(use4)}) gives <b>{lin4:.3f}</b> ({lin4 - lux_mean:+.3f} against Luxical-Two), and {lin4_v2 if lin4_v2 else float('nan'):.3f} with the n-gram dictionary only.
So scale does help once the encoder is trained as an Aug-Linear model, unlike off the shelf.""" if (lin4 and s4bag) else "")
    sec32 = f"""<p>Follow-up (Dec. 15): do larger encoders help, and can the linear model, which keeps one coefficient per
n-gram, match the MLP head? <a href="#tab-4">Table 4</a> shows that larger off-the-shelf encoders help the linear model a
little: {s06:.3f} (0.6B), {s4:.3f} (4B), {s8:.3f} (8B), so the gain levels off by 4B. <a href="#tab-5">Table 5</a> builds up
the linear model step by step. The learning rate inherited from the paper's MLP probe (1e-2) under-trains it; choosing 1e-2,
3e-3 or 1e-3 per task on validation lifts 0.6B from {s06d:.3f} to {s06:.3f}. Fine-tuning the encoder on whole documents, as
in the Aug-Linear paper, gives {sft:.3f}. Fine-tuning it instead as the Aug-Linear model itself, on bags of sampled n-grams,
gives {sbag:.3f}: better on {', '.join(TSHORT[t] for t in TASKS if t in sel('qwen3-emb-0.6b-bag') and sel('qwen3-emb-0.6b-bag')[t][0] > sel('qwen3-emb-0.6b-ft')[t][0])}
but worse on {', '.join(TSHORT[t] for t in TASKS if t in sel('qwen3-emb-0.6b-bag') and sel('qwen3-emb-0.6b-bag')[t][0] < sel('qwen3-emb-0.6b-ft')[t][0])}
(FineWeb-Edu is a judgment of whole-document quality, where whole-document fine-tuning transfers better). Choosing between the
two encoders per task on validation (bags for {', '.join(bag_better)}) gives the best linear model,
<b>{lin_best if lin_best else float('nan'):.3f}</b> ({(lin_best or float('nan')) - lux_mean:+.3f} against Luxical-Two), and
{lin_best_v2 if lin_best_v2 else float('nan'):.3f} with the n-gram dictionary only.{sec32_4b}</p>
<details><summary>How n-gram bag fine-tuning works</summary><ul>
<li>For each training document, 64 n-grams are drawn with replacement in proportion to their counts, so the mean of their
embeddings is an unbiased estimate of the mean-pooled Aug-Linear feature. Each n-gram is embedded alone (last-token pooling
after the end-of-text token, as at inference), the 64 vectors are averaged and a linear layer gives the logits; the encoder
and the layer are trained end to end with the same loss and optimizer settings as document fine-tuning (AdamW, lr 5e-5 for
0.6B and 3e-5 for 4B, 128 documents per step, one pass over the train split; small train sets get at least 600 steps, each
pass resampling the n-grams). The layer is then discarded and the fine-tuned encoder embeds every n-gram as before.</li>
<li>Throughput: n-grams are grouped by token length into widths 4, 8 and 16 to limit padding; eager attention (the SDPA
kernels need large buffers for thousands of short rows). 0.6B runs at about 13% MFU, 4B at about 11% with 8-bit AdamW
and activation checkpointing (one GPU).</li></ul></details>"""

    # ---- v1 vs v2
    v2rows = []
    for e in ("qwen3-emb-0.6b-ft", "voyage-4-nano-ft"):
        for h, t in (("linear", "len"), ("mlp", "len"), ("mlp", "tfidf_l2")):
            a, b = col_vals(P, (e, f"{h}__{t}")), col_vals(P, (e, f"{h}__{t}_v2"))
            if not b:
                continue
            hl = "linear model" if h == "linear" else "MLP head"
            v2rows.append(row(f"{cfg_label(e, t)}<span class=note>, {hl}, re-embed unseen n-grams</span>", a))
            v2rows.append(row(f"&nbsp;&nbsp;same, <b>n-gram dictionary only</b>", b))
    rows += grp("lin", "Aug-Linear, re-embed unseen n-grams, linear model (one coefficient per n-gram)", g_lin)
    rows += grp("mlp", "Aug-Linear features, re-embed unseen n-grams, 2-layer MLP head (as Luxical-Two)", g_mlp)
    if v2rows:
        rows.append(sep("Aug-Linear, n-gram dictionary only: test n-grams unseen in train dropped, no LM at test time"))
        rows += v2rows
    tab2 = (f'<div class=wide><table id=tab-2><caption><b>Table 2.</b> Test scores on the 8 Luxical 2.0 tasks (Gini for '
            f'FineWeb-Edu, macro-F1 for single-label, micro-F1 for multilabel tasks; mean of 3 seeds). Shaded row: our Luxical-Two '
            f'run with the paper\'s protocol; every diff in parentheses is against it (blue higher, red lower). "paper" rows are '
            f'copied from Luxical 2.0 Table 2. Aug-Linear rows: encoder, <i>base</i> (off the shelf) or <i>fine-tuned</i> (on '
            f'that task\'s train split), and how the n-gram embeddings are pooled: <i>sum</i> (as in the Aug-Linear paper), '
            f'<i>mean</i> (sum divided by the number of n-grams, still one coefficient per n-gram), <i>sum, L2</i> (unit-norm '
            f'document vector), <i>TF-IDF, L2</i> (each n-gram weighted by sublinear tf &times; train idf, as Luxical does). '
            f'Features are standardized on train. Each of the first two Aug-Linear blocks shows its best configuration by mean; click + to show all of them. '
            f'<i>re-embed unseen n-grams</i>: the LM embeds every n-gram of a test document; <i>n-gram dictionary only</i> drops test n-grams never seen in train, so the '
            f'model is a fixed table built from train; the model trained on the first variant\'s train features (identical for both) is applied to '
            f'the n-gram dictionary only validation and test features, for the two best (fine-tuned) encoders. A superscript on a mean gives the number '
            f'of tasks it covers when fewer than 8 (its diff is over the same tasks).</caption>'
            f'<tr><th>configuration</th><th class=mcol>mean</th>{head}</tr>{"".join(rows)}</table></div>')
    tab3 = ""
    tab4 = ""

    # ---- figure 1: means (all-8-task configurations)
    items = [("Luxical-Two (paper)", paper_lux, "paper", "Luxical 2.0 Table 2"),
             ("Luxical-Two (ours)", lux_mean, "ref", "our run, same protocol")]
    for k in ("Qwen3-Emb-0.6B", "sklearn TF-IDF", "fastText"):
        items.append((f"{k} (paper)", sum(PAPER[k]) / 8, "paper", "Luxical 2.0 Table 2"))
    for h in ("linear", "mlp"):
        for e, t in sorted(groups[h], key=keyf):
            v = col_vals(P, (e, h + (f"__{t}" if t else "")))
            if len(v) == 8 and t in ("", "len"):
                base = e.removesuffix("-ft")
                lab = f"{MLAB.get(base)}{' FT' if e.endswith('-ft') else ''}, {VAR[t]}, {'linear' if h == 'linear' else 'MLP'}"
                items.append((lab, sum(v.values()) / 8, "augft" if e.endswith("-ft") else "aug",
                              f"Aug-Linear {lab}: mean of 8 tasks, 3 seeds each"))
    fig1 = bar_fig(items, "fig-2", "Mean classification score over the 8 tasks (higher is better) for Luxical-Two, the "
                   "paper's baselines and Aug-Linear (encoder, FT = fine-tuned on the task, pooling, head).",
                   "Unweighted mean of the 8 task metrics of <a href=\"#tab-2\">Table 2</a> (sum and mean pooling rows only). "
                   "Outlined light bars: copied from the Luxical 2.0 paper; gray: our Luxical-Two run; light blue: Aug-Linear "
                   "with an off-the-shelf encoder; dark blue: with a fine-tuned encoder. Hover a bar for its source.")
    best = max(((sum(col_vals(P, (e, h + (f'__{t}' if t else ''))).values()) / 8, e, h, t)
                for h in groups for e, t in groups[h] if len(col_vals(P, (e, h + (f'__{t}' if t else '')))) == 8), default=None)
    bestlin = max(((sum(col_vals(P, (e, 'linear' + (f'__{t}' if t else ''))).values()) / 8, e, 'linear', t)
                   for e, t in groups['linear'] if len(col_vals(P, (e, 'linear' + (f'__{t}' if t else '')))) == 8), default=None)


    # ---- speed table
    def sp(name):
        return S.get(name)
    srows = []
    lx = sp("luxical-two_cpu12")
    order = [("luxical-two_cpu12", "Luxical-Two", "CPU, 12 cores", "256-d embedding, head not included"),
             ("luxical-two_cpu1", "Luxical-Two", "CPU, 1 core", "10,000 documents"),
             ("auglinear-v2_w1_cpu12", "Aug-Linear, n-gram dictionary only (coefficients)", "CPU, 12 processes", "one coefficient per train n-gram (binary task)"),
             ("auglinear-v2_w1_cpu1", "Aug-Linear, n-gram dictionary only (coefficients)", "CPU, 1 process", "10,000 documents"),
             ("auglinear-v2_w1024_cpu12", "Aug-Linear, n-gram dictionary only (1024-d vectors)", "CPU, 12 processes", "input for the MLP head (lower block of Table 2)")]
    for m, lab, _ in MODELS:
        order.append((f"auglinear-v1_{m}_gpu1", f"Aug-Linear, re-embed unseen n-grams, {lab}", "1 H100 + 12 CPU workers", "LM on every unique n-gram of each 2,048-document batch"))
        order.append((f"auglinear-v1_{m}_cache_gpu1", f"Aug-Linear, re-embed unseen n-grams, {lab}, cache", "1 H100 + 12 CPU workers", "LM only on n-grams not seen in train; others from a GPU cache"))
    for key, lab, hw, note in order:
        r = sp(key)
        if not r:
            continue
        rel = r["MiB_s"] / lx["MiB_s"] if lx else None
        cls = ' class=ref' if key == "luxical-two_cpu12" else ""
        extra_note = ""
        if "lm_ngrams" in r:
            extra_note = f"; {r['lm_ngrams']:,} LM n-grams"
        srows.append(f"<tr{cls}><td>{lab}</td><td>{hw}</td><td>{r['docs_s']:,.0f}</td><td>{r['MiB_s']:.2f}</td>"
                     f"<td>{rel:.2f}x</td><td class=note>{note}{extra_note}</td></tr>")
    host_cpu = lx["cpu"] if lx else "?"
    tab5 = (f'<div class=wide><table id=tab-3><caption><b>Table 3.</b> Throughput from raw text to document vectors or scores on the '
            f'46,743 FineWeb-Edu test documents ({lx["MiB"]:.0f} MiB UTF-8), all timed in one Slurm job on one machine '
            f'({E(host_cpu)}, H100 80GB; CPU methods pinned to 12 cores with taskset, as in the paper\'s 12-core runs). '
            f'Model loading, table building and compile warm-up are excluded. "vs Luxical" is MiB/s relative to Luxical-Two on 12 cores '
            f'(shaded). The paper reports 26.2 MiB/s (12 cores) and 3.08 MiB/s (1 core) for Luxical-Two on an AMD EPYC 9654.</caption>'
            f'<tr><th>method</th><th>hardware</th><th>docs/s</th><th>MiB/s</th><th>vs Luxical</th><th>notes</th></tr>{"".join(srows)}</table></div>')

    # ---- task table
    trows = []
    for t in TASKS:
        n, kind, met, split = TMETA[t]
        s = ng.get(t, {})
        unseen = 1 - s["train_vocab"] / s["vocab"] if s else None
        trows.append(f"<tr><td>{TNAME[t]}</td><td>{n}</td><td>{kind}</td><td>{split}</td><td>{met}</td>"
                     f"<td>{s.get('vocab', 0) / 1e6:.1f}M</td><td>{unseen:.0%}</td></tr>" if s else
                     f"<tr><td>{TNAME[t]}</td><td>{n}</td><td>{kind}</td><td>{split}</td><td>{met}</td><td>&ndash;</td><td>&ndash;</td></tr>")
    tab1 = ('<div class=wide><table id=tab-1><caption><b>Table 1.</b> The 8 tasks, built with the unmodified prepare scripts of the '
            '<a href="https://github.com/datologyai/luxical">luxical repo</a> (split sizes match the paper\'s Table 10 exactly). '
            '"n-grams" = unique word 1-2-grams over train+validation+test; "not in train" = share of those that never occur in '
            'a train document (what the n-gram dictionary only variant drops).</caption><tr><th>task</th><th>labels</th><th>type</th><th>train / val / test</th>'
            f'<th>metric</th><th>n-grams</th><th>not in train</th></tr>{"".join(trows)}</table></div>')

    # ---- costs
    emb_gpu_s = sum(v["gpu_sec_embed"] for v in costs["embed"].values())
    emb_tok = sum(v["tokens"] for v in costs["embed"].values())
    emb_mfu = [v["mfu_mean"] for v in costs["embed"].values()]
    ft_gpu_s = sum(v["train_sec"] for v in costs["finetune"].values())
    ft_mfu = [v["mfu"] for v in costs["finetune"].values()]
    gpu_h = sum(j["sec"] * j["gpus"] for j in costs.get("slurm", [])) / 3600
    cost_rows = []
    for name, v in sorted(costs["finetune"].items()):
        cost_rows.append(f"<tr><td>{E(name.replace('__', ', '))}</td><td>{v['n_train']:,} docs, {v['tokens'] / 1e6:.0f}M tokens</td>"
                         f"<td>{v['train_sec'] / 60:.1f}</td><td>{v['mfu']:.1%}</td></tr>")
    def mean8(key):
        v = col_vals(P, key)
        return sum(v.values()) / 8 if len(v) == 8 else None

    def name(b):
        if not b:
            return "pending"
        e, h, t = b[1], b[2], b[3]
        base = e.removesuffix("-ft")
        return (f"{MLAB.get(base)}{' fine-tuned' if e.endswith('-ft') else ''}, {VAR.get(t, t)} pooling, "
                f"{'linear model' if h == 'linear' else 'MLP head'}: <b>{b[0]:.3f}</b>")

    bestv = col_vals(P, (best[1], f"{best[2]}__{best[3]}")) if best else {}
    wins = [TNAME[t] for t in TASKS if t in bestv and bestv[t] > lux[t]]
    v1v2 = []
    for (e, k) in list(P):
        if k.endswith("_v2"):
            a, b = col_vals(P, (e, k[:-3])), col_vals(P, (e, k))
            v1v2 += [b[t] - a[t] for t in b if t in a]
    bv2 = mean8((best[1], f"{best[2]}__{best[3]}_v2")) if best else None
    bv2 = bv2 if bv2 is not None else float("nan")
    v2txt = (f"Dropping test n-grams unseen in train (the n-gram dictionary only variant, no LM at test time) changes the per-task scores by {min(v1v2):+.3f} to "
             f"{max(v1v2):+.3f} (<a href=\"#tab-2\">Table 2</a>); "
             f"for the best configuration the n-gram dictionary only variant scores <b>{bv2:.3f}</b> mean ({bv2 - lux_mean:+.3f} against Luxical-Two). ") if v1v2 else ""
    sp2, sp1 = sp("auglinear-v2_w1_cpu12"), sp("auglinear-v1_voyage-4-nano_gpu1")
    sp2w = sp("auglinear-v2_w1024_cpu12")
    speedtxt = (f"On the same 12 CPU cores, Aug-Linear with the n-gram dictionary only and a linear model runs at <b>{sp2['MiB_s']:.1f} MiB/s</b> "
                f"({sp2['MiB_s'] / lx['MiB_s']:.1f}x Luxical-Two's {lx['MiB_s']:.1f} MiB/s) and at {sp2w['MiB_s']:.1f} MiB/s when it "
                f"sums 1,024-d vectors for an MLP head; the re-embed unseen n-grams variant, which runs the LM on test n-grams, reaches only {sp1['MiB_s']:.2f} MiB/s "
                f"on an H100 (<a href=\"#tab-3\">Table 3</a>). ") if (lx and sp2 and sp1 and sp2w) else ""
    lin_top, lin_top_v2 = (lin4, lin4_v2) if (lin4 and lin4_v2) else (lin_best, lin_best_v2)
    lintxt = (f"<b>Follow-up</b> (<a href=\"#sec-3-2\">Sec. 3.2</a>): with a learning rate chosen on validation and the encoder "
              f"fine-tuned per task either on documents or end to end on bags of sampled n-grams (0.6B or 4B, chosen on validation), the "
              f"<b>linear</b> Aug-Linear model reaches <b>{lin_top:.3f}</b> ({lin_top - lux_mean:+.3f}) with the LM at test time and "
              f"<b>{lin_top_v2:.3f}</b> ({lin_top_v2 - lux_mean:+.3f}) with the n-gram dictionary only, a table of per-n-gram coefficients that runs "
              f"{sp2['MiB_s'] / lx['MiB_s']:.1f}x faster than Luxical-Two on CPU; larger encoders (Qwen3-Embedding-4B, 8B) "
              f"add little off the shelf but help after bag fine-tuning. ") if (lin_top and lin_top_v2 and sp2 and lx) else ""
    # ---- Fig. 1: score against speed, best Aug-Linear per condition (speeds of Table 3, measured in one job)
    def mib(k):
        return (S.get(k) or {}).get("MiB_s")

    def m8(r):
        return sum(r.values()) / 8 if len(r) == 8 else None
    mlp_v2 = max((x for x in (m8(col_vals(P, (e, f"mlp__{t}_v2"))) for e in ("qwen3-emb-0.6b-ft", "voyage-4-nano-ft")
                                for t in ("len", "tfidf_l2")) if x), default=None)
    mlp_v1 = max((x for x in (m8(col_vals(P, (e, f"mlp__{t}"))) for e, t in groups["mlp"]) if x), default=None)
    pub = m8(col_vals(P, ("voyage-4-nano", "linear")))
    q1, q12, v2l, v2m, lx12 = (mib("auglinear-v1_qwen3-emb-0.6b_cache_gpu1"), mib("auglinear-v1_voyage-4-nano_cache_gpu1"),
                               mib("auglinear-v2_w1_cpu12"), mib("auglinear-v2_w1024_cpu12"), mib("luxical-two_cpu12"))
    pts = [("Luxical-Two", lx12, lux_mean, "ref", "Luxical-Two (ours), 12 CPU cores, MLP head", (10, -6, "start")),
           ("n-gram dictionary only, linear", v2l, lin_top_v2, "cpu", "Aug-Linear, n-gram dictionary only, linear model = table of per-n-gram coefficients; "
            "12 CPU cores; encoder per task among Qwen3-Embedding 0.6B / 4B fine-tuned on documents or n-gram bags", (6, -11, "end")),
           ("n-gram dictionary only, MLP head", v2m, mlp_v2, "cpu", "Aug-Linear, n-gram dictionary only, 1,024-d n-gram vectors summed for the MLP head; "
            "12 CPU cores; Qwen3-Embedding-0.6B fine-tuned on documents", (0, 16, "middle")),
           ("re-embed unseen n-grams, linear", q1, lin_best, "gpu", "Aug-Linear, re-embed unseen n-grams, linear model, "
            "Qwen3-Embedding-0.6B fine-tuned on documents or n-gram bags; one H100 (n-grams seen in train cached)", (10, 4, "start")),
           ("re-embed unseen n-grams, MLP head", q1, mlp_v1, "gpu", "Aug-Linear, re-embed unseen n-grams, MLP head, Qwen3-Embedding-0.6B fine-tuned on "
            "documents; one H100 (n-grams seen in train cached)", (10, 4, "start")),
           ("Aug-Linear as published", q12, pub, "pub", "Aug-Linear as in the paper: voyage-4-nano off the shelf, sum of n-gram "
            "embeddings, linear model, lr 1e-2; one H100 (n-grams seen in train cached)", (9, 4, "start"))]
    pts = [p for p in pts if p[1] and p[2]]
    LEG = {
        "Luxical-Two": "our run of the released Luxical-Two model (TF-IDF-weighted subword 1-5-grams, 256-d vector, MLP head).",
        "n-gram dictionary only, linear": "a linear model with one coefficient per n-gram seen in train, summed over the document's "
                     "n-grams, so no LM runs at test time. Encoder per task among Qwen3-Embedding-0.6B and 4B, fine-tuned on "
                     "documents or on n-gram bags (chosen on validation); the encoder does not change the speed.",
        "n-gram dictionary only, MLP head": "the same features with Luxical-Two's MLP head: cached 1,024-d vectors of the train n-grams, "
                       "averaged per document; Qwen3-Embedding-0.6B fine-tuned on documents.",
        "re-embed unseen n-grams, linear": "a linear model; the LM embeds the test n-grams unseen in train (seen ones come from a cache); "
                     "Qwen3-Embedding-0.6B fine-tuned on documents or n-gram bags. With the 4B encoder it reaches "
                     f"{lin4 or float('nan'):.3f}, speed not measured.",
        "re-embed unseen n-grams, MLP head": "the same features with Luxical-Two's MLP head; Qwen3-Embedding-0.6B fine-tuned on documents.",
        "Aug-Linear as published": "the original Aug-Linear recipe: voyage-4-nano off the shelf, sum of the n-gram embeddings, "
                                   "linear model (lr 1e-2), re-embed unseen n-grams.",
    }
    fig0 = scatter_fig(
        pts, [("Qwen3-Embedding-0.6B, whole document (paper)", sum(PAPER["Qwen3-Emb-0.6B"]) / 8),
              ("sklearn TF-IDF and fastText (paper)", sum(PAPER["fastText"]) / 8)], "fig-1",
        "Mean classification score over the 8 Luxical 2.0 tasks against throughput (higher and further right is better). "
        "Circles: CPU (12 cores); squares: one H100; gray: Luxical-Two; blue: Aug-Linear."
        + "<ul style='margin:.3rem 0 0 1.1rem;padding:0'>" + "".join(
            f"<li><b>{lab}</b> ({v:.3f}, {x:.1f} MiB/s): {LEG[lab]}</li>" for lab, x, v, *_ in pts) +
        "<li><b>dashed lines</b>: scores reported in the Luxical 2.0 paper for Qwen3-Embedding-0.6B embedding the whole "
        "document and for sklearn TF-IDF and fastText (both 0.761); their speed was not measured here.</li></ul>",
        "Scores: test, mean of 3 seeds per task (<a href=\"#tab-2\">Table 2</a>, <a href=\"#tab-5\">Table 5</a>); "
        "encoder and learning rate chosen per task on validation. Speeds: raw text to scores, measured in one job on the "
        "same machine (<a href=\"#tab-3\">Table 3</a>). Dashed lines: paper baselines whose speed we did not measure. Hover a point for its setup.")

    cov = [v["train_vocab"] / v["vocab"] for v in ng.values()] or [0]

    def m8(e, k):
        v = mean8((e, k))
        return f"{v:.3f}" if v is not None else "pending"

    def ftgain(m):
        try:
            return "/".join(f"{mean8((m + '-ft', h + '__len')) - mean8((m, h + '__len')):+.3f}" for h in ("linear", "mlp"))
        except TypeError:
            return "pending"

    def gap(t):
        return f"{bestv[t] - lux[t]:+.3f}" if t in bestv else "?"

    losses = ", ".join(f"{TNAME[t]} ({gap(t)})" for t in sorted(bestv, key=lambda t: bestv[t] - lux[t])[:3]) if bestv else ""

    analysis = f"""<ul>
<li><b>Pooling matters more than the encoder.</b> The plain sum of the Aug-Linear paper ties the model to document length:
FineWeb-Edu, Amazon and StackOverflow documents vary from a few dozen to thousands of n-grams, so after standardization the
long documents dominate. Dividing by the n-gram count (still one coefficient per n-gram) lifts voyage-4-nano from
{m8('voyage-4-nano', 'linear')} to {m8('voyage-4-nano', 'linear__len')} (linear model) and from {m8('voyage-4-nano', 'mlp')} to
{m8('voyage-4-nano', 'mlp__len')} (MLP head). TF-IDF weighting with L2 normalization, Luxical's own weighting, gives the same as
the mean ({m8('voyage-4-nano-ft', 'linear__tfidf_l2')} vs {m8('voyage-4-nano-ft', 'linear__len')} with the fine-tuned encoder).</li>
<li><b>Fine-tuning helps every encoder.</b> With mean pooling, fine-tuning on each task's train split adds
{ftgain('qwen3-emb-0.6b')} for Qwen3-Embedding-0.6B and {ftgain('voyage-4-nano')} for voyage-4-nano (linear model / MLP
head). The gains are modest because the encoder is tuned
on whole documents but then embeds isolated 1-2-grams, so only part of what it learns transfers to the n-gram vectors.</li>
<li><b>Where the gap is.</b> Per task, the best configuration trails Luxical-Two most on {losses}: tasks where longer
phrases and document-level style matter, and where Luxical's subword 1-5-grams and its distillation from four full-document
embedding models help, while Aug-Linear sees only word 1-2-grams. It is ahead on GoEmotions ({gap('goemotions')}), short
Reddit comments with 29k training examples, where an LM's prior on what a word or bigram means matters more than weights
learned from little data, and on Language ID ({gap('language_id')}).</li>
<li><b>Encoders.</b> Off the shelf, voyage-4-nano and Qwen3-Embedding-0.6B are close ({m8('voyage-4-nano', 'mlp__len')}
and {m8('qwen3-emb-0.6b', 'mlp__len')}, mean pooling, MLP head). After fine-tuning Qwen3 is best
({m8('qwen3-emb-0.6b-ft', 'mlp__len')}, against {m8('voyage-4-nano-ft', 'mlp__len')} for voyage-4-nano).</li>
<li><b>Re-embedding unseen n-grams vs the n-gram dictionary only.</b> Unseen n-grams carry little signal once the table covers all train n-grams ({min(cov):.0%}-{max(cov):.0%} of all n-grams per task,
<a href="#tab-1">Table 1</a>), so dropping them changes the per-task scores by {min(v1v2):+.3f} to {max(v1v2):+.3f} (<a href="#tab-2">Table 2</a>). The n-gram dictionary only variant is the one to deploy:
it is a hash-table lookup plus a sum, {sp2['MiB_s'] / lx['MiB_s']:.1f}x faster than Luxical-Two on CPU with a linear model,
while re-embedding unseen n-grams is {lx['MiB_s'] / sp1['MiB_s']:.0f}x slower than Luxical-Two even with an H100, because the LM must embed millions of new n-grams per batch.
With an MLP head the n-gram dictionary only variant must sum 1,024-d vectors and becomes {lx['MiB_s'] / sp2w['MiB_s']:.1f}x slower than Luxical-Two (256-d,
3M rows, embedding-bag).</li>
</ul>""" if (best and lx and sp2 and sp2w) else "<p>pending</p>"
    nextsteps = """<ul>
<li>Longer n-grams (word 3-grams or subword 1-5-grams as in Luxical) to target the FineWeb-Edu and StackOverflow gaps; the
table grows about 3x per added order, so keep the n-gram dictionary only (train n-grams only) and prune by document frequency.</li>
<li>Bag fine-tuning loses to document fine-tuning on FineWeb-Edu and GoEmotions (<a href="#tab-5">Table 5</a>); a mixed
objective (document loss plus bag loss) or a short document fine-tune followed by bag fine-tuning could give one encoder that
is good on all tasks, instead of choosing per task.</li>
<li>Reduce the cached vectors to 256-d (PCA or Matryoshka truncation) so the MLP-head variant of the n-gram dictionary only matches Luxical-Two's speed.</li>
</ul>"""

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Aug-Linear vs Luxical-Two</title><link rel=stylesheet href="../../compress_v1/reports/theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
.note{{color:var(--text-3);font-size:.8em}} table td,table th{{white-space:nowrap}} table{{font-size:.78rem}} .wide caption{{white-space:normal}} #tab-2 .dd,#tab-4 .dd,#tab-5 .dd{{display:block;line-height:1.1}} #tab-5 td.setup{{white-space:normal;min-width:24rem;max-width:30rem;text-align:left;font-size:.95em;color:var(--text-2)}} #tab-5 td.lname{{white-space:normal;min-width:9rem;max-width:11rem}} #tab-5 td.num{{color:var(--text-3)}} #tab-5 td.lname,#tab-5 th:nth-child(2),#tab-5 th:nth-child(4){{text-align:left}} #tab-5 .capw{{position:sticky;left:0;width:min(58rem,calc(100vw - 4rem));white-space:normal}} #tab-5 .pick{{display:block;font-size:.62rem;color:var(--text-3);white-space:nowrap}} #tab-2 td:first-child{{white-space:normal;max-width:17rem}} #tab-3 td:first-child{{white-space:normal;max-width:16rem}} td.note{{white-space:normal;min-width:16rem;text-align:left}} .sub{{color:var(--text-3);font-size:.85em}} tr.grp td{{background:#f3f6fa}} .mcol{{border-right:2px solid var(--track)}}</style></head><body>
<nav class=topnav><a href="../../compress_v1/reports/index.html">&larr; All reports</a></nav>
<h1>01. Aug-Linear as a baseline for Luxical 2.0</h1>
<p class=sub>Generated {tz} ET.</p>
{fig0}
<ul class=lead>
<li><b>Goal</b>: check whether Aug-Linear (<a href="https://www.nature.com/articles/s41467-023-43713-1">Singh et al., Nat. Commun. 2023</a>) beats Luxical-Two on the Luxical 2.0 classification suite (<a href="#tab-2">Table 2</a>), first in accuracy, then in speed (<a href="#tab-3">Table 3</a>).</li>
<li><b>Data</b>: the paper's 8 tasks (<a href="#tab-1">Table 1</a>), rebuilt with the <a href="https://github.com/datologyai/luxical">luxical repo</a>'s prepare scripts. StackOverflow Tags uses an approximate StackSample (Kaggle-only) rebuilt from <a href="https://huggingface.co/datasets/mikex86/stackoverflow-posts">mikex86/stackoverflow-posts</a>.</li>
<li><b>Aug-Linear</b>: word 1-2-grams of each document, each embedded by an encoder (<a href="{MODELS[0][2]}">voyage-4-nano</a>, <a href="{MODELS[1][2]}">Qwen3-Embedding-0.6B</a>), off the shelf or first fine-tuned on the task's train split; document vector = sum (as in the Aug-Linear paper) or mean of the n-gram embeddings; linear model fit on train (early stopping on validation), or the paper's MLP head for comparison.</li>
<li><b>Evaluation</b>: the paper's protocol through the luxical repo's <code>embeval</code> (3 seeds, early stopping, multilabel threshold tuned on validation); test metrics as in the paper's Table 2.</li>
<li><b>Layout</b>: <a href="#fig-1">Fig. 1</a> score against speed, <a href="#sec-1">Sec. 1</a> background, <a href="#sec-2">Sec. 2</a> design, <a href="#sec-3">Sec. 3</a> results, <a href="#sec-4">Sec. 4</a> analysis, <a href="#sec-5">Sec. 5</a> next steps.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p><a href="https://arxiv.org/abs/2612.17639">Luxical 2.0</a> (DatologyAI, Dec. 2026) maps a document's TF-IDF-weighted subword 1-5-grams
through a 3M-row embedding table and a small MLP to a 256-d vector, distilled from four transformer embedding models. With a 2-layer MLP head
on the frozen vector it scores 0.768 on its 8-task suite (paper Table 2), above sklearn TF-IDF and fastText (0.761) and within 1.3 points of
Qwen3-Embedding-0.6B (0.781), while embedding text at tens of MiB/s on a CPU.</p>
<p><a href="https://www.nature.com/articles/s41467-023-43713-1">Aug-Linear</a> builds a linear model on the sum of LM embeddings of a
document's n-grams. Because the model is linear in that sum, it reduces to one coefficient per n-gram, so it can run either with the LM at test
time (re-embed unseen n-grams) or from a cached table of train n-grams (n-gram dictionary only: no LM at test time). Both methods sum vectors of cached
n-grams; Luxical learns its table by distillation and adds a non-linear MLP, Aug-Linear takes its vectors from an LM.</p>

<h2 id=sec-2>2. Experiment design</h2>
{tab1}
<ul>
<li><b>Luxical-Two</b>: <a href="https://huggingface.co/DatologyAI/luxical-two">DatologyAI/luxical-two</a> through the native <code>luxical</code> API on CPU, then <code>embeval</code>'s 2-layer ReLU MLP (width 384, AdamW lr 1e-2, batch 4,096 (n/4 for Book Genres), early stopping patience 10 on validation loss, 3 seeds), exactly as Appendix D.1.</li>
<li><b>Aug-Linear n-grams</b>: documents split into word tokens (Unicode <code>\\w+</code> runs and single punctuation marks, case kept), all 1- and 2-grams of the full document counted. Each unique n-gram is embedded alone by the encoder (mean pooling for voyage-4-nano, truncated to its 1,024-d Matryoshka prefix; last-token pooling with the appended end-of-text token for Qwen3-Embedding).</li>
<li><b>Fine-tuning</b> (as in the Aug-Linear paper): encoder + same pooling + linear head trained on the task's train split only (full documents truncated to 256 tokens, 1 epoch, AdamW, batch 128, lr 4e-5 / 3e-5 for voyage / Qwen3, 5% warmup then linear decay). The head is discarded; the fine-tuned encoder embeds the n-grams.</li>
<li><b>Aug-Linear model</b>: features standardized on train, then a linear layer trained with the same <code>embeval</code> trainer, early stopping and metrics as the MLP probe (logistic regression for binary and multilabel tasks, softmax regression for multiclass). The lower block of <a href="#tab-2">Table 2</a> instead feeds the same features to the paper's MLP head.</li>
<li><b>Re-embed unseen n-grams vs n-gram dictionary only</b>: the first uses every n-gram of a test document (the LM embeds n-grams never seen in train); the second keeps only n-grams seen in train, i.e. a fixed table of per-n-gram coefficients and no LM at test time (<a href="#tab-2">Table 2</a>).</li>
<li><b>Speed</b> (<a href="#tab-3">Table 3</a>): one Slurm job on one machine times Luxical-Two (native <code>luxical</code>, Rust tokenizer + Numba), Aug-Linear with the n-gram dictionary only (Python dict lookup of word 1-2-grams in forked worker processes; tables filled with random values, which does not change the work) and the re-embed unseen n-grams variant (CPU workers extract n-grams, one H100 embeds each batch's unique n-grams).</li>
</ul>

<h2 id=sec-3>3. Results</h2>
{fig1}
{tab2}
{tab4}
{tab5}
<h3 id=sec-3-2>3.2 Larger encoders and the linear model</h3>
{sec32}
{tab5x}
{tab6}

<h2 id=sec-4>4. Analysis</h2>
{analysis}

<h2 id=sec-5>5. Next steps</h2>
{nextsteps}

<details><summary>Computational cost</summary>
<ul>
<li>All GPU work ran as P4 Slurm jobs on 1-2 H100s each (the cluster had no free full nodes). N-gram embedding: {emb_gpu_s / 3600:.2f} GPU-hours of LM time
({emb_tok / 1e9:.2f}B tokens) at {min(emb_mfu, default=0):.0%}-{max(emb_mfu, default=0):.0%} MFU (eager attention + <code>torch.compile</code>, n-grams bucketed by exact token length so batches need no padding; up from 9-12% before tuning).
Fine-tuning: {ft_gpu_s / 3600:.2f} GPU-hours at {min(ft_mfu, default=0):.0%}-{max(ft_mfu, default=0):.0%} MFU (SDPA, <code>torch.compile</code> on fixed [128, 256] batches, pre-tokenized inputs; up from 6-8%; the low values are Book Genres and GoEmotions, whose few hundred steps are dominated by compilation). MFU = 6 (training) or 2 (inference) &times; non-embedding parameters &times; real tokens / time / 989 TFLOP/s.</li>
<li>Total including document loading, sparse sums, probes, MFU tuning and the speed job: {gpu_h:.1f} H100 GPU-hours = <b>{gpu_h / 8:.2f} H100 node-hours</b> over {len(costs['slurm'])} Slurm jobs.</li>
<li>CPU (dev node): dataset preparation, n-gram counting (about 4 min for the largest task with 48 processes), pre-tokenization, Luxical-Two embeddings.</li>
</ul>
<table id=tab-6><caption><b>Table 6.</b> Fine-tuning runs (minutes of one H100, MFU).</caption><tr><th>run</th><th>data</th><th>minutes</th><th>MFU</th></tr>{''.join(cost_rows)}</table>
</details>

<details><summary>Reproducibility</summary>
<pre>
cd ~/misc/ilogs/research/aug-linear          # uv venv .venv -> /data20/chandan.singh/venvs/aug-linear (pyproject.toml)
# data: luxical repo clone at /data20/chandan.singh/cache/aug-linear/luxical_repo; splits in ~/.cache/embeval_tasks (-> /data20)
scripts/launch_prepare.sh fineweb_edu amazon_products arxiv_subject language_id programming_language_id book_genres goemotions
.venv/bin/python scripts/build_stacksample_approx.py && scripts/launch_prepare.sh stackoverflow_tags
scripts/luxical_all.sh &lt;tasks&gt;                         # Luxical-Two embeddings + MLP probe (CPU)
scripts/cpu_prep.sh &lt;tasks&gt;                            # n-gram counts + pre-tokenization (CPU)
sbatch -J ilal01-voyage scripts/ilal01_gpus.sbatch "scripts/pipeline_model.sh voyage-4-nano 4e-5 &lt;tasks&gt;"   # and qwen3-emb-0.6b 3e-5
# pooling variants and the n-gram dictionary only variant (EMB = voyage-4-nano[-ft], qwen3-emb-0.6b[-ft]), 1 GPU each:
sbatch --gres=gpu:1 --cpus-per-task=24 scripts/ilal01_gpus.sbatch "scripts/gpu_probe.sh EMB 'linear mlp' '--norm len --tag len' &lt;tasks&gt;"
sbatch --gres=gpu:1 --cpus-per-task=24 scripts/ilal01_gpus.sbatch "scripts/gpu_probe.sh EMB 'linear mlp' '--norm len --v2 --tag len_v2' &lt;tasks&gt;"
sbatch --gres=gpu:1 --cpus-per-task=24 scripts/ilal01_gpus.sbatch "scripts/gpu_probe.sh EMB 'mlp' '--feat _tfidf --norm l2 --tag tfidf_l2' &lt;tasks&gt;"
sbatch scripts/ilal01_speed.sbatch
# Sec. 3.2: larger encoders (qwen3-emb-4b, qwen3-emb-8b; same tokens as 0.6B: ln -s qwen3-emb-0.6b WORK/tok/qwen3-emb-4b)
sbatch scripts/ilal01_gpus.sbatch "scripts/gpu_embed.sh qwen3-emb-4b qwen3-emb-4b base &lt;tasks&gt;"
# linear-model learning rates (repeat for every EMB; also with --v2 and tag suffix _v2):
sbatch --gres=gpu:1 --cpus-per-task=24 scripts/ilal01_gpus.sbatch "scripts/gpu_probe.sh EMB linear '--norm len --lr 1e-3 --tag len_lr1e-3' &lt;tasks&gt;"
sbatch --gres=gpu:1 --cpus-per-task=24 scripts/ilal01_gpus.sbatch "scripts/gpu_probe.sh EMB linear '--norm len --lr 3e-3 --tag len_lr3e-3' &lt;tasks&gt;"
# n-gram bag fine-tuning (0.6B: --lr 5e-5 --bs 128; 4B: --lr 3e-5 --optim adam8bit --grad-ckpt; Language ID 4B: --bs 64),
# then embed with the bag checkpoint into EMB=&lt;model&gt;-bag and probe as above
sbatch scripts/ilal01_gpus.sbatch "SUF=_bag ATTN=eager scripts/gpu_finetune.sh qwen3-emb-4b '--bag 64 --bs 128 --lr 3e-5 --compile --optim adam8bit --grad-ckpt --min-steps 600' &lt;tasks&gt;" \
  "scripts/gpu_embed.sh qwen3-emb-4b qwen3-emb-4b-bag auto_bag &lt;tasks&gt;"
.venv/bin/python -m al.select                # per-task choice of learning rate and encoder on validation
.venv/bin/python report_01.py
</pre>
<p>Prompt for a coding agent: "Reproduce the main classification result (Table 2) of arXiv 2612.17639 (Luxical 2.0) with the
datologyai/luxical repo's evaluations/*/prepare.py scripts and embeval probe, and add Aug-Linear (Singh et al., Nat. Commun. 2023) as a
baseline: sum the embeddings of every word 1-2-gram of a document from voyageai/voyage-4-nano and Qwen/Qwen3-Embedding-0.6B
(off the shelf and fine-tuned on each task's train split), fit a linear model (and the paper's MLP head) on the sum and on the mean of the n-gram embeddings,
compare re-embedding unseen test n-grams with the LM against an n-gram dictionary built from train only, and time both against Luxical-Two on 12 CPU cores
and one H100. Then try Qwen3-Embedding-4B and 8B, choose the linear model's learning rate per task on validation, and
fine-tune the encoder end to end as an Aug-Linear model on 64 sampled n-grams per document (train split only), choosing per task
on validation between document- and bag-fine-tuned encoders. Code: research/aug-linear/al/*.py and scripts/*.sh; results in research/aug-linear/results; report via report_01.py."</p>
</details>
</body></html>
"""


def main():
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render())
    print("wrote", OUT)
    subprocess.run([sys.executable, str(HERE.parent / "compress_v1" / "reports" / "make_index.py")], check=True)


if __name__ == "__main__":
    main()
