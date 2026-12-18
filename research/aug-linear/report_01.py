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


def scatter_fig(pts, lines, fid, cap, sub):
    """Mean score (y) against throughput (x, log scale). pts: (label, MiB/s, score, kind, tooltip, (dx, dy, anchor));
    kind: ref (Luxical-Two), cpu (Aug-Linear), pub (unused). lines: (label, score)."""
    import math
    import re
    W, H, L, R, T, B = 760, 430, 56, 24, 12, 40
    x0, x1, y0, y1 = 2.0, 3000.0, 0.69, 0.79
    X = lambda v: L + (math.log10(v) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) * (W - L - R)
    Y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{E(re.sub('<[^>]+>', ' ', cap))}" style="max-width:{W}px;font:12px system-ui,sans-serif">']
    for v in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000):
        o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{H - B}" stroke="var(--track)"/>'
                 f'<text x="{X(v):.1f}" y="{H - B + 15}" text-anchor="middle" fill="var(--text-3)">{v:g}</text>')
    for k in range(6):
        v = y0 + k * (y1 - y0) / 5
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="var(--track)"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="var(--text-3)">{v:.2f}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" fill="var(--text-2)">throughput, MiB of raw text per second (log scale)</text>'
             f'<text transform="translate(13,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)">mean score, 8 tasks</text>')
    for k, (lab, v) in enumerate(lines):  # labels at the right end: first above its line, the others below
        ty = Y(v) - 4 if k == 0 else Y(v) + 13
        o.append(f'<g><title>{E(lab)}: {v:.3f} (paper; speed not measured here)</title><line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" '
                 f'y2="{Y(v):.1f}" stroke="var(--text-3)" stroke-dasharray="4 3"/><text x="{W - R - 4}" y="{ty:.1f}" '
                 f'text-anchor="end" fill="var(--text-3)" font-size="11">{E(lab)} {v:.3f}</text></g>')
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

    # ---- performance: one row per configuration, task columns, diffs vs our Luxical-Two run
    ref = lux
    MLAB = {m: lab for m, lab, _ in MODELS}
    VAR = {"": "sum", "len": "mean", "l2": "sum, L2", "tfidf_l2": "TF-IDF, L2"}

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
    rows = [row("Luxical-Two <span class=note>ours, MLP head</span>", lux, " class=ref", diff=False),
            row("Luxical-Two <span class=note>paper</span>", dict(zip(TASKS, PAPER["Luxical-Two"])))]
    for k in ("Qwen3-Emb-0.6B", "sklearn TF-IDF", "fastText"):
        rows.append(row(f"{k} <span class=note>paper</span>", dict(zip(TASKS, PAPER[k]))))
    for lab, key in (("Qwen3-Emb-0.6B <span class=note>ours, MLP head</span>", ("qwen3-emb-0.6b-docs", "mlp")),
                     ("sklearn TF-IDF <span class=note>ours</span>", ("sklearn-tfidf", "tfidf")),
                     ("fastText <span class=note>ours</span>", ("fasttext", "fasttext"))):
        if col_vals(P, key):  # rerun with the paper's settings to time training (Table 4)
            rows.append(row(lab, col_vals(P, key)))
    P1_ENC = ("voyage-4-nano", "qwen3-emb-0.6b")
    groups = {"linear": []}
    for (emb, key) in P:
        if emb == "luxical-two":
            continue
        head_, _, tag = key.partition("__")
        if head_ != "linear":
            continue
        # Table 2 covers the phase-1 grid only; Sec. 3.2 runs (4B, 8B, bags, lr tags) have their own tables
        if emb.removesuffix("-ft") not in P1_ENC or tag not in ("", "len", "l2", "tfidf_l2"):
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

    # ---- the linear model step by step (Table 4)
    from al.select import select as sel

    def tv(r):
        return {t: x[0] for t, x in r.items()}

    # Table 4 rows come from the imodelsX API runs (al.run_api; results/probe/<emb>-api) once all 8 tasks are in,
    # else from the earlier pipeline's runs of the same recipe
    def api(e):  # rows 5-6 (n-gram bags): the imodelsX 1.2.0 runs (<emb>-pack) once all 8 tasks are in
        for suf in (("-pack", "-api") if e.endswith("-bag") else ("-api",)):
            if len(list((RES / "api" / (e + suf)).glob("*.json"))) == 8:
                return e + suf
        return e

    _sel = sel

    def sel(e, *a, **k):  # noqa: F811
        return _sel(api(e), *a, **k)

    dict_speedup = ((S.get("auglinear-dict_cpu12") or {}).get("MiB_s", float("nan"))
                    / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")))
    dict_speedup1 = ((S.get("auglinear-dict_cpu1") or {}).get("MiB_s", float("nan"))
                     / (S.get("luxical-two_cpu1") or {}).get("MiB_s", float("nan")))
    ENC_SHORT = {"qwen3-emb-0.6b": "", "qwen3-emb-0.6b-ft": "0.6B doc", "qwen3-emb-0.6b-bag": "0.6B bags", "qwen3-emb-4b-bag": "4B bags"}
    LR_SHORT = {"len": "lr 1e-2", "len_lr3e-3": "lr 3e-3", "len_lr1e-3": "lr 1e-3"}

    def picks(r):
        """Per-task note of what validation picked: 'emb:tag' or 'tag' -> e.g. '4B bags, lr 1e-3'."""
        out = {}
        for t, (_, _, g) in r.items():
            e, tag = g.split(":") if ":" in g else ("", g)
            out[t] = ", ".join(x for x in (ENC_SHORT.get(e, e), LR_SHORT.get(tag, tag)) if x)
        return out

    row1 = col_vals(P, ("qwen3-emb-0.6b-api-sum", "linear__sum"))
    row1 = row1 if len(row1) == 8 else col_vals(P, ("qwen3-emb-0.6b", "linear"))
    # (name, setup, test scores, per-task picks or None, bold)
    ladder = [
        ("sum pooling", "Qwen3-Embedding-0.6B off the shelf embeds every word 1-2-gram seen in train; the document vector is the "
         "<b>sum</b> of its n-gram embeddings (as in the Aug-Linear paper); a linear model is trained on it with learning rate 1e-2 "
         "(the value Luxical's probe uses for its MLP head).", row1, None, False),
        ("mean pooling", "Divide the sum by the document's number of n-grams (<b>mean</b>), so long documents no longer get "
         "larger feature values. Still one coefficient per n-gram.", col_vals(P, (api("qwen3-emb-0.6b"), "linear__len")), None, False),
        ("learning rate per task", "Train the linear model with learning rates 1e-2, 3e-3 and 1e-3, and keep, for each task, "
         "the one with the best validation score (shown under each task).", tv(sel("qwen3-emb-0.6b")), picks(sel("qwen3-emb-0.6b")), False),
        ("fine-tune on documents", "Before embedding the n-grams, fine-tune the encoder on the task's train documents (whole "
         "documents truncated to 256 tokens, last-token pooling as for the n-grams, and a linear layer, one epoch at learning rate 3e-5), as in the Aug-Linear paper. Learning rate chosen as in row 3.",
         tv(sel("qwen3-emb-0.6b-ft")), picks(sel("qwen3-emb-0.6b-ft")), False),
        ("fine-tune on n-gram bags", "Instead of row 4, fine-tune the encoder as an Aug-Linear model: for each train document, "
         "64 of its n-grams are sampled in proportion to their counts, each embedded alone, averaged, then a linear layer. The "
         "encoder is trained on the same kind of input it sees when building features (single n-grams).",
         tv(sel("qwen3-emb-0.6b-bag")), picks(sel("qwen3-emb-0.6b-bag")), False),
        ("4B, n-gram bags (main version)", "Row 5 with the larger Qwen3-Embedding-4B as the encoder. The main version of this "
         f"report (<a href=\"#fig-1\">Fig. 1</a>), {dict_speedup:.0f}x faster than Luxical-Two on 12 CPU cores ({dict_speedup1:.0f}x on 1 core).", tv(sel("qwen3-emb-4b-bag")),
         picks(sel("qwen3-emb-4b-bag")), True),
    ]

    # train time per row, H100 GPU-hours over the 8 tasks: fine-tuning + n-gram embedding + linear fits (all on GPU)
    COST = json.loads((RES / "costs.json").read_text())
    PROBE_SEC = {}
    for f in (RES / "probe").glob("*/*.json"):
        r = json.loads(f.read_text())
        PROBE_SEC[(f.parent.name, f.stem.split("__", 1)[1])] = PROBE_SEC.get((f.parent.name, f.stem.split("__", 1)[1]), 0) + r.get("probe_sec", 0)

    def train_api(out):
        """(fine-tuning, n-gram embedding, linear fits) GPU-hours from the imodelsX API runs' own timings."""
        R = [json.loads(f.read_text()) for f in (RES / "api" / out).glob("*.json")]
        g = lambda k: sum(r["timings_sec"].get(k, 0) for r in R) / 3600
        return g("finetune"), g("embed"), g("fit_linear") + sum(r.get("refit_9_linear_sec", 0) for r in R) / 3600

    def train_gpu_h(emb, ft, tags):
        e = sum(v["gpu_sec_embed"] for k, v in COST["embed"].items() if k.split("/")[0] == emb) / 3600
        f = sum(v["train_sec"] for k, v in COST["finetune"].items() if ft and k.startswith(ft + "__")
                and k.endswith("_bag") == ft_bag(ft, emb)) / 3600
        p = sum(PROBE_SEC.get((emb, t), 0) for t in tags) / 3600
        return f, e, p

    def ft_bag(ft, emb):
        return emb.endswith("-bag")

    LR3 = ("linear__len", "linear__len_lr3e-3", "linear__len_lr1e-3")
    TRAIN_OLD = [train_gpu_h("qwen3-emb-0.6b", None, ("linear",)), train_gpu_h("qwen3-emb-0.6b", None, ("linear__len",)),
             train_gpu_h("qwen3-emb-0.6b", None, LR3), train_gpu_h("qwen3-emb-0.6b-ft", "qwen3-emb-0.6b", LR3),
             train_gpu_h("qwen3-emb-0.6b-bag", "qwen3-emb-0.6b", LR3), train_gpu_h("qwen3-emb-4b-bag", "qwen3-emb-4b", LR3)]
    API_OUT = ["qwen3-emb-0.6b-api-sum", "qwen3-emb-0.6b-api", "qwen3-emb-0.6b-api", "qwen3-emb-0.6b-ft-api",
               api("qwen3-emb-0.6b-bag"), api("qwen3-emb-4b-bag")]
    TRAIN = [train_api(o) if len(list((RES / "api" / o).glob("*.json"))) == 8 else t for o, t in zip(API_OUT, TRAIN_OLD)]
    # 3.3: the same recipe (rows 5-6) run with imodelsX 1.1.0 and 1.2.0: per-task times and scores
    def api_runs(out):
        return {f.stem: json.loads(f.read_text()) for f in (RES / "api" / out).glob("*.json")}

    def best_test(out, t):
        rs = [json.loads(f.read_text()) for f in (RES / "probe" / out).glob(f"{t}__linear__len*.json")]
        return max(rs, key=lambda r: r["validation"])["test"] if rs else float("nan")

    PAIRS = [("0.6B", "qwen3-emb-0.6b-bag-api", "qwen3-emb-0.6b-bag-pack"), ("4B", "qwen3-emb-4b-bag-api", "qwen3-emb-4b-bag-pack")]
    PAIRS = [(m, a, b) for m, a, b in PAIRS if len(api_runs(b)) == 8 and len(api_runs(a)) == 8]
    tab_speed, sec33, sec33_note = "", "", ""
    if PAIRS:
        def mins(a, b, k):
            x, y = a["timings_sec"][k] / 60, b["timings_sec"][k] / 60
            return f'<td class=num>{x:.1f} &rarr; {y:.1f} <span class=sub>({x / y:.1f}x)</span></td>'
        hdr = "".join(f'<th colspan=3>{m}</th>' for m, _, _ in PAIRS)
        sub = "".join('<th class=num>fine-tuning, min</th><th class=num>n-gram embedding, min</th><th class=num>test</th>' for _ in PAIRS)
        body, tot = [], {m: [0, 0, 0, 0, [], []] for m, _, _ in PAIRS}
        for t in TASKS:
            cells = ""
            for m, a, b in PAIRS:
                ra, rb = api_runs(a)[t], api_runs(b)[t]
                ta, tb = best_test(a, t), best_test(b, t)
                cells += mins(ra, rb, "finetune") + mins(ra, rb, "embed") + f'<td class=num>{tb:.3f}{dd(tb, ta)}</td>'
                T_ = tot[m]
                T_[0] += ra["timings_sec"]["finetune"]; T_[1] += rb["timings_sec"]["finetune"]
                T_[2] += ra["timings_sec"]["embed"]; T_[3] += rb["timings_sec"]["embed"]
                T_[4].append(ta); T_[5].append(tb)
            body.append(f'<tr><td>{TSHORT.get(t, t)}</td>{cells}</tr>')
        cells = ""
        for m, _, _ in PAIRS:
            T_ = tot[m]
            ma, mb = sum(T_[4]) / 8, sum(T_[5]) / 8
            cells += (f'<td class=num><b>{T_[0] / 3600:.1f} &rarr; {T_[1] / 3600:.1f} GPU-h</b> <span class=sub>({T_[0] / T_[1]:.1f}x)</span></td>'
                      f'<td class=num><b>{T_[2] / 3600:.1f} &rarr; {T_[3] / 3600:.1f} GPU-h</b> <span class=sub>({T_[2] / T_[3]:.1f}x)</span></td>'
                      f'<td class=num><b>{mb:.3f}</b>{dd(mb, ma)}</td>')
        body.append(f'<tr class=grp><td><b>8 tasks</b> (sum; mean)</td>{cells}</tr>')
        tab_speed = (f'<table id=tab-5><caption><b>Table 5.</b> Rows 5 and 6 of <a href="#tab-4">Table 4</a> (fine-tuning on n-gram bags) '
                     'run with imodelsX 1.1.0 and 1.2.0: minutes of one H100 per task (1.1.0 &rarr; 1.2.0, speedup in parentheses) and the '
                     'test score with 1.2.0 (diff against 1.1.0 in parentheses; blue higher, red lower; learning rate picked on validation as '
                     'in Table 4). Same settings, data and seed; only the library version differs.</caption>'
                     f'<tr><th></th>{hdr}</tr><tr><th>task</th>{sub}</tr>{"".join(body)}</table>')
        fw = [(n, best_test(o, "fineweb_edu")) for n, o in (("1.1.0, seed 0", "qwen3-emb-0.6b-bag-api"), ("1.2.0, seed 0", "qwen3-emb-0.6b-bag-pack"),
              ("1.2.0, seed 1", "qwen3-emb-0.6b-bag-pack-s1"), ("1.2.0, seed 2", "qwen3-emb-0.6b-bag-pack-s2"),
              ("1.2.0 with the 1.1.0 computation (no deduplication or packing), seed 0", "qwen3-emb-0.6b-bag-oldpath-s0"),
              ("same, seed 1", "qwen3-emb-0.6b-bag-oldpath-s1")) if (RES / "probe" / o).exists()]
        fw_txt = "; ".join(f"{n}: {v:.3f}" for n, v in fw)
        sec33 = ('<h3 id=sec-3-3>3.3 Training time with imodelsX 1.2.0</h3>'
                 '<p>Rows 5 and 6 of <a href="#tab-4">Table 4</a> come from imodelsX 1.2.0, which changes how fine-tuning on n-gram bags '
                 'and the n-gram embedding run, not what they compute (the same loss and gradients up to float rounding): each distinct '
                 'n-gram sampled in a batch is embedded once and reused for its repeats (frequent n-grams are drawn many times); the '
                 'n-grams of a batch are packed into rows of 16 tokens with a block-diagonal attention mask and positions restarting '
                 'at each n-gram, so a step is one forward and backward pass with almost no padding (imodelsX checks for each encoder '
                 'that packed and one-by-one embeddings agree, else it keeps one-by-one batches); fine-tuning and n-gram embedding use '
                 'eager attention, and embedding a large dictionary on one GPU runs through <code>torch.compile</code>. '
                 f'<a href="#tab-5">Table 5</a> compares the timings with the 1.1.0 runs of the same recipe. For 4B, the n-gram '
                 'embedding of every task except Language ID ran before the embedding change, so those embedding times are the '
                 '1.1.0 code\'s. imodelsX 1.2.0 also tokenizes the n-grams with the Rust tokenizer directly, computes '
                 'document features and the per-n-gram scores of the linear model on the GPU, and reuses the standardized '
                 'features across refits of the linear model; the 0.6B runs (row 5) include these, the 4B runs (row 6) ran '
                 'before them, so row 6\'s counting, tokenization and linear-fit times are those of the earlier 1.2.0 code.</p>')
        sec33_note = ('<p class=note>Seed variation: FineWeb-Edu has the largest score change in <a href="#tab-5">Table 5</a>. Rerunning '
                 f'its 0.6B fine-tuning with other seeds gives test scores {fw_txt}, so its fine-tuning seed alone moves the score by '
                 'about 0.01 and the change is within run-to-run variation.</p>')
    SIZES = json.loads((RES / "text_sizes.json").read_text())
    total_mib = sum(v["MiB"] for d in SIZES.values() for v in d.values())
    lux_embed_min = total_mib / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")) / 60
    lux_probe_h = PROBE_SEC.get(("luxical-two", "mlp"), 0) / 3600
    _api_cpu = [json.loads(f.read_text())["timings_sec"] for f in (RES / "api" / api("qwen3-emb-0.6b-bag")).glob("*.json")]
    count_min = sum(t.get("count_ngrams", 0) + t.get("tokenize", 0) for t in _api_cpu) / 60

    # baselines rerun to time their training (al.embed_docs + MLP probe; al.baselines): only the train split counts
    BASE_DIR = RES / "baselines" / "qwen3-emb-0.6b-docs"
    q_emb = {t: json.loads((BASE_DIR / f"{t}.json").read_text())["train"]["sec"] for t in TASKS if (BASE_DIR / f"{t}.json").exists()}
    qwen = col_vals(P, ("qwen3-emb-0.6b-docs", "mlp"))
    q_probe_h = PROBE_SEC.get(("qwen3-emb-0.6b-docs", "mlp"), 0) / 3600
    tfidf = col_vals(P, ("sklearn-tfidf", "tfidf"))
    tf_sec = {t: json.loads((RES / "probe" / "sklearn-tfidf" / f"{t}__tfidf.json").read_text())["train_sec"] for t in tfidf}
    ftx = col_vals(P, ("fasttext", "fasttext"))
    ftx_sec = {t: json.loads((RES / "probe" / "fasttext" / f"{t}__fasttext.json").read_text())["train_sec"] for t in ftx}
    lux_train_min = sum(SIZES[t]["train"]["MiB"] for t in TASKS) / (S.get("luxical-two_cpu12") or {}).get("MiB_s", float("nan")) / 60

    def bcell(main_txt, sub, title):
        return f'<td class=tt title="{title}">{main_txt}<span class=pick>{sub}</span></td>'

    def brow(name, vals, train_td, setup):
        if not vals:
            return ""
        m = sum(vals.values()) / len(vals)
        sup = "" if len(vals) == 8 else f"<sup>{len(vals)}</sup>"
        cells = "".join(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t])}</td>" if t in vals else "<td>&ndash;</td>" for t in TASKS)
        return (f"<tr class=ref><td></td><td class=lname>{name}</td><td class=mcol><b>{m:.3f}</b>{sup}{dd(m, lux_mean)}</td>"
                f"{train_td}<td class=setup>{setup}</td>{cells}</tr>")

    base_rows = (
        brow("Qwen3-Emb-0.6B <span class=note>ours, MLP head</span>", qwen,
             bcell(f"{sum(q_emb.values()) / 3600 + q_probe_h:.2f}", f"{sum(q_emb.values()) / 3600:.2f} + {q_probe_h:.2f}",
                   "embedding the train documents + MLP probes, H100 GPU-hours"),
             "Baseline of the Luxical 2.0 paper, rerun: whole documents (first 512 tokens) embedded by Qwen3-Embedding-0.6B "
             "on GPU, then the same MLP probe as Luxical-Two. The encoder runs at test time.")
        + brow("sklearn TF-IDF <span class=note>ours</span>", tfidf,
               bcell(f"{sum(tf_sec.values()) / 60:.0f} min", "12 CPU cores, no GPU",
                     "TF-IDF vectorizer fit + linear model fit, summed over the 8 tasks, 12 CPU cores"),
               "Baseline of the Luxical 2.0 paper, rerun with its settings: word 1-2-gram sublinear TF-IDF (100k features, "
               "min_df 2), SGD log-loss (single-label) or one-vs-rest logistic regression (multi-label).")
        + brow("fastText <span class=note>ours</span>", ftx,
               bcell(f"{sum(ftx_sec.values()) / 60:.0f} min", "12 CPU cores, no GPU",
                     "fastText training including the search over epochs on validation, summed over the 8 tasks, 12 CPU cores"),
               "Baseline of the Luxical 2.0 paper, rerun with the settings of its code (word bigrams, 500k buckets, "
               "minCount 5, lr 1.0, epochs 1-32 picked on validation; one-vs-all loss for multi-label tasks)."))

    def tcell(f, e, p):
        tot = f + e + p
        return (f'<td class=tt title="fine-tuning {f:.1f} + n-gram embedding {e:.1f} + linear fits {p:.2f} H100 GPU-hours">'
                f'{tot:.1f}<span class=pick>{f:.1f} + {e:.1f} + {p:.2f}</span></td>')

    def lrow(k, name, setup, vals, pk, bold):
        if not vals:
            return ""
        m = sum(vals.values()) / len(vals)
        mc = f"<td class=mcol><b>{m:.3f}</b>{'' if len(vals) == 8 else f'<sup>{len(vals)}</sup>'}{dd(m, lux_mean)}</td>"
        cells = "".join(f"<td>{vals[t]:.3f}{dd(vals[t], ref[t])}{f'<span class=pick>{pk[t]}</span>' if pk and t in pk else ''}</td>"
                        if t in vals else "<td>&ndash;</td>" for t in TASKS)
        nm = f"<b>{name}</b>" if bold else name
        return f"<tr><td class=num>{k}</td><td class=lname>{nm}</td>{mc}{tcell(*TRAIN[k - 1])}<td class=setup>{setup}</td>{cells}</tr>"

    lux_cells = "".join(f"<td>{lux[t]:.3f}</td>" for t in TASKS)
    tab6 = (f'<div class=wide><table id=tab-4><caption><div class=capw><b>Table 4.</b> Step by step from a plain Aug-Linear model (row 1) to '
            f'the main <b>linear</b> Aug-Linear model (one coefficient per n-gram). Rows 2-5 each change one thing relative '
            f'to the row above (row 5 replaces row 4); row 6, the main version, is row 5 with a larger encoder. All rows embed the '
            f'word 1-2-grams seen in train and use this n-gram dictionary only (test n-grams unseen in train are dropped). <b>"Validation score"</b>: there is no new split. Each '
            f'task comes with fixed train, validation and test splits (<a href="#tab-1">Table 1</a>); every model is trained '
            f'on train, the learning rate (rows 3-6) is picked per task on the validation score, as early '
            f'stopping already does, and only the test score of the picked option is shown. <b>mean</b>: average test score '
            f'over the 8 tasks; diffs in parentheses against our Luxical-Two run (shaded; blue higher, red lower). Per-task '
            f'scores are to the right (scroll); small gray text under a score is the learning rate picked for that task. '
            f'<b>train</b>: training time in H100 GPU-hours summed over the 8 tasks, split below it into fine-tuning + n-gram '
            f'embedding + linear-model fits (all learning rates and 3 seeds); counting and tokenizing the n-grams on CPU adds '
            f'{count_min:.0f} min for all tasks. For Luxical-Two, the paper does not report the cost of pretraining (distilling four '
            f'embedding models over 500M documents, done once for all tasks); from that recipe we estimate it at roughly '
            f'600-1,200 H100 GPU-hours. Its per-task training is the MLP probes ({lux_probe_h:.2f} GPU-hours) plus embedding the '
            f'train documents on CPU ({lux_train_min:.0f} min on 12 cores at the speed of <a href="#tab-3">Table 3</a>). The paper reports '
            f'no training times for its baselines, so the two baseline rows (shaded) were rerun here and timed; their train '
            f'times count only the train split, like every other row.'
            f'</div></caption><tr><th>#</th><th>step</th><th class=mcol>mean</th><th>train<br><span class=note>GPU-h</span></th><th>setup</th>{head}</tr>'
            f'<tr class=ref><td></td><td>Luxical-Two <span class=note>ours, MLP head</span></td><td class=mcol><b>{lux_mean:.3f}</b></td>'
            f'<td class=tt title="pretraining not reported (estimate 600-1,200 GPU-hours, once); MLP probes {lux_probe_h:.2f} GPU-hours; CPU embedding of the train documents {lux_train_min:.0f} min on 12 cores">'
            f'{lux_probe_h:.2f}<span class=pick>+ pretraining<br>(~600-1,200, once)</span></td>'
            f'<td class=setup>The reference: Luxical-Two vectors with its 2-layer MLP head.</td>{lux_cells}</tr>{base_rows}'
            f'{"".join(lrow(k + 1, *r) for k, r in enumerate(ladder))}</table></div>')
    main = sel("qwen3-emb-4b-bag")  # Qwen3-Embedding-4B fine-tuned on n-gram bags, lr per task: the main version
    main_m = sum(tv(main).values()) / 8 if len(main) == 8 else None

    def mn(r):
        return sum(r.values()) / len(r) if len(r) == 8 else float("nan")

    s06, s4, s8 = mn(tv(sel("qwen3-emb-0.6b"))), mn(tv(sel("qwen3-emb-4b"))), mn(tv(sel("qwen3-emb-8b")))
    s06d = mn(col_vals(P, ("qwen3-emb-0.6b", "linear__len")))
    sft, sbag = mn(tv(sel("qwen3-emb-0.6b-ft"))), mn(tv(sel("qwen3-emb-0.6b-bag")))
    b8, b4 = sel("qwen3-emb-8b-bag"), sel("qwen3-emb-4b-bag")
    s8bag = ""
    if b8 and len(b8) < 8:
        s8bag = (" The same bag fine-tuning on Qwen3-Embedding-8B (bf16 weights with stochastic rounding, as fp32 weights do not fit "
                 "one GPU) was run first on " + " and ".join(f"{TNAME[t]} ({b8[t][0]:.3f}, against {b4[t][0]:.3f} for 4B)" for t in TASKS if t in b8)
                 + "; it did not improve on 4B there, so the other tasks were not run.")
    sec32 = f"""<p>Do larger encoders help, and can the linear model, which keeps one coefficient per
n-gram, match Luxical-Two? Off the shelf, larger encoders help the linear model a little:
{s06:.3f} (0.6B), {s4:.3f} (4B), {s8:.3f} (8B), so the gain levels off by 4B. <a href="#tab-4">Table 4</a> builds up
the linear model step by step. The learning rate inherited from the paper's MLP probe (1e-2) under-trains it; choosing 1e-2,
3e-3 or 1e-3 per task on validation lifts 0.6B from {s06d:.3f} to {s06:.3f}. Fine-tuning the encoder on whole documents, as
in the Aug-Linear paper, gives {sft:.3f}. Fine-tuning it instead as the Aug-Linear model itself, on bags of sampled n-grams,
gives {sbag:.3f}: better on {', '.join(TSHORT[t] for t in TASKS if t in sel('qwen3-emb-0.6b-bag') and sel('qwen3-emb-0.6b-bag')[t][0] > sel('qwen3-emb-0.6b-ft')[t][0])}
but worse on {', '.join(TSHORT[t] for t in TASKS if t in sel('qwen3-emb-0.6b-bag') and sel('qwen3-emb-0.6b-bag')[t][0] < sel('qwen3-emb-0.6b-ft')[t][0])}
(FineWeb-Edu is a judgment of whole-document quality, where whole-document fine-tuning transfers better). The same bag
fine-tuning on Qwen3-Embedding-4B gives the main version of this report, <b>{main_m or float('nan'):.3f}</b>
({(main_m or float('nan')) - lux_mean:+.3f} against Luxical-Two; {s4:.3f} for 4B off the shelf).{s8bag} With bag fine-tuning,
the larger encoder adds {(main_m or float('nan')) - sbag:+.3f} (0.6B to 4B); off the shelf, 0.6B to 8B adds {s8 - s06:+.3f}.</p>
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

    rows += grp("lin", "Aug-Linear, linear model (one coefficient per n-gram)", g_lin)
    tab2 = (f'<div class=wide><table id=tab-2><caption><b>Table 2.</b> Test scores on the 8 Luxical 2.0 tasks (Gini for '
            f'FineWeb-Edu, macro-F1 for single-label, micro-F1 for multilabel tasks; mean of 3 seeds). Shaded row: our Luxical-Two '
            f'run with the paper\'s protocol; every diff in parentheses is against it (blue higher, red lower). "paper" rows are '
            f'copied from Luxical 2.0 Table 2. Aug-Linear rows: encoder, <i>base</i> (off the shelf) or <i>fine-tuned</i> (on '
            f'that task\'s train split), and how the n-gram embeddings are pooled: <i>sum</i> (as in the Aug-Linear paper), '
            f'<i>mean</i> (sum divided by the number of n-grams, still one coefficient per n-gram), <i>sum, L2</i> (unit-norm '
            f'document vector), <i>TF-IDF, L2</i> (each n-gram weighted by sublinear tf &times; train idf, as Luxical does). '
            f'Features are standardized on train. The Aug-Linear block shows its best configuration by mean; click + to show all of them. All Aug-Linear rows use '
            f'the linear model and the n-gram dictionary only: validation and test documents keep only the n-grams seen in train, '
            f'so the model is a fixed table of one coefficient per train n-gram and no LM runs at test time. A superscript on a mean gives the number '
            f'of tasks it covers when fewer than 8 (its diff is over the same tasks).</caption>'
            f'<tr><th>configuration</th><th class=mcol>mean</th>{head}</tr>{"".join(rows)}</table></div>')

    # ---- speed table
    def fmib(v):
        return f"{v:,.0f}" if v >= 100 else f"{v:.2f}" if v < 10 else f"{v:.1f}"

    def sp(name):
        return S.get(name)
    srows = []
    lx = sp("luxical-two_cpu12")
    order = [("luxical-two_cpu12", "Luxical-Two", "CPU, 12 cores", "256-d embedding, head not included"),
             ("luxical-two_cpu1", "Luxical-Two", "CPU, 1 core", "10,000 documents"),
             ("auglinear-dict_cpu12", "Aug-Linear, n-gram dictionary (main)", "CPU, 12 threads", "imodelsx.auglinear.fastdict: Numba, hashed table, best of 3"),
             ("auglinear-dict_cpu1", "Aug-Linear, n-gram dictionary (main)", "CPU, 1 thread", "best of 3")]
    for key, lab, hw, note in order:
        r = sp(key)
        if not r:
            continue
        rel = r["MiB_s"] / lx["MiB_s"] if lx else None
        cls = ' class=ref' if key == "luxical-two_cpu12" else ""
        extra_note = ""
        if "MiB_s_from_bytes" in r:
            extra_note = f"; {r['MiB_s_from_bytes']:.0f} MiB/s from UTF-8 bytes"
        srows.append(f"<tr{cls}><td>{lab}</td><td>{hw}</td><td>{r['docs_s']:,.0f}</td><td>{fmib(r['MiB_s'])}</td>"
                     f"<td>{(f'{rel:.0f}' if rel >= 10 else f'{rel:.2f}')}x</td><td class=note>{note}{extra_note}</td></tr>")
    host_cpu = lx["cpu"] if lx else "?"
    tab5 = (f'<div class=wide><table id=tab-3><caption><b>Table 3.</b> Throughput from raw text to document vectors or scores on the '
            f'46,743 FineWeb-Edu test documents ({lx["MiB"]:.0f} MiB UTF-8), all timed in one Slurm job on one machine '
            f'({E(host_cpu)}; whole node reserved; pinned with taskset to 12 distinct physical cores of one socket, their SMT siblings idle, or to 1 core, as in the paper\'s runs). The input is a list of Python '
            f'strings, the output one score per document (for Luxical-Two, its 256-d vector). Model loading, table building and compile warm-up are excluded. '
            f'The Aug-Linear dictionary (exact against a plain Python tokenizer and dict on all 8 tasks) reads the Python strings in place, '
            f'tokenizes them with the same rules in a branch-free loop, and looks up 64-bit hashes of the n-grams in two open-addressing tables '
            f'(unigrams, bigrams) holding the coefficients, with software prefetch (how it was sped up: Table 3 notes). "vs Luxical" is MiB/s relative to Luxical-Two on 12 cores '
            f'(shaded). The paper reports 26.2 MiB/s (12 cores) and 3.08 MiB/s (1 core) for Luxical-Two on an AMD EPYC 9654.</caption>'
            f'<tr><th>method</th><th>hardware</th><th>docs/s</th><th>MiB/s</th><th>vs Luxical</th><th>notes</th></tr>{"".join(srows)}</table></div>')
    it_f = RES / "speed" / "fastdict_iterations.json"
    if it_f.exists():
        it = json.loads(it_f.read_text())

        def fmt(v):
            return f"{v[0]:.0f} &rarr; {v[1]:.0f}" if isinstance(v, list) else f"{v:.0f}" if isinstance(v, (int, float)) else ""

        irows = "".join(
            f"<tr><td>{k + 1}</td><td class=note>{E(x['step'])}{(' <i>(' + E(x['comment']) + ')</i>') if x.get('comment') else ''}</td>"
            f"<td>{'yes' if x['kept'] else 'no'}</td><td>{fmt(x.get('mib_s_12', x.get('kernel_mib_s_12')))}</td>"
            f"<td>{fmt(x.get('mib_s_1', x.get('kernel_mib_s_1')))}</td></tr>" for k, x in enumerate(it["steps"]))
        tab5 += (f'<details><summary>Table 3 notes: how the compiled dictionary was sped up</summary><p class=note>{E(it["note"])} '
                 f'"a &rarr; b": MiB/s before and after the change in the same run (step 3: the scoring kernel alone, from UTF-8 bytes).</p>'
                 f'<div class=wide><table><tr><th>#</th><th>change</th><th>kept</th><th>MiB/s, 12 threads</th><th>MiB/s, 1 thread</th></tr>'
                 f'{irows}</table></div></details>')

    pc_f = RES / "speed" / "paper_check.json"
    if pc_f.exists():
        pc = json.loads(pc_f.read_text())
        pp = pc["paper"]
        lx1 = (sp("luxical-two_cpu1") or {}).get("MiB_s", float("nan"))
        lx12 = (lx or {}).get("MiB_s", float("nan"))
        d1 = (sp("auglinear-dict_cpu1") or {}).get("MiB_s", float("nan"))
        d12 = (sp("auglinear-dict_cpu12") or {}).get("MiB_s", float("nan"))
        st = pc["luxical_stages_s"]; mm = pc["torch_matmul_gflops"]

        def crow(lab, a1, a12, src):
            return (f"<tr><td>{lab}</td><td>{fmib(a1)}</td><td>{fmib(a12)}</td><td>{a12 / a1:.1f}x</td><td class=note>{src}</td></tr>")
        crows = (crow("Luxical-Two (ours)", lx1, lx12, "Table 3")
                 + crow("Luxical-Two (paper)", pp["luxical-two"]["cpu1"], pp["luxical-two"]["cpu12"], "paper Table 9, EPYC 9654")
                 + crow("fastText 256d (paper)", pp["fasttext-256d"]["cpu1"], pp["fasttext-256d"]["cpu12"], "paper Table 9")
                 + crow("Model2Vec potion-base-32M (paper)", pp["model2vec-potion-base-32M"]["cpu1"], pp["model2vec-potion-base-32M"]["cpu12"], "paper Table 9; token lookup and mean, Rust")
                 + crow("Aug-Linear n-gram dictionary (ours)", d1, d12, "Table 3"))
        sc = lambda k: st[k][0] / st[k][1]
        tab5 += (f'<details><summary>Table 3 notes: comparison with the paper\'s timings</summary>'
                 f'<div class=wide><table><tr><th>method</th><th>MiB/s, 1 core</th><th>MiB/s, 12 cores</th><th>scaling</th><th>source</th></tr>{crows}</table></div>'
                 f'<p class=note>{E(pc["note"])} On 1 core our Luxical-Two time agrees with the paper ({lx1:.2f} vs {pp["luxical-two"]["cpu1"]:.2f} MiB/s; the paper\'s Fig. 9 gives '
                 f'{pp["luxical-two"]["fig9_us_per_doc_cpu1"]:,} &micro;s per document on 1 EPYC core, {pp["luxical-two"]["fig9_featurize_share_cpu1"]:.0%} of it in n-gram TF-IDF featurization). '
                 f'On 12 cores it reaches {lx12:.1f} MiB/s, about half the paper\'s {pp["luxical-two"]["cpu12"]:.1f}: on this Xeon its n-gram counting step, which runs as Numba calls '
                 f'from a Python thread pool, speeds up {sc("featurize"):.1f}x on 12 cores ({st["featurize"][0]:.2f} s to {st["featurize"][1]:.2f} s for 8,192 documents), '
                 f'while the table lookup and MLP speed up {sc("lookup_mlp"):.1f}x and a plain PyTorch matmul {mm["cpu12"] / mm["cpu1"]:.1f}x. '
                 f'Larger dispatch chunks (64, 512 documents) did not change this. The 12-core "vs Luxical" ratio in Table 3 is therefore about 2x higher than it would be '
                 f'with the paper\'s scaling; the 1-core ratio ({d1 / lx1:.0f}x) does not depend on it.</p>'
                 f'<p class=note>Estimate for the dictionary: {E(pc["estimate_dict"])} Measured: {d1:.0f} and {d12:,.0f} MiB/s. '
                 f'Model2Vec, which does one vector lookup and add per token, runs at {pp["model2vec-potion-base-32M"]["cpu1"]:.0f} MiB/s on 1 core in the paper; '
                 f'the dictionary reads one 16-byte slot per n-gram instead of a vector, so a few times faster is in line.</p></details>')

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
            'a train document (Aug-Linear drops these at test time).</caption><tr><th>task</th><th>labels</th><th>type</th><th>train / val / test</th>'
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
    # ---- Fig. 1: score against speed, best Aug-Linear per condition (speeds of Table 3, measured in one job)
    def mib(k):
        return (S.get(k) or {}).get("MiB_s")

    def m8(r):
        return sum(r.values()) / 8 if len(r) == 8 else None
    dl, lx12 = mib("auglinear-dict_cpu12"), mib("luxical-two_cpu12")
    pts = [("Luxical-Two", lx12, lux_mean, "ref", "Luxical-Two (ours), 12 CPU cores, MLP head", (-4, -12, "end")),
           ("Aug-Linear, main version", dl, main_m, "cpu", "Aug-Linear, Qwen3-Embedding-4B fine-tuned on n-gram bags, linear model "
            "= compiled dictionary of per-n-gram coefficients (imodelsx.auglinear.fastdict); 12 CPU cores", (-4, -14, "end"))]
    pts = [p for p in pts if p[1] and p[2]]
    LEG = {
        "Luxical-Two": "our run of the released Luxical-Two model (TF-IDF-weighted subword 1-5-grams, 256-d vector, MLP head).",
        "Aug-Linear, main version": "a linear model with one coefficient per n-gram seen in train, averaged over the document's "
                     "n-grams, so no LM runs at test time (<a href=\"#tab-4\">Table 4</a> row 6): Qwen3-Embedding-4B fine-tuned on "
                     "n-gram bags; the encoder does not change the speed. Run with the compiled dictionary (imodelsx.auglinear.fastdict).",
    }
    fig0 = scatter_fig(
        pts, [("Qwen3-Embedding-0.6B, whole document (paper)", sum(PAPER["Qwen3-Emb-0.6B"]) / 8),
              ("sklearn TF-IDF and fastText (paper)", sum(PAPER["fastText"]) / 8)], "fig-1",
        "Mean classification score over the 8 Luxical 2.0 tasks against throughput (higher and further right is better). "
        "All on 12 CPU cores; gray: Luxical-Two; blue: Aug-Linear."
        + "<ul style='margin:.3rem 0 0 1.1rem;padding:0'>" + "".join(
            f"<li><b>{lab}</b> ({v:.3f}, {fmib(x)} MiB/s): {LEG[lab]}</li>" for lab, x, v, *_ in pts) +
        "<li><b>dashed lines</b>: scores reported in the Luxical 2.0 paper for Qwen3-Embedding-0.6B embedding the whole "
        "document and for sklearn TF-IDF and fastText (both 0.761); their speed was not measured here.</li></ul>",
        "Scores: test, mean of 3 seeds per task (<a href=\"#tab-2\">Table 2</a>, <a href=\"#tab-4\">Table 4</a>); "
        "linear-model learning rate picked per task on validation. Speeds: raw text to scores, measured in one job on the "
        "same machine (<a href=\"#tab-3\">Table 3</a>). Dashed lines: paper baselines whose speed we did not measure. Hover a point for its setup.")

    API_GPU_H = {}
    for d in sorted(set((RES / "api").glob("*-api*")) | set((RES / "api").glob("*-pack*")) | set((RES / "api").glob("*-oldpath*"))):
        R = [json.loads(f.read_text()) for f in d.glob("*.json")]
        API_GPU_H[d.name] = sum(sum(r["timings_sec"].get(k, 0) for k in ("finetune", "embed", "fit_linear"))
                                + r.get("refit_9_linear_sec", 0) for r in R) / 3600
    api_gpu_h = sum(API_GPU_H.values())
    base_gpu_h = sum(sum(json.loads(f.read_text())[s_]["sec"] for s_ in ("train", "validation", "test"))
                     for f in (RES / "baselines" / "qwen3-emb-0.6b-docs").glob("*.json")) / 3600
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Aug-Linear vs Luxical-Two</title><link rel=stylesheet href="../../compress_v1/reports/theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
.note{{color:var(--text-3);font-size:.8em}} table td,table th{{white-space:nowrap}} table{{font-size:.78rem}} .wide caption{{white-space:normal}} #tab-2 .dd,#tab-4 .dd{{display:block;line-height:1.1}} #tab-4 td.setup{{white-space:normal;min-width:24rem;max-width:30rem;text-align:left;font-size:.95em;color:var(--text-2)}} #tab-4 td.lname{{white-space:normal;min-width:9rem;max-width:11rem}} #tab-4 td.num{{color:var(--text-3)}} #tab-4 td.lname,#tab-4 th:nth-child(2),#tab-4 th:nth-child(5){{text-align:left}} #tab-4 .capw{{position:sticky;left:0;width:min(58rem,calc(100vw - 4rem));white-space:normal}} #tab-4 .pick{{display:block;font-size:.62rem;color:var(--text-3);white-space:nowrap}} #tab-4 td.tt{{text-align:right}} #tab-2 td:first-child{{white-space:normal;max-width:17rem}} #tab-3 td:first-child{{white-space:normal;max-width:16rem}} td.note{{white-space:normal;min-width:16rem;text-align:left}} .sub{{color:var(--text-3);font-size:.85em}} tr.grp td{{background:#f3f6fa}} .mcol{{border-right:2px solid var(--track)}}</style></head><body>
<nav class=topnav><a href="../../compress_v1/reports/index.html">&larr; All reports</a></nav>
<h1>01. Aug-Linear as a baseline for Luxical 2.0</h1>
<p class=sub>Generated {tz} ET.</p>
{fig0}
<ul class=lead>
<li><b>Goal</b>: check whether Aug-Linear (<a href="https://www.nature.com/articles/s41467-023-43713-1">Singh et al., Nat. Commun. 2023</a>) beats Luxical-Two on the Luxical 2.0 classification suite (<a href="#tab-2">Table 2</a>), first in accuracy, then in speed (<a href="#tab-3">Table 3</a>).</li>
<li><b>Data</b>: the paper's 8 tasks (<a href="#tab-1">Table 1</a>), rebuilt with the <a href="https://github.com/datologyai/luxical">luxical repo</a>'s prepare scripts. StackOverflow Tags uses an approximate StackSample (Kaggle-only) rebuilt from <a href="https://huggingface.co/datasets/mikex86/stackoverflow-posts">mikex86/stackoverflow-posts</a>.</li>
<li><b>Aug-Linear</b>: every word 1-2-gram seen in train is embedded by an encoder (<a href="{MODELS[0][2]}">voyage-4-nano</a>, <a href="{MODELS[1][2]}">Qwen3-Embedding-0.6B</a>, 4B, 8B), off the shelf or first fine-tuned on the task's train split; document vector = sum (as in the Aug-Linear paper) or mean of its n-grams' embeddings; linear model fit on train (early stopping on validation). Test documents keep only n-grams in this dictionary, so the model is a table of one coefficient per n-gram and no LM runs at test time.</li>
<li><b>Evaluation</b>: the paper's protocol through the luxical repo's <code>embeval</code> (3 seeds, early stopping, multilabel threshold tuned on validation); test metrics as in the paper's Table 2.</li>
<li><b>Layout</b>: <a href="#fig-1">Fig. 1</a> score against speed, <a href="#sec-1">Sec. 1</a> background, <a href="#sec-2">Sec. 2</a> design, <a href="#sec-3">Sec. 3</a> results.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p><a href="https://arxiv.org/abs/2612.17639">Luxical 2.0</a> (DatologyAI, Dec. 2026) maps a document's TF-IDF-weighted subword 1-5-grams
through a 3M-row embedding table and a small MLP to a 256-d vector, distilled from four transformer embedding models. With a 2-layer MLP head
on the frozen vector it scores 0.768 on its 8-task suite (paper Table 2), above sklearn TF-IDF and fastText (0.761) and within 1.3 points of
Qwen3-Embedding-0.6B (0.781), while embedding text at tens of MiB/s on a CPU.</p>
<p><a href="https://www.nature.com/articles/s41467-023-43713-1">Aug-Linear</a> builds a linear model on the sum of LM embeddings of a
document's n-grams. Because the model is linear in that sum, it reduces to one coefficient per n-gram, so it runs from a table of the train
n-grams' coefficients with no LM at test time (the only setting used here). Both methods sum vectors of cached n-grams; Luxical learns its table by distillation and adds a non-linear MLP, Aug-Linear takes its vectors from an LM.</p>

<h2 id=sec-2>2. Experiment design</h2>
{tab1}
<ul>
<li><b>Luxical-Two</b>: <a href="https://huggingface.co/DatologyAI/luxical-two">DatologyAI/luxical-two</a> through the native <code>luxical</code> API on CPU, then <code>embeval</code>'s 2-layer ReLU MLP (width 384, AdamW lr 1e-2, batch 4,096 (n/4 for Book Genres), early stopping patience 10 on validation loss, 3 seeds), exactly as Appendix D.1.</li>
<li><b>Aug-Linear n-grams</b>: documents split into word tokens (Unicode <code>\\w+</code> runs and single punctuation marks, case kept), all 1- and 2-grams of the full document counted. Each n-gram seen in train is embedded alone by the encoder (mean pooling for voyage-4-nano, truncated to its 1,024-d Matryoshka prefix; last-token pooling with the appended end-of-text token for Qwen3-Embedding).</li>
<li><b>Fine-tuning</b> (as in the Aug-Linear paper): encoder + same pooling + linear head trained on the task's train split only (full documents truncated to 256 tokens, 1 epoch, AdamW, batch 128, lr 4e-5 / 3e-5 for voyage / Qwen3, 5% warmup then linear decay). The head is discarded; the fine-tuned encoder embeds the n-grams.</li>
<li><b>Aug-Linear model</b>: features standardized on train, then a linear layer trained with the same <code>embeval</code> trainer, early stopping and metrics as the MLP probe (logistic regression for binary and multilabel tasks, softmax regression for multiclass).</li>
<li><b>imodelsX</b>: every row of <a href="#tab-4">Table 4</a> runs through the <a href="https://github.com/csinva/imodelsX">imodelsX</a> API (1.1.0 for rows 1-4, 1.2.0 for rows 5-6; <a href="#sec-3-3">Sec. 3.3</a>) (<code>AugLinearClassifier(fast_inference=True, finetune=...)</code>, <code>al/run_api.py</code>): it counts the n-grams, fine-tunes, embeds each train n-gram once, fits the linear model (the <code>embeval</code> trainer above, passed as <code>linear_model</code>) and compiles the n-gram dictionary that scores validation and test documents. Its results match the earlier pipeline (<code>al/legacy</code>) to within 0.002 per task off the shelf and within fine-tuning noise (about 0.01) after n-gram bag fine-tuning.</li>
<li><b>Baselines rerun</b> (shaded rows of <a href="#tab-4">Table 4</a>): the paper reports no training times, so its sklearn TF-IDF, fastText and Qwen3-Embedding-0.6B baselines were rerun with the settings of the luxical repo's code (<code>al/baselines.py</code>, <code>al/embed_docs.py</code>) and timed; their scores match the paper's to within about 0.015 per task.</li>
<li><b>Speed</b> (<a href="#tab-3">Table 3</a>): one CPU-only Slurm job on one machine times Luxical-Two (native <code>luxical</code>, Rust tokenizer + Numba) and the Aug-Linear n-gram dictionary compiled with Numba (<code>imodelsx.auglinear.fastdict</code>; table filled with random coefficients, which does not change the work).</li>
</ul>

<h2 id=sec-3>3. Results</h2>
{tab2}
{tab5}
<h3 id=sec-3-2>3.2 Larger encoders and the linear model</h3>
{sec32}
{tab6}
{sec33}
{tab_speed}
{sec33_note}

<details><summary>Computational cost</summary>
<ul>
<li>GPU work ran as P4 Slurm jobs on 1-2 H100s each (the cluster had no free full nodes), later ones as P3 or P4 jobs of 1 node. N-gram embedding: {emb_gpu_s / 3600:.2f} GPU-hours of LM time
({emb_tok / 1e9:.2f}B tokens) at {min(emb_mfu, default=0):.0%}-{max(emb_mfu, default=0):.0%} MFU (eager attention + <code>torch.compile</code>, n-grams bucketed by exact token length so batches need no padding; up from 9-12% before tuning).
Fine-tuning: {ft_gpu_s / 3600:.2f} GPU-hours at {min(ft_mfu, default=0):.0%}-{max(ft_mfu, default=0):.0%} MFU (SDPA, <code>torch.compile</code> on fixed [128, 256] batches, pre-tokenized inputs; up from 6-8%; the low values are Book Genres and GoEmotions, whose few hundred steps are dominated by compilation). MFU = 6 (training) or 2 (inference) &times; non-embedding parameters &times; real tokens / time / 989 TFLOP/s.</li>
<li>Total including document loading, sparse sums, probes, MFU tuning and the speed job: {gpu_h:.1f} H100 GPU-hours = <b>{gpu_h / 8:.2f} H100 node-hours</b> over {len(costs['slurm'])} Slurm jobs.</li>
<li>imodelsX API runs (<a href="#tab-4">Table 4</a>; <code>al/run_api.py</code>, one task per GPU): {api_gpu_h:.1f} GPU-hours of fine-tuning, n-gram embedding and linear fits ({", ".join(f"{k} {v:.1f}" for k, v in sorted(API_GPU_H.items()))}). Two P4 jobs were preempted and their tasks rerun on P3.</li>
<li>Baselines rerun to time their training: Qwen3-Embedding-0.6B embedding all splits {base_gpu_h:.2f} GPU-hours (H100, bf16, first 512 tokens, about 140k tokens/s, 13% MFU) plus MLP probes; sklearn TF-IDF and fastText on 12 CPU cores per task (<code>al/baselines.py</code>).</li>
<li>Speed (<a href="#tab-3">Table 3</a>): one CPU-only Slurm job with the whole node reserved (no GPUs used), about 3 min; the scaling diagnostics in the Table 3 notes took about 10 min on idle cores of the dev node.</li>
<li>CPU (dev node): dataset preparation, n-gram counting (about 4 min for the largest task with 48 processes), pre-tokenization, Luxical-Two embeddings.</li>
</ul>
<table id=tab-6><caption><b>Table 6.</b> Fine-tuning runs of the earlier pipeline (minutes of one H100, MFU).</caption><tr><th>run</th><th>data</th><th>minutes</th><th>MFU</th></tr>{''.join(cost_rows)}</table>
</details>

<details><summary>Reproducibility</summary>
<p>Aug-Linear runs through the <a href="https://github.com/csinva/imodelsX">imodelsX</a> API (<code>pip install "imodelsx>=1.2.0"</code>; see its
<a href="https://csinva.io/imodelsX/">docs</a>). One task end to end:</p>
<pre>
from imodelsx import AugLinearClassifier
m = AugLinearClassifier(checkpoint="Qwen/Qwen3-Embedding-4B", ngrams=2, all_ngrams=True,
                        fast_inference=True,            # n-gram dictionary at test time, no LM
                        ngram_pooling="mean", embedding_pooling="last", embedding_dim=1024, embedding_prefix="",
                        finetune="ngram_bags",          # or "documents", or None
                        finetune_kwargs=dict(lr=3e-5, batch_size=128, bag_size=64, min_steps=600,
                                             optimizer="adamw8bit", grad_checkpointing=True, compile=True))
m.fit(X_train, y_train, eval_set=(X_val, y_val))
m.fit_linear(linear_model=...)                      # refit only the linear model (other learning rates)
scores = m.decision_function(X_test)               # compiled dictionary, CPU
</pre>
<pre>
cd ~/misc/ilogs/research/aug-linear          # uv venv .venv -> /data20/chandan.singh/venvs/aug-linear; uv sync (pyproject.toml: imodelsx>=1.1.0)
# data: luxical repo clone at /data20/chandan.singh/cache/aug-linear/luxical_repo; splits in ~/.cache/embeval_tasks (-> /data20)
scripts/legacy/launch_prepare.sh fineweb_edu amazon_products arxiv_subject language_id programming_language_id book_genres goemotions
.venv/bin/python scripts/build_stacksample_approx.py &amp;&amp; scripts/legacy/launch_prepare.sh stackoverflow_tags
scripts/luxical_all.sh &lt;tasks&gt;                         # Luxical-Two embeddings + MLP probe (CPU)
sbatch scripts/ilal01_baselines.sbatch                  # Qwen3-Embedding-0.6B + MLP, sklearn TF-IDF, fastText, timed
# Table 4 through imodelsX (al/run_api.py; one task per GPU; the embeval trainer is passed as linear_model):
T="fineweb_edu amazon_products arxiv_subject language_id programming_language_id book_genres goemotions stackoverflow_tags"
TASKS="$T" MODEL=qwen3-emb-0.6b OUT=qwen3-emb-0.6b-api-sum EXTRA="--finetune none --ngram-pooling sum" sbatch scripts/ilal01_api.sbatch  # row 1
TASKS="$T" MODEL=qwen3-emb-0.6b OUT=qwen3-emb-0.6b-api EXTRA="--finetune none" sbatch scripts/ilal01_api.sbatch                        # rows 2-3
TASKS="$T" MODEL=qwen3-emb-0.6b OUT=qwen3-emb-0.6b-ft-api EXTRA="--finetune documents" sbatch scripts/ilal01_api.sbatch                # row 4
TASKS="$T" MODEL=qwen3-emb-0.6b OUT=qwen3-emb-0.6b-bag-pack sbatch scripts/ilal01_api.sbatch                                            # row 5
TASKS="$T" MODEL=qwen3-emb-4b OUT=qwen3-emb-4b-bag-pack EXTRA="--ft-lr 3e-5 --optim adamw8bit --grad-ckpt" sbatch -p P3 --time=11:00:00 scripts/ilal01_api.sbatch  # row 6
sbatch scripts/ilal01_speed.sbatch                 # CPU only: Luxical-Two vs the compiled dictionary (imodelsx.auglinear.fastdict)
.venv/bin/python -m al.check_dict &lt;tasks&gt;      # exactness check against a plain Python tokenizer + dict
.venv/bin/python -m al.text_sizes               # text sizes for the CPU time estimates
.venv/bin/python report_01.py
# Table 2's pooling grid (L2, TF-IDF weighting) and Sec. 3.2's off-the-shelf 4B/8B runs come from the earlier
# pipeline in al/legacy and scripts/legacy (see al/legacy/__init__.py), e.g.
#   scripts/legacy/cpu_prep.sh &lt;tasks&gt;; sbatch scripts/legacy/ilal01_gpus.sbatch "scripts/legacy/pipeline_model.sh qwen3-emb-0.6b 3e-5 &lt;tasks&gt;"
</pre>
<p>Prompt for a coding agent: "Reproduce the main classification result (Table 2) of arXiv 2612.17639 (Luxical 2.0) with the
datologyai/luxical repo's evaluations/*/prepare.py scripts and embeval probe, rerun its sklearn TF-IDF, fastText and
Qwen3-Embedding-0.6B baselines with the settings of its code and time their training, and add Aug-Linear (Singh et al., Nat.
Commun. 2023) as a baseline through the imodelsX API (pip install imodelsx>=1.2.0, AugLinearClassifier with fast_inference=True):
word 1-2-grams embedded by Qwen/Qwen3-Embedding-0.6B or 4B, mean pooling over a document's n-grams, a linear model with the
embeval trainer and learning rate picked per task on validation, only the n-gram dictionary built from train at test time (no
LM), and finetune=None, 'documents' or 'ngram_bags' (64 sampled n-grams per document). Time the compiled dictionary against
Luxical-Two on 12 CPU cores and 1 core, and report training time for every method. Code: research/aug-linear/al/*.py and
scripts/*.sbatch; results in research/aug-linear/results; report via report_01.py."</p>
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
