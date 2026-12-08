"""Report 01b Sec. 10.3: engine work toward v11 (integer attention, fewer KV heads in the global layers, drafters).

Reads: results/v11_int (iattn_check.json, iattn_poly.json), results/v11_gkv (engine_bench_gkv.py runs on v10 with pooled
global KV heads), results/v11_draft (draft_sim_*.json, and the engine A/B of the majority drafter).
"""
import glob, json, os

from .report_01b_v4 import RES


def _load(d):
    out = {}
    for f in glob.glob(os.path.join(RES, d, "*@eng.json")):
        r = json.load(open(f))
        out[(r["segment"], r["tag"])] = r
    return out


def tab_iattn(n_tab):
    fc, fp = os.path.join(RES, "v11_int", "iattn_check.json"), os.path.join(RES, "v11_int", "iattn_poly.json")
    if not (os.path.exists(fc) and os.path.exists(fp)):
        return ""
    C, P = json.load(open(fc)), json.load(open(fp))
    rows = ""
    for t in C["timing"]:
        p = P.get(f"time_{t['slots']}_{t['P']}", {})
        rows += (f"<tr><td>{t['slots']} &times; {t['P']:,}</td><td>{1000 * t['fp8_ms']:.0f}</td><td>{1000 * p.get('table', t['int_ms']):.0f}</td>"
                 f"<td>{1000 * p['poly']:.0f}</td><td>{t['fp8_ms'] / p['poly']:.2f}x</td></tr>")
    ex = C["exact"] + [P["exact_W0"], P["exact_W1024"]]
    mism = sum(e.get("ref_mismatches", 0) for e in ex)
    zu = sum(e.get("zip_vs_unzip_rows_differing", e.get("zip_vs_unzip", 0)) for e in ex)
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Integer attention of ilogs-int-v2 (<code>ilogs/engine_int_attn.py</code>) '
            'against the engine&rsquo;s FP8 attention (<code>_attn2</code>), one layer, 16 query heads, 8 KV heads, one unzip row per '
            'slot at a random position in the second half of the context; median of 20, &micro;s. Integer kernel: int8 K and V, q as '
            'two int8 halves, scores in int32 on int8 tensor cores, a first pass for the row maximum, then P = exp of the score '
            'difference as a 12-bit integer, sent to P&middot;V as two int8 halves. P from a 768-entry table (gather per score) or '
            f'from a cubic in integer multiplies and shifts (base 2, max error 9e-5; constants {tuple(P["poly"])}). Exact: '
            f'{mism} mismatches against an int64 reference and {zu} rows differing between zip tiles and one-row unzip tiles, '
            'for global and windowed (1,024 + 4 sinks) layers, both P definitions. The last column is the speed-up of the '
            'polynomial kernel over FP8 (above 1 = faster). Synthetic data; jobs 2664543-2664562, about 0.3 GPU-hours.</caption>'
            '<thead><tr><th>slots &times; context</th><th>FP8</th><th>integer, table P</th><th>integer, polynomial P</th>'
            f'<th>FP8 / polynomial</th></tr></thead><tbody>{rows}</tbody></table>')


def tab_gkv(n_tab):
    G = _load("v11_gkv")
    if (8192, "gkv8_s0") not in G:
        return ""
    sets = [("8 (v10)", "gkv8_s0", "gkv8_ad3"), ("4", "gkv4_s0", None), ("2", "gkv2f_s0", "gkv2f_ad3"), ("2, split-K 2,048", "gkv2fc2048_s0", None),
            ("1", "gkv1f_s0", None), ("1, split-K 2,048", "gkv1fc2048_s0", None)]
    rows = ""
    for lab, tp, ta in sets:
        cells = ""
        for s in (8192, 32768):
            base = G.get((s, "gkv8_s0"))
            r = G.get((s, tp))
            if r and base:
                u, ub = r["batch"]["unzip_s"], base["batch"]["unzip_s"]
                cells += f"<td>{u:.1f}</td><td>{ub / u:.2f}x</td><td>{r['engine_stats']['slots']}</td>"
            else:
                cells += "<td></td><td></td><td></td>"
        for s in (8192, 32768):
            b, r = G.get((s, "gkv8_ad3")), G.get((s, ta)) if ta else None
            cells += f"<td>{r['batch']['unzip_s']:.1f} ({b['batch']['unzip_s'] / r['batch']['unzip_s']:.2f}x)</td>" if (r and b) else "<td></td>"
        cls = " class=ref" if tp == "gkv8_s0" else ""
        rows += f"<tr{cls}><td>{lab}</td>{cells}</tr>"
    rt = all(r["batch"]["roundtrip"] for r in G.values())
    z = [r["batch"]["zip_s"] for (s, t), r in G.items() if s == 8192]
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Fewer KV heads in the 4 global layers only. Unzip time (s) of '
            'enwik8 (1 MB part, 8 inputs) with v10&rsquo;s weights, the global layers&rsquo; k/v projections mean-pooled to the '
            'given number of KV heads (a stand-in for timing: the ratio needs a trained model), the 14 windowed layers unchanged; '
            'speed-up against v10 in the same setting (shaded row), and the slots that fit in the same 55 GB of cache. Plain unzip, '
            'and with up to 3 drafts (spec_adapt) in the last two columns. Layers with G query heads per KV head run attention on '
            'tiles of at most 32 / G positions, so zip and unzip rows share one MMA shape; split-K runs those layers over fixed '
            'chunks of 2,048 keys, which 32k segments need (only 72 segments run, so 1 or 2 KV heads leave too few programs per '
            f'layer). Round trips {"all exact" if rt else "<b>not all exact</b>"}; zip time is unchanged ({min(z):.1f} to {max(z):.1f} s at 8,192). '
            'A profile at 16k context puts attention at 88% of a v10 step and the global layers at 82% of its KV bytes. '
            '<code>ilogs/engine_gkv.py</code>, <code>data/benchmarks/engine_bench_gkv.py</code>; jobs 2664925-2665035, about 6 GPU-hours.</caption>'
            '<thead><tr class=grp><th rowspan=2>global KV heads</th><th colspan=3 style="text-align:center">8,192 plain</th>'
            '<th colspan=3 style="text-align:center">32,768 plain</th><th colspan=2 style="text-align:center">3 drafts</th></tr>'
            '<tr><th>unzip s</th><th>speed-up</th><th>slots</th><th>unzip s</th><th>speed-up</th><th>slots</th><th>8,192</th><th>32,768</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def tab_draft(n_tab):
    S = {}
    for f in glob.glob(os.path.join(RES, "v11_draft", "draft_sim_*.json")):
        S.update(json.load(open(f)))
    E = {}
    for f in glob.glob(os.path.join(RES, "v11_draft", "*@eng.json")):
        r = json.load(open(f)); E[(r["part"], r["tag"])] = r
    if not S:
        return ""
    rows = ""
    for part, lab in (("pairlogs", "PairLogs"), ("enwik8", "enwik8"), ("code", "held-out code")):
        rec = S.get(f"{part}_8192_recent")
        if not rec:
            continue
        cells = ""
        for m in ("recent", "vote", "mg"):
            r = S.get(f"{part}_8192_{m}")
            cells += "".join(f"<td>{r[k]['a_1k']:.2f}</td>" if r else "<td></td>" for k in ("1", "3", "7"))
        ea, em = E.get((part, "ad3")), E.get((part, "mgad3"))
        cells += (f"<td>{ea['engine_stats']['accepted_per_step']:.3f} / {em['engine_stats']['accepted_per_step']:.3f}</td>"
                  f"<td>{ea['batch']['unzip_s']:.1f} / {em['batch']['unzip_s']:.1f}</td>") if (ea and em) else "<td></td><td></td>"
        rows += f"<tr><td>{lab}</td>{cells}</tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Drafters without a model. Left: accepted drafts per step '
            'at draft lengths D = 1, 3 and 7, simulated from the token streams alone (a draft counts when it equals the next tokens; '
            'all segments of a part advance one token per step and draft from every segment&rsquo;s decoded tokens; positions from '
            '1,024 on; 8,192-token segments of the minified input, before dedup and hoist). recent: the engine&rsquo;s rule (the '
            'most recent occurrence of the longest matching window of 32 to 1 tokens, then its continuation); vote: each drafted '
            'token is the most frequent continuation of its longest window; mg: vote with one (candidate, count) slot per window, '
            'as a GPU hash table holds it. Right: the engine with v10, up to 3 drafts (spec_adapt), recent / mg '
            '(<code>ilogs/gpu_draft_mg.py</code>): accepted drafts per step and unzip seconds. <code>data/benchmarks/draft_sim.py</code> '
            '(CPU), jobs 2664782-2664846 and 2664867.</caption>'
            '<thead><tr class=grp><th rowspan=2>part</th><th colspan=3 style="text-align:center">recent</th>'
            '<th colspan=3 style="text-align:center">vote</th><th colspan=3 style="text-align:center">mg</th><th colspan=2 style="text-align:center">engine, recent / mg</th></tr>'
            '<tr><th>1</th><th>3</th><th>7</th><th>1</th><th>3</th><th>7</th><th>1</th><th>3</th><th>7</th><th>accepted</th><th>unzip s</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def section(n0):
    """HTML of Sec. 10.3; tables n0 .. n0 + 2."""
    t_ia, t_gkv, t_dr = n0, n0 + 1, n0 + 2
    G = _load("v11_gkv")
    sp = lambda s, t: G[(s, "gkv8_s0")]["batch"]["unzip_s"] / G[(s, t)]["batch"]["unzip_s"] if (s, t) in G and (s, "gkv8_s0") in G else float("nan")  # noqa: E731
    return f"""<h3 id=sec-10-3>10.3 Engine work toward v11</h3>
<p><b>Integer attention</b> (<a href="#tab-{t_ia}">Table {t_ia}</a>). The attention of the integer format ilogs-int-v2
runs exactly on the H100&rsquo;s int8 tensor cores, with the same integers for zip and unzip tiles. With P from a lookup
table it took twice the FP8 kernel&rsquo;s time, half of it in the table gather; P as a cubic in integer multiplies and shifts
brings it to 1.09x the FP8 time at 8,192 and makes it faster than FP8 at 32,768. The finetune session measured this P
definition at +0.02% to +0.06% bits on v9, the same as the table, and froze it into the int-v2 spec. Its quantization-aware
training test (E4: int8 K/V, int8 GEMM inputs, q as two int8 halves) ends within 0.5% of the FP8 arm on every held-out set.
The next step is the engine for a trained int-v2 checkpoint, checked against an int64 reference forward.</p>
{tab_iattn(t_ia)}
<p><b>Fewer KV heads in the global layers</b> (<a href="#tab-{t_gkv}">Table {t_gkv}</a>). In v10 the 4 global layers read most
of the KV bytes of a long-context step. With their K/V pooled to 2 heads (a stand-in for timing), unzip is {sp(8192, "gkv2f_s0"):.2f}x faster at
8,192-token segments and {sp(32768, "gkv2fc2048_s0"):.2f}x at 32,768 (1 head: {sp(8192, "gkv1f_s0"):.2f}x and {sp(32768, "gkv1fc2048_s0"):.2f}x), with exact
round trips. Two engine fixes were needed for this: tiles cut to at most 32 rows used to send empty pieces through the whole
context, and long segments need split-K attention because 1 or 2 KV heads leave too few programs. A 2,000-step heal of v10
with 2 global KV heads (E9, same setup and data as E4&rsquo;s FP8 arm, which serves as control) tests the ratio cost; if it
holds, the next heal combines it with integer QAT.</p>
{tab_gkv(t_gkv)}
<details class="more fail"><summary>Unsuccessful: better drafters without a model (voting gains at most 1% to 10% in simulation, nothing in the engine; <a href="#tab-{t_dr}">Table {t_dr}</a>)</summary>
<p>A draft is accepted only if it equals the next tokens, so drafters can be compared on token streams alone. Drafting each
token as the most frequent continuation of its window gains 1% on PairLogs and 10% on enwik8 over the engine&rsquo;s most
recent occurrence at D = 3 in simulation, and the variant that fits a GPU hash table gains nothing; in the engine with v10 it
accepts the same drafts and unzips 0% to 3% slower. A learned draft head without attention to the context (E8, the finetune
session) accepted 0.24 to 0.46 drafts per step at D = 1 to 3, below the n-gram drafter&rsquo;s 0.47 to 0.88, because acceptance on
logs comes from copying. The n-gram drafter stays.</p>
{tab_draft(t_dr)}
</details>"""
