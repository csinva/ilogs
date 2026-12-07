"""Report 01b Sec. 10: toward ilogs-gpu-v9 (speedups that carry over to other GPUs, e.g. a MacBook).

Reads: results/v8_prof (per-kernel unzip step profile of v8), results/v8_full (steps per run), results/v8_engine
(engine_check step times), results/v9_probe (KV cache precision and per-input vocabulary, data/benchmarks/v9_probe.py),
results/v6_head (GPU draft head timing) and the lm-0.02 draft head's results.json (finetune session).
"""
import json, os

from .report_01b_v4 import PART, RES, dd, runs

HEAD = "/data20/chandan.singh/models/ilogs-lm-0.02/draft/results.json"
CATS = [("attention (KV reads)", lambda k: k == "_attn"),
        ("GEMMs (layers and LM head)", lambda k: k.startswith("_gemm") or k == "_split_reduce"),
        ("RoPE, KV cache write", lambda k: k == "_qk_rope_cache"),
        ("norms, activation", lambda k: k in ("_rmsnorm", "_silu_mul")),
        ("coder (CDF, range coder) and PyTorch ops", lambda k: True)]
MODES = [("bf16", "bf16 (2 bytes)", 2.0), ("fp8", "FP8 e4m3, as v8 (1 byte)", 1.0),
         ("int8_g128", "int8, 1 scale per 128 (1.02)", 1 + 2 / 128), ("int6_g32", "int6, 1 scale per 32 (0.81)", 0.75 + 2 / 32),
         ("k8v4_g32", "K int8 + V int4, 1 scale per 32 (0.78)", (1 + 2 / 32 + 0.5 + 2 / 32) / 2),
         ("k4v8_g32", "K int4 + V int8, 1 scale per 32 (0.78)", (1 + 2 / 32 + 0.5 + 2 / 32) / 2),
         ("int4_g32", "int4, 1 scale per 32 (0.56)", 0.5 + 2 / 32), ("int4_g128", "int4, 1 scale per 128 (0.52)", 0.5 + 2 / 128)]


def _prof():
    out = {}
    for s in (2048, 8192):
        f = os.path.join(RES, "v8_prof", f"pairlogs_1m_first2__seg{s}_min_plainprof__ilogs-lm-0.02@eng.json")
        if os.path.exists(f):
            out[s] = json.load(open(f))["engine_stats"]
    return out


def _cat(prof):
    c = {n: 0.0 for n, _ in CATS}
    for k, v in prof.items():
        c[next(n for n, f in CATS if f(k))] += v
    return c


def tab_prof(n_tab):
    P = _prof()
    rows = ""
    tot = {s: sum(P[s]["prof"].values()) for s in P}
    cs = {s: _cat(P[s]["prof"]) for s in P}
    for n, _ in CATS:
        rows += f"<tr><td>{n}</td>" + "".join(f"<td>{cs[s][n]:.2f}</td><td>{100 * cs[s][n] / tot[s]:.0f}%</td>" for s in P) + "</tr>"
    rows += "<tr class=mean><td>total</td>" + "".join(f"<td>{tot[s]:.2f}</td><td>100%</td>" for s in P) + "</tr>"
    rows += "<tr><td>measured unzip GPU time / steps</td>" + "".join(
        f"<td>{1000 * P[s]['unzip_gpu_s'] / P[s]['unzip_steps']:.2f}</td><td>{P[s]['slots']} slots</td>" for s in P) + "</tr>"
    head = "<tr class=grp><th rowspan=2>kernels</th>" + "".join(f"<th colspan=2 style=\"text-align:center\">{s:,}-token segments</th>" for s in P) + "</tr><tr>" + \
        "<th>ms / step</th><th>share</th>" * len(P) + "</tr>"
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Where a v8 unzip step goes: GPU time per kernel group in ms '
            'per step (torch profiler, mean of 16 CUDA-graph steps at the middle of the segment, plain unzip without drafts) on the '
            'first 2 PairLogsLong inputs (1 MB each), one H100, job 2662584. Attention is the share that reads the KV cache: every '
            'step reads each segment&rsquo;s whole cache once, 28.7 KB per context token (14 layers &times; 8 KV heads &times; 128 '
            '&times; K and V in FP8).</caption><thead>' + head + f'</thead><tbody>{rows}</tbody></table>')


def _probe():
    out = {}
    for p in PART:
        f = os.path.join(RES, "v9_probe", f"{p}.json")
        if os.path.exists(f):
            out[p] = json.load(open(f))
    return out


def tab_kv(n_tab):
    Q = _probe()
    segs = ["2048", "8192"]
    head = "<tr class=grp><th rowspan=2>KV cache (bytes per value)</th>" + "".join(f"<th colspan=2 style=\"text-align:center\">{PART[p]}</th>" for p in Q) + \
        "</tr><tr>" + "".join(f"<th>{int(s):,}</th>" for p in Q for s in segs) + "</tr>"
    rows = ""
    for m, lab, _ in MODES:
        cls = " class=ref" if m == "fp8" else ""
        cells = ""
        for p in Q:
            for s in segs:
                r = Q[p]["seg"][s]["results"]
                b, b0 = r[m]["bits_per_token"], r["fp8"]["bits_per_token"]
                cells += f"<td>{b:.3f}{'' if m == 'fp8' else dd(1 / b, 1 / b0, 1)}</td>"
        rows += f"<tr{cls}><td>{lab}</td>{cells}</tr>"
    rows += "<tr class=sep><td colspan=5></td></tr><tr><td>per-input vocabulary (FP8 cache): bits saved</td>" + "".join(
        f"<td>{Q[p]['vocab']['bits_saved_per_token'][s]:.3f}{dd(1 / (Q[p]['seg'][s]['results']['fp8']['bits_per_token'] - Q[p]['vocab']['bits_saved_per_token'][s]), 1 / Q[p]['seg'][s]['results']['fp8']['bits_per_token'], 1)}</td>"
        for p in Q for s in segs) + "</tr>"
    rows += "<tr><td>distinct tokens per 1 MB input (all inputs)</td>" + "".join(
        f"<td colspan=2>{min(Q[p]['vocab']['distinct_per_input'].values()):,} to {max(Q[p]['vocab']['distinct_per_input'].values()):,} "
        f"({Q[p]['vocab']['distinct_union']:,})</td>" for p in Q) + "</tr>"
    toks = {p: sum(Q[p]["seg"]["2048"]["results"]["fp8"]["tokens"] for _ in [0]) for p in Q}
    return (f'<table id=tab-{n_tab}><caption><b>Table {n_tab}.</b> Ratio cost of a smaller KV cache and gain of a per-input '
            'vocabulary for ilogs-lm-0.02: teacher-forced bits per token (lower is better) on about '
            f'{min(toks.values()):,} tokens per part and segment length (segments of the 1 MB inputs, minified, without dedup and hoist, '
            'so only differences count), Hugging Face transformers in bf16. K is rounded after RoPE and V after its projection, as '
            'the engine caches them; integers are symmetric with one fp16 scale per group of a head&rsquo;s values. Parentheses: '
            'ratio change against the FP8 cache of v8 (shaded; blue = higher ratio). Vocabulary rows: coding each input over the '
            'tokens it uses, renormalized (before the 4 to 6 KB the token list costs in the header); in parentheses the ratio gain. '
            'Job 2662607, one H100, 1.2 min (<code>data/benchmarks/v9_probe.py</code>).</caption><thead>' + head +
            f'</thead><tbody>{rows}</tbody></table>')


def _head():
    if not os.path.exists(HEAD):
        return None
    h = json.load(open(HEAD))["history"][-1]
    return {p: h[k]["accept_len"] for p, k in (("pairlogs", "pairlogs_long2"), ("enwik8", "enwik8_long2"))}


def _ngram():
    """Tokens per round of v8's n-gram drafts at 8,192 (eq-rounds 0): plain steps / spec3 steps."""
    V = runs("v8_full")
    out = {}
    for p in PART:
        a, b = V.get((p, 8192, "v8plain")), V.get((p, 8192, "v8s3n3x0"))
        if a and b:
            out[p] = (a["engine_stats"]["unzip_steps"] / b["engine_stats"]["unzip_steps"], a["batch"]["unzip_s"], b["batch"]["unzip_s"])
    return out


def head_est():
    """Projected unzip time per token at 8,192 tokens with the learned head: (verify step + head) / tokens per round."""
    P, A = _prof(), _head()
    if 8192 not in P or not A:
        return None
    step = 1000 * P[8192]["unzip_gpu_s"] / P[8192]["unzip_steps"]
    ver = 1.3 * step  # 8 rows per segment: 1.2x (64 slots, 4,096 context) to 1.8x (170 slots, 1,024) a plain step (engine_check)
    hd = 4.7  # ms per 8-draft round at 170 rows, W 1,024 (results/v6_head: 4.1 and 5.3 ms for the two heads)
    return {p: dict(tokens=1 + a, ms_token=(ver + hd) / (1 + a), x=step / ((ver + hd) / (1 + a))) for p, a in A.items()}, step, ver, hd


def tab_plan(n_tab, n_prof, n_kv):
    E = head_est()
    G = _ngram()
    hx = ""
    if E:
        e, step, ver, hd = E
        hx = (f"PairLogsLong {e['pairlogs']['tokens']:.1f} tokens per round, about {e['pairlogs']['x']:.1f}x v8 plain at 8,192 "
              f"(enwik8 {e['enwik8']['tokens']:.1f}, {e['enwik8']['x']:.2f}x: off by the gate)")
    ng = ", ".join(f"{PART[p]} {g[0]:.2f}" for p, g in G.items())
    R = [("<b>Learned draft head in the engine</b>, switched per segment by its recent acceptance",
          f"lm-0.02 head (34.1M parameters, 8 drafts): {', '.join(f'{PART[p]} {a:.2f}' for p, a in (_head() or {}).items())} extra tokens "
          f"accepted per round (finetune session, teacher-forced); v8&rsquo;s n-gram drafts give {ng} tokens per round at 8,192",
          hx + "; with a fused head kernel (8 drafts in 1.5 ms) about 2.5x", "none (drafts only set how many rows are verified)",
          "fewer sequential rounds: each round reads the weights and the KV cache once on any GPU; a MacBook pays more per round",
          "1 to 2 days: head in the CUDA graph, acceptance gate; the 1-block head with a 512-token memory window (job 2662458) keeps its own reads flat"),
         ("<b>4 instead of 8 KV heads</b> (model change: merge, then heal)",
          f"attention is {_share():.0f}% of a step at 8,192 (<a href=\"#tab-{n_prof}\">Table {n_prof}</a>)",
          f"about {1 / (1 - _share() / 200):.2f}x unzip at long segments; twice the segments per pass", "after healing: unknown",
          "halves KV bytes read and held on any device", "finetune session proposed it on lm-0.03 (2.5 to 3 node-hours); waits for the user"),
         ("<b>4-bit V cache</b> (K stays 8-bit)",
          f"K int8 + V int4: 22% fewer KV bytes for a 0.2% to 0.6% lower ratio; 4-bit K fails (<a href=\"#tab-{n_kv}\">Table {n_kv}</a>)",
          f"about {1 / (1 - 0.22 * _share() / 100):.2f}x unzip at long segments; 28% more segments per pass", "-0.2% to -0.6%",
          "fewer KV bytes on any device", "half a day: packed V and its scales in the cache write and the attention kernel"),
         ("<b>Per-input vocabulary</b> (token list in the header; LM head and CDF over that list)",
          f"7,051 to 12,314 distinct tokens per PairLogsLong input, 20,617 to 22,657 per enwik8 input, of 151,936; "
          f"<a href=\"#tab-{n_kv}\">Table {n_kv}</a>",
          "LM head FLOPs 7x to 20x lower, all GEMM FLOPs about 1.6x lower: mostly zip (compute-bound); unzip about 1.1x",
          "+2% to +4% before the header; the 4 to 6 KB list cancels it on 1 MB inputs, pays on larger ones",
          "fewer FLOPs per token: helps most where GEMMs are compute-bound (zip; a MacBook GPU)",
          "1 day; a fixed 32,768-token list is not enough (5.1% of PairLogsLong and 8.7% of enwik8 tokens fall outside)"),
         ("<b>Prefill attention with larger query tiles</b> (zip)", "zip at 8,192 is 1.3x to 1.6x slower than vLLM (<a href=\"#tab-26\">Table 26</a>)",
          "zip about 1.3x at long segments", "none if rows keep their bits (to check as in <a href=\"#tab-23\">Table 23</a>)",
          "the idea carries over (read keys once for many queries); the tiles are per device", "half a day")]
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in R)
    return (f'<table id=tab-{n_tab} class=ideas><caption><b>Table {n_tab}.</b> Candidates for ilogs-gpu-v9, ranked by expected '
            'unzip gain on PairLogsLong. Gains are estimates from the measurements named in the second column, against v8 on one '
            'H100. The learned-head estimate is (verify step + head time) / tokens per round: verify step 1.3x a plain step '
            '(engine_check: 1.2x to 1.8x), head 4.7 ms per round of 8 drafts at 170 segments (v6 GPU head, results/v6_head). '
            '&ldquo;Other GPUs&rdquo; says why the gain does not depend on H100 kernels.</caption><thead><tr><th>change</th>'
            '<th>basis</th><th>speed (H100 estimate)</th><th>ratio</th><th>other GPUs</th><th>effort, next step</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def _share():
    P = _prof()
    if 8192 not in P:
        return 60.0
    c = _cat(P[8192]["prof"])
    return 100 * c["attention (KV reads)"] / sum(c.values())


def summary():
    E = head_est()
    if not E:
        return ""
    return ("Toward ilogs-gpu-v9 (<a href=\"#sec-10\">Sec. 10</a>): a v8 unzip step is "
            f"{_share():.0f}% attention reading the KV cache; the learned draft head would decode "
            f"{E[0]['pairlogs']['tokens']:.1f} PairLogsLong tokens per round instead of 1.2 with n-gram drafts (about {E[0]['pairlogs']['x']:.1f}x "
            "unzip), a 4-bit V cache cuts KV bytes 22% for 0.2% to 0.6% ratio, and 4-bit keys fail. ")


def section(n0, R01):
    """(summary sentence, HTML) of Sec. 10; tables n0 .. n0 + 2."""
    t_prof, t_kv, t_plan = n0, n0 + 1, n0 + 2
    E = head_est()
    sh = _share()
    html = f"""<h2 id=sec-10>10. Toward ilogs-gpu-v9: speedups that carry over to other GPUs</h2>
<p>Goal: find the next unzip and zip speedups that do not depend on H100 kernels, so that they also hold on a MacBook GPU
(Triton does not run there; a port would reimplement the kernels). On any device a step costs reading the weights plus
reading the KV cache of every segment, and plain unzip needs one step per token. So the levers that carry over are fewer KV
bytes per context token, fewer sequential rounds per token, and fewer FLOPs per token. Kernel tuning does not carry over.</p>
<ul>
<li><b>KV reads dominate</b> (<a href="#tab-{t_prof}">Table {t_prof}</a>): {sh:.0f}% of a v8 step at 8,192 tokens is
attention. At 8,192-token segments 1 MB of text reads about 37 TB of KV cache during unzip
(tokens &times; mean context &times; 28.7 KB). The cache size also caps how many segments run at once: enwik8 at 8,192
needs two passes in 55 GB (16,384 steps for 8,192-token segments in the runs of <a href="#tab-26">Table 26</a>), and a
48 GB MacBook holds less.</li>
<li><b>n-gram drafts decode few extra tokens</b>: v8&rsquo;s 3 drafts cut steps only 1.2x (PairLogsLong) to 1.3x (enwik8)
at 8,192 without <code>eq-rounds</code>. The finetune session&rsquo;s draft head for lm-0.02 accepts 2.88 extra tokens per
round on PairLogsLong (0.73 on enwik8).</li>
<li><b>Keys need 8 bits; values do not</b> (<a href="#tab-{t_kv}">Table {t_kv}</a>): 4-bit keys more than double the bits
per token, while 4-bit values with 8-bit keys cost 0.2% to 0.6% of the ratio.</li>
<li><b>The vocabulary is mostly unused</b>: a 1 MB input uses 5% to 15% of the 151,936 tokens. The LM head is 41% of the
model&rsquo;s matrix FLOPs per token (156M of 376M parameters).</li>
</ul>
{tab_prof(t_prof)}
{tab_kv(t_kv)}
{tab_plan(t_plan, t_prof, t_kv)}
<p><b>Proposal for v9:</b> v8 plus the learned draft head inside the engine&rsquo;s CUDA graph, switched on per segment
while its acceptance pays (about {E[0]['pairlogs']['x'] if E else 0:.1f}x unzip on PairLogsLong at 8,192 by the estimate of
<a href="#tab-{t_plan}">Table {t_plan}</a>, no ratio change), plus the 4-bit V cache. Fewer KV heads would follow as a model
change once the user decides on the finetune session&rsquo;s proposal, and the per-input vocabulary pays on inputs larger than
1 MB. Sliding-window attention with sinks would bound KV reads per token, but the user did not take it into a version
(<a href="#sec-7-5">Sec. 7.5</a>), so it is not proposed here.</p>"""
    return summary(), html
