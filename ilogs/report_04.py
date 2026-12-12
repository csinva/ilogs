"""Render reports/04_v19_history.html (report 04): every change that went into ilogs-gpu-v19 from the first GPU version, in
order, with the effect measured at the time and a rough accounting of how much each kind of change bought in unzip time,
zip time and ratio per GB (one H100, Fig. 2a estimator of report 01).

No new experiments. Sources: ilogs/versions.py (the chain of changes and their A/B evidence, condensed into STEPS below),
the per-GB points of data/benchmarks/results/v15_gb/bench.jsonl via data/benchmarks/long_bench_table.py (v15.4 and later,
read live, so the v19 rows fill in when its curve jobs land), Fig. 2a's hover titles in reports/01_runs.html (v1 to v14.1,
per-input estimates; report 01 is hand-edited and has no generator), real 1 GB enwik9 runs (set gb_enwik9 in the same
bench.jsonl) and the out-of-sample tuning screen data/benchmarks/results/subset_tune/*.json.
Run: .venv/bin/python ilogs/report_04.py   (then reports/make_index.py runs)
"""
import html, json, math, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "04_v19_history.html")
R01 = os.path.join(ROOT, "reports", "01_runs.html")
SUBTUNE = os.path.join(ROOT, "data", "benchmarks", "results", "subset_tune")
W = {"enwik8": 0.25, "pairlogs": 0.75}  # Fig. 2a weights (long_bench_table.PART_W)
V19_CURVE_JOBS, V19_GB1_JOBS = "2677990-94", "2677995-96"

CATS = ["model", "training", "engine kernels", "speculation", "preprocessing", "archive format", "CPU overlap", "segment length"]
CAT_NOTE = {
    "model": "architecture of the coder model: fewer layers, windows, integer format, vocabulary (each healed)",
    "training": "more or better training of the same architecture (longer heals, new data mix, teacher)",
    "engine kernels": "same bytes, faster GPU code: own engine, Triton/CUDA kernels, epilogues, packed head",
    "speculation": "speculative unzip: drafts, gating, row budget, corpus index",
    "preprocessing": "text transforms before the model: copies, hoist, side streams, line numbers, token pairs, copy hints",
    "archive format": "the per-GB archive itself: whole-chunk copies, vocabulary mask, splice markers, per-archive tuning",
    "CPU overlap": "host work overlapped with the GPU or vectorized (same bytes)",
    "segment length": "operating point on the ratio / time curve, not a new method",
}


def wavg(pl, en):
    return W["pairlogs"] * pl + W["enwik8"] * en


# ---- the chain. Each step goes from one per-GB point (version, segment) to the next; the steps telescope, so the
# per-category sums add up to the total. cats[0] is the primary category; it gets the ratio change and whatever time change
# is left after the secondary items, which carry their own A/B-measured time factors (unzip, zip: new time / old time).
# "measured" condenses the comment of the version in ilogs/versions.py (or report 01b Table 0b) at the time it was cut.
def S(ver, frm, to, cat, change, measured, sub=(), date=""):
    return dict(ver=ver, frm=frm, to=to, cat=cat, change=change, measured=measured, sub=list(sub), date=date)


STEPS = [
    S("v2", ("v1", 8192), ("v2", 8192), "speculation", "speculative unzip with n-gram drafts where faster, no padding steps, host batching, sparse masks, equal simulated rounds (n3)",
      "same bytes as v1 at n3 = 0 (report 01b Sec. 7: N1-N3, ZN2)", date="12-04"),
    S("v3", ("v2", 8192), ("v3", 8192), "engine kernels", "Triton CDF kernels, zip bounds kept on the GPU, range decoder and n-gram drafter on the GPU",
      "same bytes as v2; no zip or unzip step waits for the host"),
    S("v4", ("v3", 8192), ("v4", 8192), "preprocessing", "dedup: long repeats become copies (LZMA streams) before segmentation",
      "fewer tokens for the model; model unchanged"),
    S("v5", ("v4", 8192), ("v5", 8192), "preprocessing", "hoist (long JSON string values decoded, after the structure), columnar copies, lighter framing, one coder call per step",
      "same model; ratio up on JSON logs"),
    S("v6", ("v5", 8192), ("v6", 8192), "model", "ilogs-lm-0.01: 12-layer prune of Qwen3-0.6B-Base, fine-tuned on agent logs and healed by distillation; copies 48/192",
      "plain unzip 1.8-2.1x faster than v5; ratio PairLogsLong -4 to -10%, enwik8 -15%"),
    S("v7", ("v6", 8192), ("v7", 8192), "model", "ilogs-lm-0.02: the same recipe with 14 layers", "finetune job 2661480; results/v6_full"),
    S("v8", ("v7", 8192), ("v8", 8192), "engine kernels", "own engine without vLLM: Triton kernels with fixed tiles, FP8 KV cache, one CUDA graph per unzip step",
      "ratio within 0.1% of v7; unzip 1.58-2.24x faster without speculation, up to 2.9x with it; zip 0.63-1.17x; 2 s start vs 40 s"),
    S("v9", ("v8", 8192), ("v9", 8192), "model", "ilogs-lm-0.03: 18 layers, 15,000 steps on units up to 32K with distillation and QAT; drafts per step chosen at run time",
      "keeps gaining past 16K (lm-0.02 collapses there); segments to 32K", date="12-07"),
    S("v10", ("v9", 8192), ("v10", 8192), "model", "14 of 18 layers windowed at 1,024 keys + 4 sinks (healed 3,000 steps)",
      "exact on the engine (0 of 4,804 rows differ); results/v10_full", date="12-08"),
    S("v11", ("v10", 8192), ("v11", 8192), "model", "20-layer hybrid (16 windowed) healed 12,000 steps with Python code added",
      "held-out bits vs v10: agent -1.6% / -1.3% (8K / 32K), Python -3.9%"),
    S("v12", ("v11", 8192), ("v12", 8192), "engine kernels", "integer model and engine (int8 K/V and GEMM inputs): the same bits on any device; zip calls of 2,048 rows",
      "same job vs v11: ratio -0.07% enwik8, +0.04% PairLogs; unzip 1.11-1.19x and zip 1.45-1.53x v11's time (the price of exactness)"),
    S("v13", ("v12", 8192), ("v13", 8192), "engine kernels", "faster integer engine: zip calls of 16,384 rows, int8 GEMM tiles, parallel tokenization, batched detokenization",
      "same bits as v12; tokenization 3.5-4x faster"),
    S("v14", ("v13", 8192), ("v14", 8192), "model", "int-v3 model: pruned vocabulary, tied int8 head, int8 queries (10,000-step heal)",
      "vs v13: ratio +0.2 to +0.5%, zip -12 to -16%, unzip -6 to +6.5% (results/v14_full)"),
    S("v14.1", ("v14", 8192), ("v14.1", 8192), "training", "full Qwen vocabulary restored, heal with system logs added",
      "vs v14: ratio +0.02 to +0.15%, zip +2-3%, unzip -0.2 to +2%"),
    S("v15-v15.4", ("v14.1", 8192), ("v15.4", 8192), "archive format", "one archive per GB: copies of 64+ tokens over the whole chunk, vocabulary bitmap, splice marker after each hole (model healed 5,000 steps with holes)",
      "64 MB: AgentTrove 23.68 to 26.02, SWE-smith 36.01 to 44.24 (v15); CLP +1.7% (mask), +7.5% (marker). Also the switch from per-input to per-GB estimates", date="12-09"),
    S("v15.4 32K", ("v15.4", 8192), ("v15.4", 32768), "segment length", "back to 32K segments (the long model's best ratio)",
      "v15.4-s16k vs 32K held-out: ratio -4 to -5% for -28 to -32% unzip time"),
    S("v16-v16.3", ("v15.4", 32768), ("v16.3", 32768), "archive format", "per-archive norm gains: 47K norm-gain values tuned on a 16 MB sample at zip time and stored in the header (lr 1.2e-2)",
      "22 held-out chunks: -11.0% bits byte-weighted (syslog -16.6%, agent -1.7%); about 2.4 GPU-min of tuning per GB"),
    S("v16.4-v16.7", ("v16.3", 32768), ("v16.7", 32768), "model", "shorter windows, each healed 2,500 steps: lower layers 512 then 256, global layers 1 and 8 windowed at 8,192, 4,096, then 2,048",
      "same-job steps: unzip -4.5 to -6.6% (2667935), -1 to -16% (2668304-05), -5 to -9% (2668411-12), -6 to -10% (2668496-97); ratio -0.1 to -0.7% each", date="12-10"),
    S("v16.8", ("v16.7", 32768), ("v16.8", 32768), "training", "7,500-step consolidation heal of the v16.7 model",
      "ratio +0.6 to +0.9%, same speed (2668957-58)"),
    S("v16.8 8K", ("v16.8", 32768), ("v16.8", 8192), "segment length", "the 8K fast line", "vs 16K: unzip 1.25-1.34x faster, zip -8 to -9%, ratio -5% (2669119-20)"),
    S("v16.8w", ("v16.8", 8192), ("v16.8w", 8192), "model", "healed at 8K with global layers 1 and 8 at 1,024",
      "unzip -2 / -4%, zip -2%, ratio -0.2% (2669587-88)"),
    S("v16.8w-l18", ("v16.8w", 8192), ("v16.8w-l18", 8192), "model", "18 layers (two dropped, 5K + 7.5K heals)",
      "unzip -5 to -6%, zip -6 to -7%, ratio -2.5% agent, -0.8% logs (2669101-02)"),
    S("gating", ("v16.8w-l18", 8192), ("v16.8w-l18-g", 8192), "speculation", "speculation gating: a global budget of verified rows per step, given to the drafts with the highest calibrated P(accept); depth 7",
      "steady unzip +6.5% at 8K (2669813), +9% at 4K (2669892); same bytes"),
    S("4K", ("v16.8w-l18-g", 8192), ("v16.8w-l18-g", 4096), "segment length", "4K segments become the default of the fast line",
      "8K to 4K: unzip -17 to -18%, ratio -4.5% (Table 0b row 2)"),
    S("v17.0-l14", ("v16.8w-l18-g", 4096), ("v17.0-l14-g", 4096), "model", "14 layers (four more dropped, 8K heal)",
      "+6.0% / +3.3% bits vs the 18-layer model (agent / syslog)"),
    S("v17.1", ("v17.0-l14-g", 4096), ("v17.1", 4096), "model", "v20l14: 14 layers from the agent-heavy l14a, static integer shifts, block-wise down GEMM (7.5K heal); CPU draft tables",
      "CPU drafts +2.8% steady over gating (2669893); bits +3.1 to +3.3% vs v18wd_long", sub=[("speculation", 1 / 1.028, 1.0)]),
    S("v17.1p", ("v17.1", 4096), ("v17.1p", 4096), "engine kernels", "packed vocabulary: head, CDF and decode over the archive's present ids only",
      "steady unzip +6.0% PairLogs, +5.3% enwik8; zip GPU -11 to -14%; same ratio (2671188/360/453)"),
    S("v17.3m-v17.4", ("v17.1p", 4096), ("v17.4", 4096), "model", "windows mostly 256, then all 256, then six at 128 with the two global layers at 2,048 (5K heals)",
      "unhealed steady unzip 1.19x / 1.29x / 1.38x; healed bits +0.63% / +1.62% / +2.74% vs v20l14"),
    S("v17.4q", ("v17.4", 4096), ("v17.4q", 4096), "speculation", "corpus n-gram index drafts (480 MB decoder-side table, not in the archive) and the fused gated step (10 Triton kernels)",
      "index: steady +3.0% PairLogs, +1.8% enwik8 (2672562); fused step +4.0% / +3.6% (2672637); same archives",
      sub=[("engine kernels", 1 / (1 + wavg(0.040, 0.036)), 1.0)]),
    S("v17.5", ("v17.4q", 4096), ("v17.5", 4096), "model", "v26s10 windows: locals 64 / 128, global layers at 1,024 and 2,048 (5K heal); KV 35 GB, about 2,000 slots",
      "steady unzip +12.0%, ratio -2.0% vs v17.4q (2673243)", date="12-11"),
    S("v17.5f", ("v17.5", 4096), ("v17.5f", 4096), "preprocessing", "typed-field side streams (timestamps, hex / UUIDs, random API ids in LZMA streams) and GB copies of 48 / 128 tokens",
      "fields: PairLogs unzip -13%, zip -12%, ratio -0.14% (2673143); syslog unzip -51%, ratio +8.4%; copies: unzip -2.2%, ratio +0.66% (2673040)"),
    S("v17.6", ("v17.5f", 4096), ("v17.6", 4096), "preprocessing", "token pairs: a shared 4,096-pair dictionary with trained rows (one step per common pair), 4,096-event segments; no corpus index; remeasured with int32 GEMM epilogues",
      "pairs: unzip -14% PairLogs, -8% enwik8, ratio -1.9 / -2.3% (2673510); GEMM epilogues: steady +8.3% / +8.0%, zip GPU -11% (2674951-52)",
      sub=[("engine kernels", 1 / (1 + wavg(0.083, 0.080)), 0.92)]),
    S("v18.1", ("v17.6", 4096), ("v18.1", 4096), "preprocessing", "line-number prefixes removed into a side stream (lnum2); extra-row budget 0.5 per slot (gate_k)",
      "lnum2: PairLogs unzip -9%, ratio +2.2% (2675354); gate_k 0.5: steady +2.2% PairLogs, +5.7% enwik8 (2675353)",
      sub=[("speculation", 1 / (1 + wavg(0.022, 0.057)), 1.0)]),
    S("v18.2", ("v18.1", 4096), ("v18.2", 4096), "engine kernels", "exact attention kernels: one-pass kernel for the local layers, rounding division by one float64 reciprocal",
      "steady unzip +22.9% / +22.6%, zip about -2%, same bytes (2675584)"),
    S("v18.3", ("v18.2", 4096), ("v18.3", 4096), "model", "v27g: the two global windows halved to 512 and 1,024 (5K heal); 2,449 slots",
      "steady +13.8% / +11.1%, ratio -2.6% PairLogs, -0.2% enwik8 (2676034)"),
    S("v18.4", ("v18.3", 4096), ("v18.4", 4096), "engine kernels", "re-tiled local attention kernel (a window tile of exactly W keys)",
      "steady +7.5% / +7.6%, same bytes (2676234)"),
    S("v18.5-v18.6", ("v18.4", 4096), ("v18.6", 4096), "CPU overlap", "CPU work overlapped or vectorized: numpy detokenizer, parallel hoist and tokenize, streaming unzip, one zip call build, pipelined unzip chunks",
      "PairLogs zip 156 to 141 s, unzip 71.4 to 67.7 s per 64 MB (2676346); v18.6 zip -9.4% / -7.2% (2676833); real 1 GB enwik9 zip 16.2 to 14.6 min"),
    S("v18.7", ("v18.6", 4096), ("v18.7", 4096), "engine kernels", "zip kernels: q/k norm and RoPE in int32, o requant fused into attention",
      "zip GPU -5.3% / -5.7%, unzip within 0.2% (2676820)"),
    S("v18.8", ("v18.7", 4096), ("v18.8", 4096), "training", "v28q: 15,000 more steps, new seed, mix 50% agent / 20% syslog / 30% general",
      "Fig. 2a-weighted bits -1.99% at 4K vs v27g", date="12-12"),
    S("v18.9", ("v18.8", 4096), ("v18.9", 4096), "model", "per-KV-head windows (report 01c Sec. 8): 4 of 8 KV heads of the two long layers short, locals 53 / 117 (2.5K heal)",
      "unhealed steady +12.9% / +12.3% (2677577); healed bits +0.49% vs control"),
    S("v18.10", ("v18.9", 4096), ("v18.10", 4096), "speculation", "row budget gate_k 0.25; int32 gate-up requant epilogue",
      "gate_k: steady +0.6% PairLogs, +5.3% enwik8 (2677652); epilogue: zip GPU -2.5% (2677657); same archives",
      sub=[("engine kernels", 1.0, 0.975)]),
    S("v18.11", ("v18.10", 4096), ("v18.11", 4096), "training", "5K heal of the per-KV-head split (short heads at 245) with v28q itself as teacher",
      "bits +0.04% vs v28q (the 2.5K heal: +0.43%)"),
    S("v18.12", ("v18.11", 4096), ("v18.12", 4096), "preprocessing", "zip-time copy hints (measured-price DP over copies), gated: skipped when few events could gain",
      "PairLogs ratio +2.0%, unzip -2.6%, zip +10.8% (2677671); enwik8 skipped; 1 GB enwik9 zip +20 s"),
    S("v18.13", ("v18.12", 4096), ("v18.13", 4096), "training", "kvw16_B: 2.5K more heal steps on 16K-event rows",
      "bits -0.06% / -0.09% / -0.21% at 4K / 8K / 16K"),
    S("8K", ("v18.13", 4096), ("v18.13", 8192), "segment length", "8K segments (the 13x end of the curve)", "Fig. 2a curve points"),
    S("v19", ("v18.13", 8192), ("v19", 8192), "archive format", "per-archive norm-gain tuning dropped: zip is reproducible, no tuning pass",
      "v18.11 ablation: ratio -2.1% at every segment, same zip time (Fig. 2c, in-sample); out of sample the tuning was worth about 0.3% bits on PairLogs, 3% on enwik8"),
    S("16K", ("v19", 8192), ("v19", 16384), "segment length", "16K segments, v19's default", "v18.13 at 16K: 13.6 min zip, 15.0 min unzip at 12.55 (tuned)"),
]
PROXY = {("v19", 8192): (("v18.11-no-gains", 8192), ("v18.11", 8192))}  # used while v19's own point is pending: v18.13 x (no-gains / tuned)
REF_ROWS = {"v14.1": "v14.1", "v16-v16.3": "v16.3", "v17.6": "v17.6", "v18.2": "v18.2", "v19": "v19"}


# ---- per-GB points ----
def tmin(s):
    v, u = s.replace(",", "").split()
    return float(v) * {"h": 60, "min": 1, "s": 1 / 60}[u]


def points_fig2a():
    """v1 to v14.1 from the hover titles of report 01 Fig. 2a (per-input 1 MB containers scaled to 1 GB; rounded there)."""
    s = open(R01, encoding="utf-8").read()
    f = s[s.find("id=fig-2a"):s.find("id=fig-2b")]
    out = {}
    hidden = os.path.join(ROOT, "data/benchmarks/results/fig2a_hidden_titles.json")  # series Fig. 2a no longer draws (v14.1, ...)
    extra = json.load(open(hidden)) if os.path.exists(hidden) else []
    for t in re.findall(r"<title>(.*?)</title>", f, re.S) + extra:
        t = html.unescape(t)
        m = re.match(r"ilogs-gpu-(v1(?:4\.1)?|v\d+)[:\s(]", t)
        g = re.search(r"([\d,]+)(?: seg\.)?: ratio ([\d.]+), zip about ([\d.,]+ (?:h|min|s)) and unzip about ([\d.,]+ (?:h|min|s)) per GB", t)
        if m and g:
            v = m[1]
            if v.startswith("v15") or v.startswith("v16") or v.startswith("v17") or v.startswith("v18"):
                continue
            out.setdefault((v, int(g[1].replace(",", ""))), (float(g[2]), tmin(g[3]), tmin(g[4]), "fig2a"))
    return out


def points_gb():
    """v15.4 and later from the GB bench rows (long_bench_table.gb_points; current estimator), both parts required."""
    cwd = os.getcwd()
    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))
    try:
        import long_bench_table as L
        P = L.gb_points(L.load_v15())
    finally:
        os.chdir(cwd)
    old = {"v154gb": "v15.4", "v154l14gb": "v15.4-l14", "v154l14agb": "v15.4-l14a", "v161gb": "v16.1"}
    out = {}
    for (kind, label), d in P.items():
        if set(d) != set(W):
            continue
        r, z, u = L.wmean(d)
        if kind in old:
            v, seg = old[kind], int(label.split()[-1].replace(",", ""))
        else:
            m = re.match(r"^(v\S+?)(-short-window-model)? (\d+)K$", label)
            if not m:
                continue
            v, seg = m[1].replace("-long-window-model", "L"), int(m[3]) * 1024
        out[(v, seg)] = (r, z / 60, u / 60, "gb", {p: d[p][:3] for p in d})
    return out


def load_points():
    P = points_fig2a()
    P.update(points_gb())
    return P


def gb1_runs():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/benchmarks/results/v15_gb/bench.jsonl"))]
    return [r for r in rows if r["set"] == "gb_enwik9"]


def subtune():
    out = {}
    for s in ("rate_pairlogs", "rate_enwik8", "heldout_agent", "heldout_syslog"):
        p = os.path.join(SUBTUNE, s + ".json")
        if os.path.exists(p):
            d = json.load(open(p))
            out[s] = (d.get("job"), d["cands"])
    return out


# ---- formatting ----
def ft(m):
    return f"{m / 60:.1f} h" if m >= 60 else f"{m:.1f} min"


def dd(new, old, smaller_good, digits=0):
    x = 100 * (new / old - 1)
    if abs(x) < 0.5 * 10 ** -digits:
        return f'<span class="sub">(0%)</span>'
    good = (x < 0) if smaller_good else (x > 0)
    return f'<span class="dd {"pos" if good else "neg"}">({x:+.{digits}f}%)</span>'


def fx(f):
    """A factor as text: 2.3x or 1.06x (above 1 = better)."""
    return f"{f:.2f}x" if f < 3 else f"{f:.1f}x"


def fxs(lg):
    """A time log change (new / old) as a speedup: 1.25x, or 1/1.10x when slower."""
    if abs(lg) < 0.005:
        return "1.00x"
    return fx(math.exp(-lg)) if lg < 0 else "1/" + fx(math.exp(lg))


def seg_s(seg):
    return f"{seg // 1024}K"


# ---- the accounting ----
def resolve(P):
    """The chain's points; v19 pending -> its proxy. Returns (steps with pts, pending flags)."""
    pend = {}
    pts = {}
    for st in STEPS:
        for k in (st["frm"], st["to"]):
            if k in pts:
                continue
            if k in P:
                pts[k] = P[k][:3]
            elif k in PROXY and k[0] == "v19":
                base = pts.get(("v18.13", k[1])) or (P[("v18.13", k[1])][:3] if ("v18.13", k[1]) in P else None)
                a, b = PROXY[k]
                if base and a in P and b in P:
                    pts[k] = (base[0] * P[a][0] / P[b][0], base[1] * P[a][1] / P[b][1], base[2] * P[a][2] / P[b][2])
                    pend[k] = "proxy"
            else:
                pend[k] = "missing"
    return pts, pend


def account(pts):
    """Per-category log changes of (ratio, zip, unzip); only steps whose two points exist."""
    acc = {c: [0.0, 0.0, 0.0, 0] for c in CATS}
    used = []
    for st in STEPS:
        a, b = pts.get(st["frm"]), pts.get(st["to"])
        if not (a and b):
            continue
        lr, lz, lu = math.log(b[0] / a[0]), math.log(b[1] / a[1]), math.log(b[2] / a[2])
        for cat, fu, fz in st["sub"]:
            acc[cat][1] += math.log(fz)
            acc[cat][2] += math.log(fu)
            lz -= math.log(fz)
            lu -= math.log(fu)
        acc[st["cat"]][0] += lr
        acc[st["cat"]][1] += lz
        acc[st["cat"]][2] += lu
        acc[st["cat"]][3] += 1
        for cat, _, _ in st["sub"]:
            acc[cat][3] += 1
        used.append(st)
    return acc, used


# ---- figures ----
def fig_bars(acc):
    """Fig. 1: per category, the factor it contributed (time: old / new; ratio: new / old), log axis, blue helps, red hurts."""
    panels = [("Unzip speedup", 2, True), ("Zip speedup", 1, True), ("Ratio factor", 0, False)]
    H_ROW, LW, PW, PAD = 21, 112, 196, 8
    h = H_ROW * len(CATS) + 42
    out = []
    for title, i, is_time in panels:
        vals = {c: (-acc[c][i] if is_time else acc[c][i]) for c in CATS}
        big = max(abs(v) for v in vals.values()) > math.log(1.5)
        lo, hi = min(0.0, *vals.values()), max(0.0, *vals.values())
        pad = 0.08 * (hi - lo) + 0.01
        lo, hi = lo - pad, hi + pad
        sc = PW / (hi - lo)
        x0 = LW + PAD + (-lo) * sc
        cx = LW + PAD + PW / 2
        g = [f'<svg viewBox="0 0 {LW + PW + 2 * PAD + 6} {h}" width="100%" role="img" aria-label="{title} by category">',
             f'<text x="{cx}" y="12" text-anchor="middle" font-size="12" font-weight="600" fill="#191919">{title}</text>']
        if big:  # powers of 2, every other one when there are many
            ks = [k for k in range(-8, 9) if k and lo <= k * math.log(2) <= hi]
            if len(ks) > 5:
                ks = [k for k in ks if k % 2 == 0]
            ticks = [2.0 ** k for k in ks]
        else:
            step = 0.05 if (hi - lo) < 0.25 else 0.1
            ticks = [1 + k * step for k in range(-9, 10) if k and lo <= math.log(1 + k * step) <= hi]
        top, bot = 22, 22 + H_ROW * len(CATS)
        for t in ticks:
            x = x0 + math.log(t) * sc
            lab = (f"{t:g}x" if t >= 1 else f"1/{1 / t:g}x") if big else f"{t:.2f}x"
            g.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bot}" stroke="#ecece7"/>'
                     f'<text x="{x:.1f}" y="{bot + 12}" text-anchor="middle" font-size="9.5" fill="#666">{lab}</text>')
        g.append(f'<line x1="{x0}" y1="{top - 2}" x2="{x0}" y2="{bot}" stroke="#999"/>'
                 f'<text x="{x0}" y="{bot + 12}" text-anchor="middle" font-size="9.5" fill="#666">1x</text>')
        for j, c in enumerate(CATS):
            y = top + j * H_ROW
            v = vals[c]
            w = abs(v) * sc
            col = "#1b5fb0" if v > 0 else "#c0392b"
            f = math.exp(v)
            what = ("faster" if v > 0 else "slower") if is_time else ("higher" if v > 0 else "lower")
            tip = (f"{c}: {fx(f) if f >= 1 else fx(1 / f)} {what} ({acc[c][3]} steps)")
            g.append(f'<g><title>{html.escape(tip)}</title>'
                     f'<rect x="{LW - 2}" y="{y}" width="{PW + 2 * PAD + 8}" height="{H_ROW}" fill="transparent"/>'
                     f'<text x="{LW - 4}" y="{y + 14}" text-anchor="end" font-size="11" fill="#444">{c}</text>')
            if w > 0.5:
                xr = x0 if v > 0 else x0 - w
                g.append(f'<rect x="{xr:.1f}" y="{y + 5}" width="{w:.1f}" height="11" rx="2" fill="{col}"/>')
            g.append("</g>")
        g.append("</svg>")
        out.append("<div>" + "".join(g) + "</div>")
    return '<div class=three>' + "".join(out) + "</div>"


def fig_path(used, pts):
    """Fig. 2: unzip and zip minutes per GB after each step of the chain (log axis), and the ratio after each step."""
    seq = [used[0]["frm"]] + [s["to"] for s in used]
    labs = ["v1 8K"] + [s["ver"] for s in used]
    n = len(seq)
    Wd, Hd, L, B, T = 470, 230, 40, 40, 14
    def xs(i):
        return L + (Wd - L - 10) * i / (n - 1)
    # time panel
    lo, hi = math.log(8), math.log(1500)
    def yt(m):
        return T + (Hd - T - B) * (1 - (math.log(m) - lo) / (hi - lo))
    g = [f'<svg viewBox="0 0 {Wd} {Hd}" width="100%" role="img" aria-label="minutes per GB along the chain">']
    for m in (10, 30, 60, 180, 600):
        y = yt(m)
        g.append(f'<line x1="{L}" y1="{y:.1f}" x2="{Wd - 10}" y2="{y:.1f}" stroke="#ecece7"/>'
                 f'<text x="{L - 4}" y="{y + 3:.1f}" text-anchor="end" font-size="9.5" fill="#666">{ft(m).replace(".0", "")}</text>')
    for name, idx, col in (("unzip", 2, "#257de0"), ("zip", 1, "#f47230")):
        d = " ".join(f"{'M' if i == 0 else 'L'}{xs(i):.1f},{yt(pts[k][idx]):.1f}" for i, k in enumerate(seq))
        g.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2"/>')
        for i, k in enumerate(seq):
            g.append(f'<circle cx="{xs(i):.1f}" cy="{yt(pts[k][idx]):.1f}" r="2.6" fill="{col}" stroke="#fff" stroke-width="1">'
                     f'<title>{html.escape(labs[i])} ({k[0]} at {seg_s(k[1])}): {name} {ft(pts[k][idx])} per GB</title></circle>')
    for i in range(0, n, 6):
        g.append(f'<text x="{xs(i):.1f}" y="{Hd - B + 13}" text-anchor="middle" font-size="9" fill="#666">{html.escape(labs[i].split()[0][:9])}</text>')
    g.append(f'<text x="{(L + Wd) / 2}" y="{Hd - 6}" text-anchor="middle" font-size="10" fill="#666">step of the chain (Table 1 order)</text>')
    g.append(f'<text x="{xs(n - 1) - 2:.1f}" y="{yt(pts[seq[-1]][2]) - 7:.1f}" text-anchor="end" font-size="10" fill="#257de0">unzip</text>'
             f'<text x="{xs(n - 1) - 2:.1f}" y="{yt(pts[seq[-1]][1]) + 14:.1f}" text-anchor="end" font-size="10" fill="#c4561c">zip</text>')
    g.append("</svg>")
    # ratio panel
    rs = [pts[k][0] for k in seq]
    rl, rh = math.floor(min(rs)) - 0.2, math.ceil(max(rs)) + 0.2
    def yr(r):
        return T + (Hd - T - B) * (1 - (r - rl) / (rh - rl))
    h2 = [f'<svg viewBox="0 0 {Wd} {Hd}" width="100%" role="img" aria-label="ratio along the chain">']
    for r in range(int(math.ceil(rl)), int(rh) + 1):
        y = yr(r)
        h2.append(f'<line x1="{L}" y1="{y:.1f}" x2="{Wd - 10}" y2="{y:.1f}" stroke="#ecece7"/>'
                  f'<text x="{L - 4}" y="{y + 3:.1f}" text-anchor="end" font-size="9.5" fill="#666">{r}</text>')
    d = " ".join(f"{'M' if i == 0 else 'L'}{xs(i):.1f},{yr(r):.1f}" for i, r in enumerate(rs))
    h2.append(f'<path d="{d}" fill="none" stroke="#00b894" stroke-width="2"/>')
    for i, k in enumerate(seq):
        h2.append(f'<circle cx="{xs(i):.1f}" cy="{yr(rs[i]):.1f}" r="2.6" fill="#00b894" stroke="#fff" stroke-width="1">'
                  f'<title>{html.escape(labs[i])} ({k[0]} at {seg_s(k[1])}): ratio {rs[i]:.2f}</title></circle>')
    for i in range(0, n, 6):
        h2.append(f'<text x="{xs(i):.1f}" y="{Hd - B + 13}" text-anchor="middle" font-size="9" fill="#666">{html.escape(labs[i].split()[0][:9])}</text>')
    h2.append(f'<text x="{(L + Wd) / 2}" y="{Hd - 6}" text-anchor="middle" font-size="10" fill="#666">step of the chain (Table 1 order)</text>')
    h2.append("</svg>")
    return ('<div style="display:grid;grid-template-columns:1fr 1fr;gap:.6rem">'
            f'<div>{"".join(g)}</div><div>{"".join(h2)}</div></div>')


# ---- page ----
def render():
    P = load_points()
    pts, pend = resolve(P)
    acc, used = account(pts)
    start = pts[("v1", 8192)]
    end_key = used[-1]["to"]
    end = pts[end_key]
    v19 = {seg: P[("v19", seg)] for seg in (2048, 4096, 8192, 16384, 32768) if ("v19", seg) in P}
    v182 = P.get(("v18.2", 4096))
    tot = [math.log(end[0] / start[0]), math.log(end[1] / start[1]), math.log(end[2] / start[2])]
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    v19_pending = ("v19", 8192) in pend

    # summary numbers
    def pt(p):
        return f"{p[0]:.2f}, {ft(p[1])} zip, {ft(p[2])} unzip"
    if v19:
        v19_s = "; ".join(f"{seg_s(s)} {pt(p)}" for s, p in v19.items())
        v19_txt = f"<b>v19</b> per GB on one H100 (Fig. 2a estimator): {v19_s}"
    else:
        v19_txt = (f"<b>v19</b>&rsquo;s own curve is pending (jobs {V19_CURVE_JOBS}); until it lands the chain ends at v18.13 8K "
                   f"times the v18.11 no-tuning ablation: {pt(end)}")
    nchg = sum(st["cat"] != "segment length" for st in STEPS)
    sh = sorted(((c, -acc[c][2]) for c in CATS if c != "segment length"), key=lambda x: -x[1])
    top3 = ", ".join(f"{c} {fx(math.exp(v))}" for c, v in sh[:4])
    endlab = f"{end_key[0]} at {seg_s(end_key[1])}" + (" (proxy)" if v19_pending else "")
    summary = (
        f"<p class=box><b>Summary.</b> The {nchg} changes from ilogs-gpu-v1 to ilogs-gpu-v19, plus {len(STEPS) - nchg} moves along the segment-length curve, in order "
        f"(<a href=\"#tab-1\">Table 1</a>), with a rough split of the total gain by kind of change (<a href=\"#tab-2\">Table 2</a>). No new runs. {v19_txt}. "
        f"From v1 at 8K segments ({pt(start)}) to {endlab} ({pt(end)}): unzip <b>{fx(math.exp(-tot[2]))}</b> faster, zip "
        f"<b>{fx(math.exp(-tot[1]))}</b> faster, ratio {fx(math.exp(tot[0]))}"
        + (f"; against v18.2 at 4K (2026-12-11 morning, {pt(v182)} on today&rsquo;s estimator): unzip {fx(v182[2] / end[2])}, zip {fx(v182[1] / end[1])}, ratio {100 * (end[0] / v182[0] - 1):+.1f}%" if v182 else "")
        + f". Largest unzip factors by kind: {top3}. "
        f"Shorter segments cost ratio for speed and are counted apart ({fx(math.exp(-acc['segment length'][2]))} unzip, ratio "
        f"{100 * (math.exp(acc['segment length'][0]) - 1):+.0f}%). The split is rough: effects interact, were measured on different bases, "
        f"and the per-GB estimator changed twice (<a href=\"#sec-5\">Sec. 5</a>). Generated {now} ET.</p>")

    lead = f"""<ul class=lead>
<li><b>Goal:</b> the smallest zip and unzip time per GB on ONE H100 at a high ratio (target since 2026-12-11: about 15 min unzip per GB at ratio 13).
v19 = v18.13 without the per-archive norm-gain tuning: model kvw16_B (14 integer layers derived from
<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>, local windows 53 / 117, two global layers at 512 / 1,024 with 4 of 8 KV heads at 245,
token pairs, packed vocabulary, healed on 16K rows), gate_k 0.25, int32 gate-up epilogue, gated copy hints, 16K default segments.</li>
<li><b>Data:</b> every point is a per-GB estimate on Table 1&rsquo;s text of report 01 (enwik8 weight 1/4, PairLogsLong 3/4; ratio as a weighted geometric mean), as in
<a href="01_runs.html#fig-2a">report 01 Fig. 2a</a>. v1 to v14.1 come from Fig. 2a&rsquo;s hover titles (per-input containers, rounded to 2-3 digits);
v15.4 on from <code>data/benchmarks/results/v15_gb/bench.jsonl</code> through <code>long_bench_table.gb_points</code> (read at render time).</li>
<li><b>Accounting:</b> the steps form one chain of points (<a href="#tab-1">Table 1</a>), each from the previous point to the next, so the log changes add up to the total.
A step is given to one kind of change; where a version bundled two, the second gets its own A/B factor and the first the rest. Ratio goes to the first.</li>
<li><b>References:</b> <a href="01_runs.html">report 01</a> (figures), <a href="01b_plan.html#tab-0-plan">report 01b Table 0b</a> (levers),
<a href="01b_plan.html#tab-0-ft">Table 0c</a> (trainings), <a href="01c_codex_plan.html">report 01c</a> (plan behind v18.9 and v18.12), <code>ilogs/versions.py</code>.</li>
</ul>"""

    # Table 1
    rows = []
    prev = None
    for st in STEPS:
        a, b = pts.get(st["frm"]), pts.get(st["to"])
        ref = st["ver"] in REF_ROWS
        cats = st["cat"] + "".join(f" + {c}" for c, _, _ in st["sub"])
        if b:
            pdesc = seg_s(st['to'][1])
            if st["to"] in pend:
                pdesc += " (proxy)"
            cells = (f"<td class=rc>{b[0]:.2f} {dd(b[0], a[0], False, 1) if a else ''}</td>"
                     f"<td>{ft(b[1])} {dd(b[1], a[1], True) if a else ''}</td><td>{ft(b[2])} {dd(b[2], a[2], True) if a else ''}</td>")
        else:
            pdesc = f"{st['to'][0]} {seg_s(st['to'][1])}"
            cells = f'<td colspan=3 class=sub>pending (jobs {V19_CURVE_JOBS})</td>'
        cls = ' class=ref' if ref else (' class=segrow' if st["cat"] == "segment length" else "")
        rows.append(f"<tr{cls}><td>{html.escape(st['ver'])}</td><td class=l>{html.escape(st['change'])}</td><td class=l>{cats}</td>"
                    f"<td class='l m'>{html.escape(st['measured'])}</td><td class=l>{pdesc}</td>{cells}</tr>")
    start_row = (f"<tr class=ref><td>v1</td><td class=l>stock Qwen3-0.6B-Base in FP8 in vLLM, independent 8K segments, no speculation</td><td class=l>start</td>"
                 f"<td class='l m'>report 01 Table 1 reference GPU row</td><td class=l>8K</td><td class=rc>{start[0]:.2f}</td><td>{ft(start[1])}</td><td>{ft(start[2])}</td></tr>")
    proxy_note = ("&ldquo;proxy&rdquo;: v19 point pending, taken as v18.13 times the v18.11 no-tuning ablation. " if pend else "")
    tab1 = f"""<div class=scrollbox><table id=tab-1><caption><b>Table 1.</b> What went into v19, in order. One row per change (minor versions grouped), its kind,
the effect measured when it was cut (same-job A/B on 64 MB slices unless stated; job ids in parentheses; PairLogs / enwik8 when two numbers), and the per-GB point
after it on one H100: ratio, zip and unzip time per GB at the segment length in the &ldquo;seg.&rdquo; column. Parentheses: change against the previous row&rsquo;s point
(ratio: blue higher; times: blue faster). Shaded rows are milestones; italic grey rows only move along the segment-length curve. {proxy_note}Points from v1 to v14.1 are per-input estimates (rounded); from v15.4 on, GB-archive estimates.</caption>
<thead><tr><th>version</th><th class=l>change</th><th class=l>kind</th><th class=l>measured at the time</th><th class=l>seg.</th><th>ratio</th><th>zip / GB</th><th>unzip / GB</th></tr></thead>
<tbody>{start_row}{''.join(rows)}</tbody></table></div>"""

    # Table 2
    trs = []
    for c in CATS:
        r, z, u, n = acc[c]
        share = (u / tot[2] * 100) if tot[2] else 0
        trs.append(f"<tr{' class=segrow' if c == 'segment length' else ''}><td class=l title=\"{html.escape(CAT_NOTE[c])}\">{c}</td><td>{n}</td>"
                   f"<td>{fxs(u)}</td><td>{round(share) + 0}%</td>"
                   f"<td>{fxs(z)}</td><td>{round(z / tot[1] * 100 if tot[1] else 0) + 0}%</td>"
                   f"<td>{100 * (math.exp(r) - 1):+.1f}%</td><td class='l sub'>{html.escape(CAT_NOTE[c])}</td></tr>")
    trs.append(f"<tr class=mean><td class=l><b>total</b></td><td>{len(used)}</td><td><b>{fx(math.exp(-tot[2]))}</b></td><td>100%</td>"
               f"<td><b>{fx(math.exp(-tot[1]))}</b></td><td>100%</td><td>{100 * (math.exp(tot[0]) - 1):+.1f}%</td><td class='l sub'>v1 8K to {endlab}</td></tr>")
    tab2 = f"""<table id=tab-2><caption><b>Table 2.</b> Rough accounting by kind of change, from v1 at 8K segments to {endlab}: the product of the step factors of
<a href="#tab-1">Table 1</a> given to each kind. Speedup = old time / new time (1/x: slower); share = that kind&rsquo;s part of the total log speedup (negative: it gave time back;
shares can exceed 100% because others are negative); ratio = change of the weighted ratio. Columns multiply to the total row. Not additive effects in any stricter sense (<a href="#sec-5">Sec. 5</a>).</caption>
<thead><tr><th class=l>kind</th><th>steps</th><th>unzip speedup</th><th>share</th><th>zip speedup</th><th>share</th><th>ratio</th><th class=l>what it covers</th></tr></thead>
<tbody>{''.join(trs)}</tbody></table>"""

    fig1 = f"""<figure id=fig-1>{fig_bars(acc)}
<figcaption><b>Fig. 1.</b> The factor each kind of change contributed from v1 to {endlab} (<a href="#tab-2">Table 2</a>): unzip and zip speedup per GB and ratio, on a log axis
with a line at 1x. Blue bars to the right helped (faster, or higher ratio), red bars to the left hurt. Hover a row for the factor and the number of steps.
<div class=sub>Plotted: exp(sum of the log step changes given to each kind) over the chain of <a href="#tab-1">Table 1</a>; per-GB estimates on one H100, Table 1 text weighted 1/4 enwik8, 3/4 PairLogsLong.</div></figcaption></figure>"""
    segmoves = ", ".join(f"{seg_s(st['frm'][1])} to {seg_s(st['to'][1])} at {st['frm'][0]}" for st in used if st["cat"] == "segment length")
    fig2 = f"""<figure id=fig-2>{fig_path(used, pts)}
<figcaption><b>Fig. 2.</b> The chain of <a href="#tab-1">Table 1</a> step by step: left, unzip (blue) and zip (orange) minutes per GB on a log axis; right, the weighted ratio.
Hover a point for the version and segment length. The jumps of the ratio are mostly segment-length moves ({segmoves}).
<div class=sub>Plotted: per-GB points of every chain step (Fig. 2a estimator of report 01; v1 to v14.1 rounded in their source).</div></figcaption></figure>"""

    # Sec 4: dropped
    st_ = subtune()
    def stc(s, k):
        if s not in st_ or k not in st_[s][1]:
            return "n/a"
        return f"{st_[s][1][k]['test_pct']:+.2f}%"
    tune_row = ("per-archive norm-gain tuning (v16-v18.13)", "archive format",
                f"held-out test halves, bits (subset_tune, jobs 2677965-68): PairLogs {stc('rate_pairlogs', 'gains')}, enwik8 {stc('rate_enwik8', 'gains')}, "
                f"agent {stc('heldout_agent', 'gains')}, syslog {stc('heldout_syslog', 'gains')}; on Table 1&rsquo;s own files +2.1% ratio (tuned in sample); zip not reproducible run to run",
                "dropped in v19: small out of sample on PairLogs (3/4 of the weight), and zip output varied between runs")
    DROPPED = [tune_row,
        ("per-archive logit bias", "archive format", f"test halves: PairLogs {stc('rate_pairlogs', 'bias')}, enwik8 {stc('rate_enwik8', 'bias')}, agent {stc('heldout_agent', 'bias')}, syslog {stc('heldout_syslog', 'bias')} bits; header 63-115 KB",
         "dropped: worse than norm gains, worse than nothing on PairLogs"),
        ("per-archive channel scales", "archive format", f"test halves: PairLogs {stc('rate_pairlogs', 'sc_all')}, enwik8 {stc('rate_enwik8', 'sc_all')}, agent {stc('heldout_agent', 'sc_all')}, syslog {stc('heldout_syslog', 'sc_all')} bits",
         "built (ilogs/archive_scales.py, option scales=, default off); not in v19, which has no per-archive tuning"),
        ("ILOGS_DRAIN_ROWS (more draft rows when few slots are left)", "speculation", "flag added with the pipelined unzip (commit 978758c); no measured gain recorded", "default off"),
        ("zip CUDA graph, 32K-row zip calls, three more zip kernel flags", "engine kernels", "no gain in A/B 2676820 (Table 0b row 26)", "dropped"),
        ("K4 keys on the windowed global layers", "model", "healed: steady unzip -7.2%, zip +6%, ratio equal (2672797)", "dropped: unpacking costs more than the bytes saved"),
        ("12 layers (v17.2, v21l12)", "model", "about +9% steady unzip for -3% enwik8 ratio vs v17.1; +3.6% bits", "superseded by shorter windows"),
        ("global layer 6 windowed (v16.9), 4 KV heads on global 14 (v18wf)", "model", "v16.9: unzip -6 / -11% at 32K, ratio -0.5%; v18wf: agent ratio -1.3%, zip +22%", "off the fast path (32K only) / dropped"),
        ("corpus index on pair events (v17.6q)", "speculation", "steady +0.6% / +1.0%, wall time equal (2673979)", "dropped: pairs cover what it predicted"),
        ("pair thinning; per-archive pair dictionaries (c1 composer)", "preprocessing", "thinning: unzip unchanged (2674907); c1: +13 to +28% bits", "dropped / parked"),
        ("lower copy thresholds 32/96 and 24/64", "preprocessing", "agent ratio -1.9% / -3.0%, syslog -3.5% / -8.0% for small unzip gains (2675106)", "no better than a shorter segment"),
        ("jkeys, round-3 header transforms (wdict, counters, base64)", "preprocessing", "jkeys: no speed gain (2675717); wdict: ratio -1.3 to -4.1% PairLogs", "dropped"),
        ("skeletons with holes (01c Sec. 3), deterministic-successor rules", "preprocessing", "skeletons: optimistic bound -24 to -35% steady before costs (2677979); rules: under 0.7% steps outside syslog", "no-go"),
        ("MoE MLP, group model, segment routing, speculation selector", "model / speculation", "MoE: +32% bits at best; group model 1.9-3.6x bits; routing at most 2.5% PairLogs; selector +3.2% best cheap table", "no-go"),
        ("two-level head, width 896 / 768, static d, more slots, compact head", "model / engine", "head 1.13x (parked); width +13% bits; static d +35% bits; slots under 1%", "dropped (2026-12-10)"),
        ("2K segments", "segment length", "steady +6 to +9% for ratio -5.5% PairLogs (2672667)", "kept only as a curve point"),
    ]
    drows = "".join(f"<tr><td class=l>{a}</td><td class=l>{b}</td><td class=l>{c}</td><td class=l>{d}</td></tr>" for a, b, c, d in DROPPED)
    sec4 = f"""<h2 id=sec-4>4. Tried and dropped</h2>
<p>Changes measured on the way and left out of v19; v19 keeps only the steps of <a href="#tab-1">Table 1</a>.</p>
<details class="more fail"><summary>Unsuccessful: {len(DROPPED)} levers measured and not in v19, including the per-archive tuning (<a href="#tab-3">Table 3</a>)</summary>
<table id=tab-3><caption><b>Table 3.</b> Levers tried and dropped, with the measurement that decided (job ids in parentheses; bits changes: negative = better). Out-of-sample
tuning numbers are read from <code>data/benchmarks/results/subset_tune/*.json</code> (tuned on a 16 MB sample, scored on held-out test halves).
More detail in <a href="01b_plan.html#tab-0-plan">report 01b Table 0b</a> (dropped rows) and <a href="01b_plan.html#tab-0-ft">Table 0c</a>.</caption>
<thead><tr><th class=l>lever</th><th class=l>kind</th><th class=l>measured</th><th class=l>decision</th></tr></thead><tbody>{drows}</tbody></table>
</details>"""

    # Sec 5: honesty + real 1 GB runs
    g1 = gb1_runs()
    g1rows = "".join(f"<tr><td>{r.get('version', '').replace('ilogs-gpu-', '').replace('-short-window-model', '')}</td><td>{seg_s(r.get('segment') or 4096)}</td>"
                     f"<td class=l>{html.escape(r['arm'])}</td><td>{r.get('job')}</td><td class=rc>{r['ratio']:.3f}</td><td>{ft(r['zip_s'] / 60)}</td><td>{ft(r['unzip_s'] / 60)}</td>"
                     f"<td>{'yes' if r['roundtrip'] else 'no'}</td></tr>" for r in g1)
    if not any(r.get("version") == "ilogs-gpu-v19" for r in g1):
        g1rows += f"<tr><td>v19</td><td>8K, 16K</td><td class=l>gb48/128/marker</td><td>{V19_GB1_JOBS}</td><td colspan=4 class=sub>pending</td></tr>"
    sec5 = f"""<h2 id=sec-5>5. What is estimated and what is measured</h2>
<ul>
<li><b>Estimates, not 1 GB runs.</b> Every point of <a href="#tab-1">Table 1</a> is an estimate: fixed costs (load, graph capture, drain) once per GB, CPU per byte
and the GPU at its steady rate from 64 MB runs. Real 1 GB runs exist only for enwik9 (<a href="#tab-4">Table 4</a>); v18.5 there zipped in 16.2 min and unzipped in 20.7 min,
with the GPU rate within 0.6% of the 64 MB run. enwik9 ratios are not comparable to the Table 1 mix (no agent logs).</li>
<li><b>The estimator changed twice.</b> 2026-12-11: CPU time now scales per byte from the 64 MB runs (before, the 2 MB runs counted fixed costs about 500 times, CPU 2.6-4.8x too high);
the GB points from v15.4 on are all recomputed this way, so v18.2 at 4K reads {ft(v182[2]) if v182 else 'n/a'} unzip here against 21.2 min on 2026-12-11. 2026-12-12: points above 8K take v15.4&rsquo;s 8K Table 1 factor
(they had been on the raw archive scale). v1 to v14.1 are per-input 1 MB estimates of an older method, so the step v14.1 to v15.4 mixes the GB archive with the change of method.</li>
<li><b>Borrowed steady rate above 4K.</b> Runs at 8K and longer cannot fill every slot on the 64-100 MB rate sets, so they take the 4K steady rate and their own drain: an upper bound on their time.</li>
<li><b>In-sample tuning.</b> From v16 to v18.13 the per-archive norm gains were tuned on the same Table 1 files they compressed, which overstates them on PairLogs
(in sample +1.8% ratio, out of sample about +0.3%). So the ratios of those versions are a little high, and the &ldquo;v19&rdquo; step&rsquo;s -2.1% overstates what dropping the tuning
costs on new PairLogs text (on enwik8 the loss of about 3% is real).</li>
<li><b>Interactions.</b> Each A/B was measured on the version of its day; a kernel gain is larger when attention is a bigger part of the step, a window cut matters less after a faster kernel.
Splitting a bundled step by its A/B factor and giving the rest to the first kind is a convention. Segment-length moves change both time and ratio and are kept as their own row.</li>
<li><b>Rounding.</b> v1 to v14.1 come from rounded hover titles (e.g. &ldquo;1.2 h&rdquo;), good to about 4%.</li>
</ul>
<table id=tab-4><caption><b>Table 4.</b> Real 1 GB archives (all of enwik9, one H100, one archive, exact round trip checked): measured zip and unzip wall time and ratio (enwik9 only, so lower
than the Table 1 mix). Arms: base, [dp] = with zip-time copy hints. Read from set gb_enwik9 of <code>bench.jsonl</code>; v19 rows appear when jobs {V19_GB1_JOBS} finish.</caption>
<thead><tr><th>version</th><th>segment</th><th class=l>arm</th><th>job</th><th>ratio</th><th>zip</th><th>unzip</th><th>exact</th></tr></thead><tbody>{g1rows}</tbody></table>"""

    cost = """<details><summary>Computational cost</summary>
<p>This report ran no jobs: it reads existing results (CPU, a few seconds to render). The runs it summarizes are costed where they were reported: report 01b
(<a href="01b_plan.html">Computational cost</a> and <a href="01b_plan.html#tab-0-ft">Table 0c</a>: about 17 H100 node-hours of fine-tuning on 2026-12-10 to 12-11) and report 02
(model trainings v6 to v14). The per-GB points come from one-GPU jobs of 10-60 min each (gb_archive_bench.py; job ids in <a href="#tab-1">Table 1</a>).</p></details>"""
    repro = f"""<details><summary>Reproducibility</summary>
<p>Prompt for a coding agent:</p><pre>In /data/chandan.singh/misc/ilogs, write reports/04_v19_history.html with a generator ilogs/report_04.py (house style of ilogs/report_01b_plan.py and AGENTS.md:
theme reports/theme.css, topnav, summary box, ul.lead, numbered sections, numbered tables and figures with self-contained captions, diffs in dd pos/neg spans, ratios not bytes,
collapsed unsuccessful levers, Computational cost and Reproducibility sections; rerun reports/make_index.py and add a CARDS entry for 04).
Question: what went into ilogs-gpu-v19 from ilogs-gpu-v1, and roughly how much did each kind of change help (no new experiments)?
Sources: ilogs/versions.py (every version's comment: what changed and its A/B), report 01b Tables 0b and 0c, report 01c Sec. 7-8.
Per-GB points: v1-v14.1 from report 01 Fig. 2a hover titles (8K segments); v15.4 and later from data/benchmarks/results/v15_gb/bench.jsonl via
data/benchmarks/long_bench_table.py (gb_points(load_v15()), wmean: enwik8 1/4, PairLogs 3/4; run from the repo root). Real 1 GB runs: set gb_enwik9 of the same file.
Out-of-sample tuning: data/benchmarks/results/subset_tune/*.json (test_pct).
Build one chain of (version, segment) points from v1 8K to v19 (8K then 16K), each step given to a kind (model, training, engine kernels, speculation, preprocessing,
archive format, CPU overlap, segment length); bundled steps give the secondary kind its A/B factor. Sum log changes per kind (Table 2, Fig. 1 diverging bars on a log axis),
plot the chain (Fig. 2). While v19's curve (jobs {V19_CURVE_JOBS}) is missing, use v18.13 times v18.11-no-gains / v18.11 at 8K as a proxy and say so.
State the caveats: estimator changes (2026-12-11 CPU per byte from 64 MB runs; 2026-12-12 8K Table 1 factor above 8K), in-sample tuning before v19, borrowed 4K steady rate for 8K+.
Render with Playwright (PLAYWRIGHT_BROWSERS_PATH=/data20/chandan.singh/cache/ms-playwright) and check for overlaps.
Run: .venv/bin/python ilogs/report_04.py</pre></details>"""

    style = """<style>
#tab-1 td.l, #tab-1 th.l, #tab-2 td.l, #tab-2 th.l, #tab-3 td.l, #tab-3 th.l, #tab-4 td.l, #tab-4 th.l { text-align:left; }
#tab-1 { table-layout:auto; }
#tab-1 td.m { font-size:.72rem; color:var(--text-2); min-width:200px; }
#tab-1 td:nth-child(2) { min-width:210px; }
#tab-1 td:nth-child(n+6) { white-space:nowrap; width:1%; }
#tab-1 td:first-child, #tab-1 td:nth-child(5) { white-space:normal; max-width:72px; overflow-wrap:anywhere; }
#tab-1 td:nth-child(3) { max-width:95px; }
#tab-1 td { font-size:.76rem; }
tr.segrow td { font-style:italic; color:var(--text-2); }
.scrollbox { max-height:78vh; overflow:auto; border:1px solid var(--border); border-radius:8px; margin:.35rem 0 .8rem; }
.scrollbox table { margin:0; border:none; }
.scrollbox thead th { position:sticky; top:0; background:var(--surface-1); z-index:1; }
#tab-3 td { font-size:.76rem; }
</style>"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>04. What went into v19</title><link rel="stylesheet" href="theme.css">{style}</head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>04. What went into v19: the changes from v1 and what each bought</h1>
{summary}
{lead}
<h2 id=sec-1>1. Background</h2>
<p>ilogs codes text with an LLM and a range coder; unzip must recompute every token&rsquo;s distribution, so the cost is one model step per token (fewer with speculation).
v1 ran stock Qwen3-0.6B-Base in vLLM. Between 2026-12-04 and 2026-12-12 the project cut about 70 named versions; this report keeps the {len(STEPS)} steps on the path to v19 and
puts the side branches and failures in <a href="#sec-4">Sec. 4</a>. Kinds of change (<a href="#tab-2">Table 2</a>, last column) follow the user&rsquo;s list plus &ldquo;segment length&rdquo;,
which is a point on the ratio / time curve rather than a method.</p>
<h2 id=sec-2>2. The chain of changes</h2>
{tab1}
<h2 id=sec-3>3. Rough accounting</h2>
<p>Unzip time per GB fell {fx(math.exp(-tot[2]))} and zip time {fx(math.exp(-tot[1]))}; the ratio moved {100 * (math.exp(tot[0]) - 1):+.1f}%.
<a href="#tab-2">Table 2</a> and <a href="#fig-1">Fig. 1</a> split this by kind; <a href="#fig-2">Fig. 2</a> shows the path.</p>
{tab2}
{fig1}
{fig2}
{sec4}
{sec5}
{cost}
{repro}
<script>
function openTarget(){{const t=document.getElementById(location.hash.slice(1));if(!t)return;let p=t;while(p){{if(p.tagName==="DETAILS")p.open=true;p=p.parentElement;}}t.scrollIntoView();}}
window.addEventListener("hashchange",openTarget);document.addEventListener("DOMContentLoaded",openTarget);
</script>
</body></html>
"""


def main():
    page = render()
    open(OUT, "w", encoding="utf-8").write(page)
    print("wrote", OUT)
    subprocess.run([sys.executable, os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
