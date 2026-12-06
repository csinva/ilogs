"""Generate reports/02_finetune_qwen_log_compression.html: the agent-log fine-tuning corpus (sources found, what was downloaded, corpus
statistics, swarm data) and the LoRA fine-tuning pipeline for Qwen3-0.6B-Base (parity checks, throughput / MFU).
Inputs: data/agent_logs/stats.json (data/agent_logs/profile.py), data/agent_logs/catalog.py, the licence, trace and quality
audits (license_audit.json, license_audit_raw.json, trace_audit.json, quality_rank.json), and the fine-tune benchmark
runs under /data20/chandan.singh/runs/lp03_ft (collected once into data/agent_logs/results/ft_bench.json).
Run: .venv/bin/python -m ilogs.report_02 [--collect]
"""
import datetime, glob, html, json, math, os, subprocess, sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "agent_logs"))
import catalog as C  # noqa: E402

OUT = ROOT / "reports" / "02_finetune_qwen_log_compression.html"
STATS = ROOT / "data" / "agent_logs" / "stats.json"
BENCH = ROOT / "data" / "agent_logs" / "results" / "ft_bench.json"
OVERLAP = ROOT / "data" / "agent_logs" / "eval_overlap.json"  # data/agent_logs/eval_overlap.py
AL = ROOT / "data" / "agent_logs"
LIC = AL / "license_audit.json"       # licenses.py: per-session licence filter of the mixed sources
LIC_RAW = AL / "license_audit_raw.json"  # audit_licenses.py: Hugging Face licence tags and card lines
QUAL = AL / "quality_rank.json"       # rank_quality.py
TRACE = AL / "trace_audit.json"       # audit_traces.py
RUNS = Path("/data20/chandan.singh/runs/lp03_ft")
# benchmark runs shown in Table 8: (run dir, label, attention, rows per GPU, GPUs, rank, compile mode)
BENCH_RUNS = [
    ("bench_2654695/flex_B2", "flex, B 2 (reference)", "flex", 2, 1, 64, "default"),
    ("bench_2654695/flex_B3", "flex, B 3", "flex", 3, 1, 64, "default"),
    ("bench_2654695/flex_B3_mat", "flex, B 3, max-autotune", "flex", 3, 1, 64, "max-autotune"),
    ("bench_2654695/varlen_B2", "varlen, B 2", "varlen (cuDNN)", 2, 1, 64, "default"),
    ("bench_2654695/varlen_B3", "varlen, B 3", "varlen (cuDNN)", 3, 1, 64, "default"),
    ("bench_2654695/varlen_B3_mat", "varlen, B 3, max-autotune", "varlen (cuDNN)", 3, 1, 64, "max-autotune"),
    ("bench_2654730/fa4_B3", "varlen + FA4 flag, B 3", "varlen (cuDNN)", 3, 1, 64, "default"),
    ("bench_2654695/varlen_B3_r16", "varlen, B 3, rank 16", "varlen (cuDNN)", 3, 1, 16, "default"),
    ("bench_2654695/varlen_B3_r128", "varlen, B 3, rank 128", "varlen (cuDNN)", 3, 1, 128, "default"),
    ("bench_2654695/flex_B3_8gpu", "flex, B 3, 8 GPUs", "flex", 3, 8, 64, "default"),
    ("bench_2654695/varlen_B3_8gpu", "varlen, B 3, 8 GPUs", "varlen (cuDNN)", 3, 8, 64, "default"),
]
JOBS = [(2654616, "lp03-ft-smoke", 427, 8, "parity check (flex), 60-step runs on 1 and 8 GPUs"),
        (2654632, "lp03-ft-bench", 366, 8, "first variant sweep (varlen crashed: backward buffer of 259 GiB)"),
        (2654695, "lp03-ft-bench", 629, 8, "variant sweep after the varlen fix, 8-GPU runs"),
        (2654730, "lp03-ft-bench", 250, 8, "FA4 flag variants"),
        (2654801, "lp03-ft-profile", 63, 2, "CUDA-time profile, 2 GPUs"),
        (2655927, "lp03-ft-pilot", 60, 8, "pilot, crashed at start (bad --caps quoting in the sbatch)"),
        (2655940, "lp03-ft-pilot", 6510, 8, "first pilot, on the corpus before the licence and trace audits and minification (superseded)"),
        (2656142, "il02-ft-mfu", 235, 8, "MFU round 2, crashed (inductor compile worker pool)"),
        (2656144, "il02-ft-mfu", 165, 8, "MFU round 2, crashed (same)"),
        (2656151, "il02-ft-mfu", 424, 8, "MFU round 2: FA4, epilogues, RoPE, FP8, 8 GPUs"),
        (2656154, "il02-ft-mfu", 272, 8, "MFU round 2: flat gradient buffer"),
        (2656156, "il02-ft-mfu", 279, 8, "MFU round 2: quack CE, CUDA graphs"),
        (0, "il02-attn-bench / ft-check / ce-bench / ft-dbg", 621, 1, "kernel micro-benchmarks and parity checks, 1-2 GPUs (srun)"),
        (2656179, "il02-ft-pilot", 5624, 8, "second pilot, with PairLogs and the looser overlap filter (superseded)"),
        (2656298, "il02-ft-pilot", 4413, 8, "round 2 pilot, 26 agent-log sources, preempted at step 6,150 (P4)"),
        (2656435, "il02-ft-pilot", 1089, 8, "round 2 pilot, resumed to the end (step 7,332)")]
# MFU round 2 (reports/slurm_scripts/il02_ft_mfu.sbatch; forum_swarm + openresearcher, each capped at 300M tokens, 60 steps):
# (job, run, label, GPUs). Throughput is the steps 21-40 window (before any profiler window, after compilation).
MFU_RUNS = [(2656151, "varlen_B3_old", "cuDNN varlen, B 3 (round 1 best; reference)", 1),
            (2656151, "varlen_B3", "+ LoRA adds in matmul epilogues, RoPE tables outside the graph", 1),
            (2656151, "fa4_B3_old", "FA4 attention (without the two changes above)", 1),
            (2656151, "fa4_B3", "FA4 + epilogues + RoPE", 1),
            (2656151, "fa4_B3_fp8bwd", "  + FP8 dL/dx matmuls (frozen weights)", 1),
            (2656151, "fa4_B3_fp8all", "  + FP8 forward and dL/dx matmuls", 1),
            (2656151, "fa4_B3_mat", "  + max-autotune", 1),
            (2656151, "fa4_B3_8gpu", "FA4 + epilogues + RoPE, 8 GPUs", 8),
            (2656154, "fa4_B3_8gpu", "  + flat gradient buffer, one all-reduce, no host syncs, 8 GPUs", 8),
            (2656156, "fa4_B3_fusedce", "FA4 + epilogues + RoPE + flat grads (1 GPU)", 1),
            (2656156, "fa4_B3", "  + quack fused linear cross-entropy", 1),
            (2656156, "fa4_B3_cg", "  + CUDA graphs (reduce-overhead)", 1),
            (2656156, "fa4_B2", "  with B 2", 1),
            (2656156, "fa4_B3_8gpu", "  + quack CE, 8 GPUs (pilot configuration)", 8)]
MFU_PROFILE = (2656156, "fa4_B3_8gpu")
PREV_PILOT = 2656179  # second pilot (with PairLogs, looser overlap filter): its gains are quoted in the summary
R2_PILOT = 2656298  # round 2 pilot: the 26 agent-log sources of round 2, no general text (compared with the round 3 pilot in Table 1)
PILOT_RESUMES = [2656818, 2657639, 2657958]  # jobs that resumed the pilot after a P4 preemption (same run dir)
PILOT_JOB = 2656665  # round 3 pilot (reports/slurm_scripts/il02_ft_pilot.sbatch): 40 agent-log sources + 20% FineWeb-Edu; elapsed time from sacct
GEN_CAP = 1124012077  # FineWeb-Edu training-token cap: 0.25 x the agent-log training tokens, so general text is 20% of the mix


def collect():
    out = {"runs": {}, "check": None, "profile": None}
    for d, *_ in BENCH_RUNS:
        recs = [json.loads(l) for l in open(RUNS / d / "log.jsonl")] if (RUNS / d / "log.jsonl").exists() else []
        tr = [r for r in recs if r.get("event") == "train"]
        if tr:
            last = [r for r in tr if r["step"] > 20]  # steady state (steps 21-60; compile happens in the first window)
            out["runs"][d] = dict(tok_s_gpu=sum(r["tok_s_gpu"] for r in last) / len(last), mfu=sum(r["mfu"] for r in last) / len(last),
                                  mem_gb=tr[-1]["mem_gb"], loss_last=tr[-1]["loss"],
                                  data=next(r for r in recs if r.get("event") == "data"))
    log = ROOT / "reports/slurm_scripts/slurm_logs/lp03-ft-bench_2654730.out"
    for l in open(log):
        if l.startswith("CHECK "):
            out["check"] = json.loads(l[6:])
    prof = RUNS / "profile_2654801/varlen/profile.txt"
    if prof.exists():
        out["profile"] = {l.split(": ")[0]: float(l.split(": ")[1].rstrip("%")) / 100 for l in open(prof).read().split("\n\n")[0].splitlines()}
    pl = RUNS / f"pilot_{PILOT_JOB}" / "log.jsonl"
    if pl.exists():
        recs = [json.loads(l) for l in open(pl)]
        tr = [r for r in recs if r.get("event") == "train" and r["step"] > 100]
        ela = subprocess.run(["sacct", "-j", ",".join(map(str, [PILOT_JOB] + PILOT_RESUMES)), "-X", "-n", "-o", "ElapsedRaw"], capture_output=True, text=True).stdout.split()
        ela = [str(sum(int(x) for x in ela))] if ela else ela  # preempted at P4 and resumed from lora_last.pt: total time of all parts
        out["pilot"] = dict(data=next(r for r in recs if r.get("event") == "data"), evals=[r for r in recs if r.get("event") == "eval"],
                            tok_s_gpu=sum(r["tok_s_gpu"] for r in tr) / max(1, len(tr)), mfu=sum(r["mfu"] for r in tr) / max(1, len(tr)),
                            loss_last=tr[-1]["loss"] if tr else None, last_step=tr[-1]["step"] if tr else 0,
                            elapsed_s=int(ela[0]) if ela else 0, done=any(r.get("event") == "done" for r in recs) or (RUNS / f"pilot_{PILOT_JOB}" / "merged").exists())
    p2 = RUNS / f"pilot_{R2_PILOT}" / "log.jsonl"
    if p2.exists():
        recs = [json.loads(l) for l in open(p2)]
        out["r2_pilot"] = dict(data=next(r for r in recs if r.get("event") == "data"), evals=[r for r in recs if r.get("event") == "eval"])
    # general text: FineWeb-Edu rows before / after the Wikipedia URL filter
    import pyarrow.parquet as pq0, numpy as np
    out["general"] = dict(rows_raw=sum(pq0.read_metadata(f).num_rows for f in glob.glob("/data20/chandan.singh/data/agent_logs/raw/fineweb_edu/sample/10BT/*.parquet")),
                          rows_kept=sum(pq0.read_metadata(f).num_rows for f in glob.glob("/data20/chandan.singh/data/agent_logs/sessions/fineweb_edu/*.parquet")),
                          tokens=int(sum(np.load(f)["ntok"].sum() for f in glob.glob("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min/fineweb_edu/part-*.docs.npy"))))
    pp = RUNS / f"pilot_{PREV_PILOT}" / "log.jsonl"
    if pp.exists():
        ev = [r for r in map(json.loads, open(pp)) if r.get("event") == "eval"]
        out["prev_pilot"] = {k: ev[0][k] / ev[-1][k] - 1 for k in ev[0] if k.startswith("bench_")}  # ratio change = bpb0 / bpb1 - 1
    # share of characters in base64-like runs (>= 200 chars of [A-Za-z0-9+/=]) for the evaluation data that stays above 1.5 bits/byte
    import re, pyarrow.parquet as pq
    b64 = re.compile(r"[A-Za-z0-9+/=]{200,}")
    share = lambda ts: sum(len(x) for t in ts for x in b64.findall(t)) / max(1, sum(map(len, ts)))
    out["base64_share"] = {
        "bench_swe_chat_long": share([open(f, encoding="utf-8").read() for f in (
            "/data20/chandan.singh/data/swe_chat/sessions/b87fd1f8-04af-4031-bfeb-2a57d393cf9e.jsonl",
            "/data20/chandan.singh/data/swe_chat/sessions/019ed936-c4f5-7a21-ad41-d1eed95dc4df.jsonl")]),
        "val_pi_sessions": share([t for f in sorted(glob.glob("/data20/chandan.singh/data/agent_logs/sessions/pi_sessions/*.parquet"))
                                  for t in pq.read_table(f, columns=["text"]).column("text").to_pylist()])}
    out["mfu"] = {}
    for job, run, *_ in MFU_RUNS:
        f = RUNS / f"mfu_{job}" / run / "log.jsonl"
        if f.exists():
            rec = next((r for r in map(json.loads, open(f)) if r.get("event") == "train" and r["step"] == 40), None)
            if rec:
                out["mfu"][f"{job}/{run}"] = dict(tok_s_gpu=rec["tok_s_gpu"], mfu=rec["mfu"], mem_gb=rec["mem_gb"], loss=rec["loss"])
    pf = RUNS / f"mfu_{MFU_PROFILE[0]}" / MFU_PROFILE[1] / "profile.txt"
    if pf.exists():
        out["profile2"] = {l.split(": ")[0]: float(l.split(": ")[1].rstrip("%")) / 100 for l in open(pf).read().split("\n\n")[0].splitlines() if l.endswith("%")}
    BENCH.parent.mkdir(parents=True, exist_ok=True)
    BENCH.write_text(json.dumps(out, indent=1) + "\n")


def dd(x, ref, fmt="{:+.1f}", scale=1.0):
    d = (x - ref) * scale
    cls = "pos" if d > 0 else "neg" if d < 0 else ""
    return f' <span class="dd {cls}">({fmt.format(d)})</span>'


def kb(n):
    return f"{n / 1e6:,.1f} MB" if n >= 1e6 else f"{n / 1e3:,.0f} KB"


def fig_lengths(per):
    """Session size (p10-p90 bar, median tick, max dot) per source, log x axis; inline SVG with hover titles."""
    rows = sorted(per.items(), key=lambda kv: -kv[1]["q_bytes"]["p50"])
    W, rowh, left, right = 760, 17, 150, 20
    H = 30 + rowh * len(rows)
    lo, hi = math.log10(1e3), math.log10(3e8)
    X = lambda v: left + (math.log10(max(v, 1e3)) - lo) / (hi - lo) * (W - left - right)
    kinds = sorted({C.SOURCES[s][0] for s in per})
    col = {k: c for k, c in zip(kinds, ["#2a6fdb", "#d1495b", "#3f8f5a", "#8a5cc2", "#d98a1c", "#3a9fb5", "#7d7d7d", "#b5651d", "#c2185b", "#5d6d7e"])}
    g = []
    for t in range(3, 9):
        x = X(10 ** t)
        g.append(f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{H - 4}" stroke="var(--border,#ddd)" stroke-width="0.6"/>'
                 f'<text x="{x:.1f}" y="12" font-size="10" text-anchor="middle" fill="currentColor">{["1 KB", "10 KB", "100 KB", "1 MB", "10 MB", "100 MB"][t - 3]}</text>')
    for i, (s, v) in enumerate(rows):
        y = 26 + i * rowh
        q = v["q_bytes"]; c = col[C.SOURCES[s][0]]
        tip = html.escape(f"{s} ({C.SOURCES[s][0]}): {v['sessions']:,} sessions; p10 {kb(q['p10'])}, median {kb(q['p50'])}, "
                          f"p90 {kb(q['p90'])}, max {kb(q['max'])}")
        g.append(f'<g><title>{tip}</title><text x="{left - 6}" y="{y + 4}" font-size="10.5" text-anchor="end" fill="currentColor">{s}</text>'
                 f'<rect x="{X(q["p10"]):.1f}" y="{y - 4}" width="{max(1.5, X(q["p90"]) - X(q["p10"])):.1f}" height="9" rx="2" fill="{c}" opacity="0.55"/>'
                 f'<line x1="{X(q["p50"]):.1f}" y1="{y - 6}" x2="{X(q["p50"]):.1f}" y2="{y + 7}" stroke="{c}" stroke-width="2.4"/>'
                 f'<circle cx="{X(q["max"]):.1f}" cy="{y + 0.5}" r="2.4" fill="{c}"/></g>')
    leg = " ".join(f'<span style="color:{col[k]}">&#9632;</span> {k}' for k in kinds)
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" aria-label="session sizes per source">{"".join(g)}</svg>'
            f'<div class=sub>{leg}</div>')


def render(st, b):
    per, tot = st["per_source"], st["total"]
    now = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    kinds = {}
    for s, v in per.items():
        k = C.SOURCES[s][0]
        kinds[k] = kinds.get(k, 0) + v["tokens"]
    swarm_src = [s for s in per if C.SOURCES[s][0] == "swarm"]
    swarm_tok = sum(per[s]["tokens"] for s in swarm_src)
    real_src = [s for s in per if C.SOURCES[s][0].startswith("real")]
    real_tok = sum(per[s]["tokens"] for s in real_src)
    long_share = sum(per[s]["share_bytes_ge_100k"] * per[s]["bytes"] for s in per) / tot["bytes"]
    R = b["runs"]
    ref = R["bench_2654695/flex_B2"]
    best = R["bench_2654695/varlen_B3"]
    best8 = R["bench_2654695/varlen_B3_8gpu"]
    ck = b["check"]
    pil = b.get("pilot")
    jobs = JOBS + ([(PILOT_JOB, "il02-ft-pilot", pil["elapsed_s"], 8, f"round 3 pilot fine-tune, {pil['last_step']:,} steps, {pil['data']['train_tokens'] / 1e9:.2f}B tokens, evals every 1,000 steps; time of {1 + len(PILOT_RESUMES)} parts (jobs {', '.join(map(str, PILOT_RESUMES))} resumed it after P4 preemptions)")] if pil else [])
    node_h = sum(sec * g / 8 for _, _, sec, g, _ in jobs) / 3600

    # Table 2: corpus per source
    order = sorted(per, key=lambda s: (C.SOURCES[s][0], -per[s]["tokens"]))
    rows1 = []
    for s in order:
        v, (kind, url, lic, agents, taken, note) = per[s], C.SOURCES[s]
        rows1.append(f'<tr><td><a href="{url}">{s}</a></td><td>{kind}</td><td class=note>{html.escape(agents)}</td><td>{html.escape(lic)}</td>'
                     f'<td class=num>{v["raw_gb"]:.1f}</td><td class=num>{v["sessions"]:,}</td><td class=num>{v["bytes"] / 1e9:.2f}</td>'
                     f'<td class=num>{v["tokens"] / 1e9:.2f}</td><td class=num>{kb(v["q_bytes"]["p50"])}</td><td class=num>{kb(v["q_bytes"]["p90"])}</td>'
                     f'<td class=num>{v["share_bytes_ge_100k"]:.0%}</td><td class=num>{v["minify_saving"]:.1%}</td><td class=num>{v["dup_sessions"]:,}</td><td class=num>{v["secret_sessions"]:,}</td><td class=num>{v["eval_overlap_sessions"]:,}</td><td class=num>{v["nonagentic_sessions"]:,}</td></tr>')
    rows1.append(f'<tr class=mean><td>total</td><td></td><td></td><td></td><td class=num>{tot["raw_gb"]:.1f}</td><td class=num>{tot["sessions"]:,}</td>'
                 f'<td class=num>{tot["bytes"] / 1e9:.1f}</td><td class=num>{tot["tokens"] / 1e9:.1f}</td><td></td><td></td>'
                 f'<td class=num>{long_share:.0%}</td><td class=num>{1 - tot["bytes"] / tot["bytes_raw"]:.1%}</td><td class=num>{tot["dup_sessions"]:,}</td><td class=num>{tot["secret_sessions"]:,}</td><td class=num>{tot["eval_overlap_sessions"]:,}</td><td class=num>{tot["nonagentic_sessions"]:,}</td></tr>')
    notes1 = "".join(f"<li><b>{s}</b>: {html.escape(C.SOURCES[s][4])}{'; ' + html.escape(C.SOURCES[s][5]) if C.SOURCES[s][5] else ''}</li>" for s in order)

    # Table 3: licence audit per source
    lic, lraw = json.loads(LIC.read_text()), json.loads(LIC_RAW.read_text())
    rowsL = []
    for s in order:
        hf = lraw.get(s, {}).get("hf_license")
        hf = ", ".join(hf) if isinstance(hf, list) else (hf or "")
        if s in lic:
            d = lic[s]
            drops = sorted(((k[5:], n) for k, n in d["metadata"].items() if k.startswith("drop:")), key=lambda x: -x[1])
            verdict = "per session: kept " + ("MIT, Apache, BSD, ISC, CC0, CC-BY" if s != "pi_sessions" else "sessions from MIT and CC-BY upstream datasets")
            why = ", ".join(f"{html.escape(k)} {n:,}" for k, n in drops[:5]) + (f", {len(drops) - 5} more" if len(drops) > 5 else "")
            rowsL.append(f'<tr><td>{s}</td><td>{html.escape(C.SOURCES[s][2])}</td><td>{html.escape(hf)}</td><td>{verdict}</td>'
                         f'<td class=num>{d["built_sessions"]:,}</td><td class=num>{d["dropped_sessions"]:,}</td><td class=note>{why}</td></tr>')
        else:
            rowsL.append(f'<tr><td>{s}</td><td>{html.escape(C.SOURCES[s][2])}</td><td>{html.escape(hf)}</td><td>kept (whole source)</td>'
                         f'<td class=num>{per[s]["sessions_all"]:,}</td><td class=num>0</td><td></td></tr>')
    lic_drop = sum(d["dropped_sessions"] for k, d in lic.items() if k in C.SOURCES)  # PairLogs is excluded whole (Sec. 3.5)
    # Table 4: trace audit and quality ranking
    qual, trace = json.loads(QUAL.read_text()), json.loads(TRACE.read_text())
    tier_name = {3: "product", 2: "research scaffold", 1: "simulated world"}
    rowsQ = []
    for i, r in enumerate(qual, 1):
        s, a = r["source"], trace.get(r["source"], {})
        mods = ", ".join(m for m, _ in r["models"][:3])
        rowsQ.append(f'<tr><td class=num>{i}</td><td>{s}</td><td>{C.SOURCES[s][0]}</td><td>{r["harness"]} ({tier_name[r["harness"]]})</td><td class=note>{html.escape(r["harness_what"])}</td>'
                     f'<td class=num>{r["frontier"]:.0%}{"" if r["frontier_from"] == "sample" else "*"}</td><td class=note>{html.escape(mods)}</td>'
                     f'<td class=num>{a.get("tool_call_share", 0):.0%}</td><td class=num>{a.get("agentic_share", 0):.0%}</td>'
                     f'<td class=num>{per[s]["tokens"] / 1e9:.2f}</td><td class=num>{r["score"]:.2f}</td></tr>')
    top_tok = sum(per[r["source"]]["tokens"] for r in qual if r["score"] >= 1.5)
    n_top = sum(1 for r in qual if r["score"] >= 1.5)
    n_na = tot["nonagentic_sessions"]
    rows2 = "".join(f"<tr><td>{html.escape(n)}</td><td>{html.escape(w)}</td></tr>" for n, w in C.SWARM_PROJECTS)
    rows3 = "".join(f'<tr><td><a href="{u}">{html.escape(n)}</a></td><td class=num>{html.escape(sz)}</td><td>{html.escape(l)}</td><td>{html.escape(r)}</td></tr>'
                    for n, u, sz, l, r in C.CANDIDATES)
    excl = "".join(f"<li><b>{html.escape(n)}</b>: {html.escape(r)}</li>" for n, r in C.EXCLUDED)

    rows4 = []
    for d, label, attn, B, g, r, mode in BENCH_RUNS:
        v = R.get(d)
        if not v:
            continue
        cls = ' class=ref' if d.endswith("flex_B2") else ""
        rows4.append(f'<tr{cls}><td>{label}</td><td>{attn}</td><td class=num>{B}</td><td class=num>{g}</td><td class=num>{r}</td><td>{mode}</td>'
                     f'<td class=num>{v["tok_s_gpu"] / 1e3:.1f}{"" if cls else dd(v["tok_s_gpu"] / 1e3, ref["tok_s_gpu"] / 1e3)}</td>'
                     f'<td class=num>{v["mfu"] * 100:.1f}{"" if cls else dd(v["mfu"] * 100, ref["mfu"] * 100)}</td><td class=num>{v["mem_gb"]:.0f}</td></tr>')
    prof = b["profile"] or {}
    fam = {"attention": "attention (cuDNN SM90 flash, forward + backward)", "matmul": "matmuls (cuBLAS nvjet)",
           "triton (fused elementwise / norm / CE)": "Triton (compiled elementwise: norms, RoPE, SiLU, residuals, CE softmax)", "other": "other"}
    prof2 = b.get("profile2") or {}
    fam["nccl"] = "NCCL all-reduce (and waiting for other ranks)"
    rows5 = "".join(f"<tr><td>{fam.get(k, k)}</td><td class=num>{prof.get(k, 0):.1%}</td><td class=num>{prof2.get(k, 0):.1%}</td></tr>"
                    for k in sorted(set(prof) | set(prof2), key=lambda k: -max(prof.get(k, 0), prof2.get(k, 0))))
    M = b.get("mfu", {})
    mref = M.get("2656151/varlen_B3_old")
    rowsM = []
    for job, run, label, g in MFU_RUNS:
        v = M.get(f"{job}/{run}")
        if not v or not mref:
            continue
        cls = " class=ref" if run == "varlen_B3_old" else ""
        rowsM.append(f'<tr{cls}><td>{html.escape(label).replace("  + ", "&nbsp;&nbsp;+ ")}</td><td class=num>{g}</td><td class=num>{job}</td>'
                     f'<td class=num>{v["tok_s_gpu"] / 1e3:.1f}{"" if cls else dd(v["tok_s_gpu"] / 1e3, mref["tok_s_gpu"] / 1e3)}</td>'
                     f'<td class=num>{v["mfu"] * 100:.1f}{"" if cls else dd(v["mfu"] * 100, mref["mfu"] * 100)}</td><td class=num>{v["mem_gb"]:.0f}</td></tr>')
    m8 = M.get("2656156/fa4_B3_8gpu"); m1 = M.get("2656156/fa4_B3")
    tokens_per_node_h = best8["tok_s_gpu"] * 8 * 3600

    # Table 1: summary, compression ratio of the base model vs the round 2 and round 3 pilots on the key evaluation sets
    rows0, r2 = "", b.get("r2_pilot")
    if pil and len(pil["evals"]) > 1:
        e0, e1 = pil["evals"][0], pil["evals"][-1]
        f2 = r2["evals"][-1] if r2 and len(r2["evals"]) > 1 else None
        z2 = r2["evals"][0] if f2 else None  # the round 2 pilot's own step 0 (its validation splits differ slightly after deduplication)
        def r0(label, what, k0, k2, k1, k20=None):
            k20 = k20 or k0
            c2 = (f'<td class=num>{k2:.2f}{dd(k2, k20, "{:+.2f}")}</td><td class=num>{k2 / k20 - 1:+.1%}</td>' if k2 else '<td></td><td></td>')
            return (f'<tr><td>{label}</td><td class=note>{what}</td><td class=num>{k0:.2f}</td>{c2}<td class=num>{k1:.2f}{dd(k1, k0, "{:+.2f}")}</td>'
                    f'<td class=num>{k1 / k0 - 1:+.1%}</td></tr>')
        mr = lambda e, ks: sum(8 / e[k] for k in ks) / len(ks) if e and all(k in e for k in ks) else None
        agent = [k for k in ("bench_swe_chat", "bench_swe_chat_long", "bench_pairlogs", "bench_pairlogs_long") if k in e0]
        what = {"bench_swe_chat": ("SWE-chat samples", "40 real Claude Code / Codex sessions"),
                "bench_swe_chat_long": ("SWE-chat long", "4 sessions of 1-3 MB, much of it base64"),
                "bench_pairlogs": ("PairLogs samples", "40 real coding-agent sessions (source not in training)"),
                "bench_pairlogs_long": ("PairLogsLong", "4 long sessions (source not in training)")}
        for k in agent:
            rows0 += r0(f"report 01: {what[k][0]}", what[k][1], 8 / e0[k], mr(f2, [k]), 8 / e1[k])
        rows0 += r0("<b>mean, report 01 agent logs</b>", f"mean ratio of the {len(agent)} sets above", mr(e0, agent), mr(f2, agent), mr(e1, agent)).replace("<tr>", "<tr class=mean>")
        v_old = [k for k in e0 if k.startswith("val_") and f2 and k in f2]
        v_new = [k for k in e0 if k.startswith("val_") and k[4:] in C.SOURCES and k not in v_old]
        rows0 += r0("<b>mean, validation: round 2 sources</b>", f"held-out 0.5% split of each of the {len(v_old)} round 2 sources with one", mr(e0, v_old), mr(f2, v_old), mr(e1, v_old), mr(z2, v_old)).replace("<tr>", "<tr class=mean>")
        if v_new:
            rows0 += r0("<b>mean, validation: round 3 sources</b>", f"the same for the {len(v_new)} round 3 sources with a validation split (not in the round 2 pilot)", mr(e0, v_new), None, mr(e1, v_new)).replace("<tr>", "<tr class=mean>")
        if "val_fineweb_edu" in e0:
            rows0 += r0("validation: FineWeb-Edu", "held-out web pages (general text; not in the round 2 pilot)", 8 / e0["val_fineweb_edu"], None, 8 / e1["val_fineweb_edu"])
        rows0 += r0("report 01: Loghub", "4 system logs (not agent logs)", 8 / e0["bench_loghub"], mr(f2, ["bench_loghub"]), 8 / e1["bench_loghub"])
        rows0 += r0("report 01: enwik8", "8 x 100 KB of Wikipedia (not agent logs)", 8 / e0["bench_enwik8"], mr(f2, ["bench_enwik8"]), 8 / e1["bench_enwik8"])
    # Table 11: pilot fine-tune, bits per byte at step 0 and at the last eval
    rows7, pil_txt, pil_sum, pil_ana = [], "", "", ""
    if pil and len(pil["evals"]) > 1:
        e0, e1 = pil["evals"][0], pil["evals"][-1]
        names = {"bench_swe_chat": "SWE-chat samples", "bench_pairlogs": "PairLogs samples", "bench_pairlogs_long": "PairLogsLong",
                 "bench_swe_chat_long": "SWE-chat long", "bench_loghub": "Loghub (4 logs)", "bench_enwik8": "enwik8 (8 x 100 KB)"}
        keys = [k for k in names if k in e0] + sorted(k for k in e0 if k.startswith("val_"))
        for k in keys:
            lab = f"report 01: {names[k]}" if k in names else f"val: {k[4:]}"
            rows7.append(f'<tr><td>{lab}</td><td class=num>{e0[k]:.4f}</td><td class=num>{e1[k]:.4f}{dd(e1[k], e0[k], "{:+.4f}")}</td>'
                         f'<td class=num>{8 / e0[k]:.2f}</td><td class=num>{8 / e1[k]:.2f}{dd(8 / e1[k], 8 / e0[k], "{:+.2f}")}</td>'
                         f'<td class=num>{(e0[k] / e1[k] - 1):+.1%}</td></tr>')
        agent = ["bench_swe_chat", "bench_pairlogs", "bench_pairlogs_long", "bench_swe_chat_long"]
        gain = {k: e0[k] / e1[k] - 1 for k in keys}
        vals = [k for k in keys if k.startswith("val_")]
        import statistics
        r2e = b.get("r2_pilot", {}).get("evals", [])
        g2 = {k: r2e[0][k] / r2e[-1][k] - 1 for k in r2e[0] if k in r2e[-1] and k != "step" and isinstance(r2e[0][k], float)} if len(r2e) > 1 else {}
        ag2 = sum(8 / r2e[-1][k] for k in agent) / sum(8 / r2e[0][k] for k in agent) - 1 if g2 else None
        gen = pil["data"]["tokens_per_source"].get("fineweb_edu", 0) / pil["data"]["train_tokens"]
        pil_sum = (f" A round 3 pilot LoRA fine-tune ({pil['data']['train_tokens'] / 1e9:.2f}B tokens, {gen:.0%} of them FineWeb-Edu general text, {pil['elapsed_s'] / 3600:.1f} node-hours{'' if pil['done'] else ', in progress at step ' + str(e1['step'])})"
                   f" raises the mean compression ratio of the four report 01 agent-log sets from {sum(8 / e0[k] for k in agent) / len(agent):.2f} to {sum(8 / e1[k] for k in agent) / len(agent):.2f}"
                   f" ({sum(8 / e1[k] for k in agent) / sum(8 / e0[k] for k in agent) - 1:+.1%}; per set {min(gain[k] for k in agent):+.1%} to {max(gain[k] for k in agent):+.1%}"
                   + (f"; round 2 pilot on agent logs only: {ag2:+.1%}" if ag2 is not None else "") + f") and the median ratio over held-out validation sources by {statistics.median(gain[k] for k in vals if k != 'val_fineweb_edu'):+.0%}."
                   f" On the two sets that are not agent logs the ratio changes by {gain['bench_loghub']:+.1%} (Loghub) and {gain['bench_enwik8']:+.1%} (enwik8)"
                   + (f", against {g2['bench_loghub']:+.1%} and {g2['bench_enwik8']:+.1%} for the round 2 pilot without general text" if g2 else "") + " (<a href=\"#tab-1\">Table 1</a>)."
                   + (f" An earlier pilot (job {PREV_PILOT}), trained with PairLogs and a looser overlap filter, gained {b['prev_pilot']['bench_swe_chat']:+.0%} on the SWE-chat samples and {b['prev_pilot']['bench_pairlogs']:+.0%} on the PairLogs samples (round 2: {g2.get('bench_swe_chat', 0):+.0%} and {g2.get('bench_pairlogs', 0):+.0%}), so part of that gain came from overlap with the evaluation data."
                      if b.get("prev_pilot") and g2 else ""))
        top = sorted(vals, key=lambda k: -gain[k])
        ep = pil["evals"][-2]
        late = statistics.mean(ep[k] / e1[k] - 1 for k in agent)
        e1k = next(e for e in pil["evals"] if e["step"] >= 1000)
        early = statistics.mean((e0[k] / e1k[k] - 1) / (e0[k] / e1[k] - 1) for k in agent if e0[k] / e1[k] - 1 > 0.05)
        hi = [k for k in keys if e1[k] > 1.5]
        b64s = b.get("base64_share", {})
        nm = lambda k: k.replace("bench_", "Report 01 ").replace("val_", "val ")
        hi_b64 = [k for k in hi if b64s.get(k, 0) > 0.1]
        hi_oth = [k for k in hi if k not in hi_b64]
        hi_txt = (" and ".join(f"{nm(k)} ({b64s[k]:.0%} of characters in base64 runs of 200+ characters)" for k in hi_b64)
                  + (" stays" if len(hi_b64) == 1 else " stay") + " above 1.5 bits per byte before and after: base64 is close to incompressible for a text model"
                  " (6 bits per character at best), so ilogs could detect such runs and store them with a plain base64 decoder plus a byte coder instead."
                  if hi_b64 else "")
        if hi_oth:
            hi_txt += f" {', '.join(nm(k) for k in hi_oth)} also stay above 1.5 bits per byte."
        topa = [k for k in top if k[4:] in C.SOURCES]
        g2a = b.get("r2_pilot", {}).get("evals", [])
        gen_txt = ""
        if len(g2a) > 1 and "val_fineweb_edu" in gain:
            q = {k: g2a[0][k] / g2a[-1][k] - 1 for k in ("bench_loghub", "bench_enwik8")}
            gen_txt = (f" With FineWeb-Edu at {gen:.0%} of the tokens, the drop on Loghub and enwik8 is about half that of the round 2 pilot ({q['bench_loghub']:+.1%}, {q['bench_enwik8']:+.1%}),"
                       f" the FineWeb-Edu validation split itself stays at {gain['val_fineweb_edu']:+.1%}, and the agent-log gains are not reduced.")
        pil_ana = (f"<li><b>The pilot fine-tune helps most where the base model knew the format least.</b> The largest gains are on "
                   f"{', '.join(f'{k[4:]} ({gain[k]:+.0%})' for k in topa[:3])}, structured agent logs with repeated templates; the smallest on "
                   f"{', '.join(f'{k[4:]} ({gain[k]:+.0%})' for k in topa[-3:])}. The report 01 agent-log benchmarks gain "
                   f"{min(gain[k] for k in agent):.0%} to {max(gain[k] for k in agent):.0%} in ratio; on average {early:.0%} of their final gain was reached by step {e1k['step']:,}, "
                   f"and the last {e1['step'] - ep['step']:,} steps (learning rate decayed to 10%) changed them by {late:+.1%}. Whether more data helps needs a longer run "
                   f"with a fresh schedule. Loghub and enwik8 are not agent logs and get worse "
                   f"({gain['bench_loghub']:+.1%}, {gain['bench_enwik8']:+.1%}).{gen_txt} {hi_txt} (<a href=\"#tab-11\">Table 11</a>)</li>")
        pil_txt = f"""<h3 id=sec-4-2>4.2 Pilot fine-tune</h3>
<p>Job {PILOT_JOB} (<code>reports/slurm_scripts/il02_ft_pilot.sbatch</code>): one pass over {pil['data']['train_tokens'] / 1e9:.2f}B tokens from
{len(pil['data']['sources']) - ('fineweb_edu' in pil['data']['sources'])} agent-log sources, each capped at 150M tokens (whole sessions, seeded), plus
{pil['data']['tokens_per_source'].get('fineweb_edu', 0) / 1e9:.2f}B tokens of FineWeb-Edu ({pil['data']['tokens_per_source'].get('fineweb_edu', 0) / pil['data']['train_tokens']:.0%} of the mix; <a href="#sec-3-6">Sec. 3.6</a>), {pil['data']['steps']:,} steps of {pil['data']['tokens_per_step']:,} token slots
(row fill {pil['data']['fill']:.1%}), rank 64, lr 2e-4 with 200 warmup steps and cosine decay to 10%. It ran at {pil['tok_s_gpu'] / 1e3:.1f}K tokens/s per GPU
({pil['mfu']:.1%} MFU). Evaluation every 1,000 steps on 2M held-out tokens per source (the 0.5% validation split, never trained on) and on the report 01
benchmark files, which <a href="#sec-3-5">Sec. 3.5</a> keeps out of the training data. Bits per byte here is the model's cross-entropy over the UTF-8 bytes,
coded in 8,192-token segments as ilogs's coder does, so ratio = 8 / bits per byte is the compression ratio ilogs's arithmetic coder would reach up to
its small overhead.</p>
<div class="wide scroll"><table id=tab-11><caption><b>Table 11.</b> Pilot fine-tune: bits per byte and compression ratio before training (step 0) and after step {e1['step']:,}, for the report 01 benchmark files and each source's validation split. Diffs against step 0 in parentheses (blue = higher; for bits per byte lower is better); the last column is the relative change of the ratio.</caption>
<tr><th>evaluation data</th><th>bits/byte step 0</th><th>bits/byte step {e1['step']:,}</th><th>ratio step 0</th><th>ratio step {e1['step']:,}</th><th>ratio change</th></tr>{''.join(rows7)}</table></div>"""

    # Table 7: overlap with the report 01 evaluation data, per eval set
    ov = json.loads(OVERLAP.read_text())
    sets = {}
    for f, v in ov["eval_files"].items():
        sets.setdefault(v["set"], []).append(v)
    flag_by_set = {}
    for x in ov["flagged"]:
        for f, _ in x["eval"]:
            k = next(v["set"] for g, v in ov["eval_files"].items() if Path(g).name == f)
            flag_by_set.setdefault(k, set()).add(x["sha1"])
    rows6, max_left = [], 0.0
    order6 = ["swe_chat", "swe_chat (sessions)", "swe_chat_long", "pairlogs", "pairlogs (sessions)", "pairlogs_long", "loghub", "enwik8", "enwik8_long"]
    for k in sorted(sets, key=lambda k: order6.index(k) if k in order6 else 99):
        vs = sets[k]
        max_left = max(max_left, sum(v["rare_found_after"] for v in vs) / max(1, sum(v["fingerprints"] - v["boilerplate"] for v in vs)))
        nb = sum(v["fingerprints"] - v["boilerplate"] for v in vs)
        rows6.append(f'<tr><td>{html.escape(k)}</td><td class=num>{len(vs)}</td><td class=num>{sum(v["fingerprints"] for v in vs):,}</td>'
                     f'<td class=num>{sum(v["boilerplate"] for v in vs) / max(1, sum(v["fingerprints"] for v in vs)):.0%}</td>'
                     f'<td class=num>{sum(v["rare_found"] for v in vs) / max(1, nb):.1%}</td><td class=num>{len(flag_by_set.get(k, ())):,}</td>'
                     f'<td class=num>{sum(v["rare_found_after"] for v in vs) / max(1, nb):.1%}</td></tr>')
    n_flag, gb_flag = len(ov["exclude_sha1"]), sum(x["nbytes"] for x in ov["flagged"]) / 1e9
    exact = sum(1 for x in ov["flagged"] for f, h in x["eval"]
                if h >= 0.9 * next(v["fingerprints"] - v["boilerplate"] for g, v in ov["eval_files"].items() if Path(g).name == f))
    P = ov["params"]
    G = b.get("general", {"rows_raw": 1, "rows_kept": 1, "tokens": 0})
    G_ov = sum(1 for x in ov["flagged"] if x["source"] == "fineweb_edu")

    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Fine-tuning Qwen for log compression</title><link rel=stylesheet href="theme.css">
<style>.wide{{overflow-x:auto}} .dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.note{{color:var(--text-3);font-size:.72rem;max-width:16em}} td.num{{text-align:right;white-space:nowrap}} .sub{{font-size:.75rem;color:var(--text-3)}}
.scroll{{max-height:34em;overflow:auto}} .scroll th{{position:sticky;top:0;background:var(--bg,#fff)}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>02. Fine-tuning Qwen for log compression: agent-log training data and a LoRA pipeline</h1>
<p class=box><b>Summary.</b> We searched Hugging Face, GitHub and the web for long, raw AI-agent logs and downloaded {len(per)} sources
({tot["raw_gb"]:.0f} GB raw; 14 of them from a third search in round 3, plus FineWeb-Edu general text, <a href="#sec-3-6">Sec. 3.6</a>) to <code>/data20/chandan.singh/data/agent_logs</code>. After converting each session to one document, removing
{tot["dup_sessions"]:,} exact duplicates, {tot["secret_sessions"]:,} sessions with credential patterns and {tot["eval_overlap_sessions"]:,} sessions that overlap the report 01 evaluation data, the corpus has {tot["sessions"]:,} sessions,
{tot["bytes"] / 1e9:.0f} GB of text and {tot["tokens"] / 1e9:.1f}B Qwen3 tokens; {long_share:.0%} of its bytes are in sessions of 100 KB or more.
A licence audit keeps only text that allows commercial use: {lic_drop:,} copyleft, non-commercial or unlicensed sessions and one whole source were removed (<a href="#tab-3">Table 3</a>).
A trace audit confirms tool calls in the sampled sessions of {sum(1 for r in qual if trace.get(r["source"], {}).get("tool_call_share", 0) >= 0.5)} of {len(qual)} sources and drops {n_na:,} sessions without tool use; {n_top} sources with frontier models in shipped agent harnesses rank highest and hold {top_tok / tot["tokens"]:.0%} of the tokens (<a href="#tab-4">Table 4</a>).
Lossless JSON minification removes {1 - tot["bytes"] / tot["bytes_raw"]:.1%} of the bytes.
Swarm logs make up {swarm_tok / 1e9:.1f}B tokens ({swarm_tok / tot["tokens"]:.0%}) from {len(swarm_src)} sources, and real user sessions
{real_tok / 1e9:.1f}B ({real_tok / tot["tokens"]:.0%}). The P vs NP and GTA port swarms published no agent logs. A LoRA fine-tune of
Qwen3-0.6B-Base on this corpus runs at {m8["tok_s_gpu"] / 1e3:.1f}K tokens/s per H100 on 8 GPUs ({m8["mfu"]:.1%} MFU;
{m1["mfu"]:.1%} on 1 GPU) after a second round of profiling and kernel work (FlashAttention 4, LoRA adds in matmul epilogues, a fused
cross-entropy, one all-reduce per step; <a href="#tab-9">Table 9</a>), {m8["tok_s_gpu"] / best8["tok_s_gpu"] - 1:.0%} faster per GPU than round 1 on 8 GPUs, and matches transformers'
Qwen3 to {ck["nll_rel_diff_varlen"]:.3%} in NLL. All {len([1 for v in sets.get("pairlogs_long", []) + sets.get("swe_chat_long", [])])} long evaluation sessions of report 01 were in the raw corpus verbatim; after the
exclusion, {"no rare 32-token window of any evaluation file remains in a kept session" if max_left == 0 else f"at most {max_left:.1%} of any evaluation set's rare 32-token windows remain in the corpus"}, and PairLogs is not a training source (<a href="#tab-7">Table 7</a>).{pil_sum} Generated {now} ET.</p>
{f"""<div class=wide><table id=tab-1><caption><b>Table 1.</b> Compression ratio (original bytes / coded bytes, from the model's bits per byte) of Qwen3-0.6B-Base before and after LoRA fine-tuning. Round 2 pilot: the 26 agent-log sources of round 2 ({r2['data']['train_tokens'] / 1e9 if r2 else 0:.2f}B tokens). Round 3 pilot: {len([x for x in pil['data']['sources'] if x in C.SOURCES])} agent-log sources plus FineWeb-Edu general text at {pil['data']['tokens_per_source'].get('fineweb_edu', 0) / pil['data']['train_tokens']:.0%} of the {pil['data']['train_tokens'] / 1e9:.2f}B training tokens (<a href="#sec-3-6">Sec. 3.6</a>, <a href="#sec-4-2">Sec. 4.2</a>; full breakdown in <a href="#tab-11">Table 11</a>). No training or validation document shares any rare text window with a report 01 evaluation file, and PairLogs is not a training source (<a href="#sec-3-5">Sec. 3.5</a>). Diffs and changes are against the base model, evaluated at each run's step 0 (blue = higher ratio, better); the base column is the round 3 run's step 0.</caption>
<tr><th>evaluation data</th><th>what</th><th>Qwen3-0.6B-Base</th><th>round 2 pilot</th><th>change</th><th>round 3 pilot</th><th>change</th></tr>{rows0}</table></div>""" if rows0 else ""}
<ul class=lead>
<li><b>Goal</b>: data to fine-tune the small coder model of ilogs on AI agent logs, ideally long sessions and logs from agent swarms, and a fast training pipeline for it.</li>
<li><b>Data</b>: {len(real_src)} sources of real user sessions (Claude Code, Codex, Copilot cloud agent and others), {len(swarm_src)} swarm sources (up to 1,000 agents), long benchmark runs, deep-research agents, tool use, coding benchmarks and observability spans (<a href="#tab-2">Table 2</a>). Round 3 added 14 sources: frontier models on terminal tasks in Claude Code, Codex and Antigravity (terminal_trials), real Codex Desktop and DataClaw sessions, OpenClaw and multi-harness benchmark runs, a two-agent collusion study, GPU kernel runs and computer use. FineWeb-Edu general text makes up 20% of the round 3 pilot's training tokens (<a href="#sec-3-6">Sec. 3.6</a>). Sources found but not downloaded are in <a href="#tab-6">Table 6</a>.</li>
<li><b>Swarms</b>: the largest public swarm logs are a 1,000-agent DeepSeek swarm (pybot) and forums of up to 100 Claude Code / Codex agents. A second search added 7 swarm sources: Claude Code agent teams (tidyup_tango) and a Claude Code workflow (worldcup_claude), both with frontier models, OpenClaw agent societies (moltbook), DeepSeek Harness agent teams (widesearch_swarm), a sealed multi-agent world (sealed_swarm), multi-agent framework traces (mast) and Werewolf games (societysim). Most named swarm projects published code, not logs (<a href="#tab-5">Table 5</a>).</li>
<li><b>Pipeline</b>: packed [EOS] + 8,192-token segments (what the coder codes), LoRA on all linears, torch.compile, cuDNN varlen attention, fused cross-entropy; parity and throughput in <a href="#sec-4">Sec. 4</a>.</li>
<li><b>Layout</b>: <a href="#sec-1">Sec. 1</a> background, <a href="#sec-2">Sec. 2</a> search and processing, <a href="#sec-3">Sec. 3</a> the corpus, its licence and trace audits, its overlap with the evaluation data and the general text, <a href="#sec-4">Sec. 4</a> the fine-tuning pipeline and a pilot run, <a href="#sec-5">Sec. 5</a> analysis, <a href="#sec-6">Sec. 6</a> next steps.</li>
</ul>

<h2 id=sec-1>1. Background</h2>
<p>ilogs codes a text with a small language model and an arithmetic coder, so the compressed size is the model's cross-entropy on the text.
Qwen3-0.6B-Base was trained on general web text, while ilogs is meant for agent logs: JSON lines with prompts, reasoning, tool calls and long tool
outputs. Fine-tuning on such logs should lower the bits per byte and raise the compression ratio. This report collects the training data and builds
the training pipeline, and runs a first fine-tune (<a href="#sec-4-2">Sec. 4.2</a>).</p>

<h2 id=sec-2>2. Search and processing</h2>
<ul>
<li><b>Search</b> (2026-12-05): Hugging Face API sweeps (about 85 keywords, 45 organisations, the 1,064 repos with the <code>agent-traces</code> tag, swarm and multi-agent tags), two rounds of web and GitHub searches for swarm projects, and a search for non-coding agents (deep research, browsing, games). Parallel search agents sampled rows of each candidate to measure length and to check that tool outputs are present.</li>
<li><b>Selection</b>: raw multi-turn logs with tool outputs, long sessions first, licences that allow training (CC-BY, MIT, Apache, ODC-By), real users and swarms preferred over synthetic rollouts, and a 100 GB download budget (the ilogs rule; the user later approved going over it for the full swarm runs, so the total is {tot["raw_gb"]:.0f} GB). Datasets whose authors ask to stay out of training corpora (canary strings) were left out.</li>
<li><b>Conversion</b> (<code>data/agent_logs/build.py</code>): one document per session. Native log files (Claude Code, Codex, pi and CLI stdout) are kept byte for byte. A dataset row holding one trajectory becomes one JSON line for the row's other fields, then one JSON line per message, span or turn. PairLogs uses the stored-chat JSONL of report 01. agentlogs becomes one JSON line per raw API event. The 40 sample sessions and 8 long sessions of report 01 are excluded by id, and every session overlapping a report 01 evaluation file is dropped (<a href="#sec-3-5">Sec. 3.5</a>).</li>
<li><b>Tokens and filters</b> (<code>ilogs/finetune/prepare.py</code>, <code>data/agent_logs/profile.py</code>): the Qwen3 tokenizer without special tokens, as the coder encodes text. Exact duplicates (SHA-1 of the text) are dropped across sources, keeping the copy in the source listed first (real sessions first). Sessions with a credential pattern (API keys, tokens, private keys) are dropped. 0.5% of sessions (by hash) form the validation split.</li>
<li><b>Licence filter</b> (<code>data/agent_logs/licenses.py</code>): only text that allows commercial use without copyleft (<a href="#sec-3-1">Sec. 3.1</a>).</li>
<li><b>Trace filter</b>: sessions with no tool call and no tool output are dropped, except in three multi-agent sources without a tool protocol (<a href="#sec-3-2">Sec. 3.2</a>).</li>
<li><b>Minification</b> (<code>data/agent_logs/minify.py</code>, applied in <code>prepare.py</code>): every line that parses as JSON, and every document that is one JSON value, loses the whitespace outside its string literals; strings, numbers, escapes and key order stay byte for byte, so the parsed values are identical and no information is lost. Other text is unchanged. This removes {1 - tot["bytes"] / tot["bytes_raw"]:.1%} of the bytes overall (<a href="#tab-2">Table 2</a>). Report 01's benchmark files are not minified, so the evaluation data stays as published.</li>
</ul>

<h2 id=sec-3>3. The corpus</h2>
<div class="wide scroll"><table id=tab-2><caption><b>Table 2.</b> Downloaded sources, grouped by kind. Raw GB is the download on disk; sessions, text GB and tokens (Qwen3, billions) are after the licence filter (<a href="#sec-3-1">Sec. 3.1</a>), minification, and removing exact duplicates, credential-flagged sessions, sessions overlapping the report 01 evaluation data (<a href="#sec-3-5">Sec. 3.5</a>) and sessions without tool calls or tool outputs (<a href="#sec-3-2">Sec. 3.2</a>); counts of the removed sessions are in the last four columns. Minify saving: bytes removed by lossless JSON minification. Median and p90 are session sizes in UTF-8 bytes; "&ge; 100 KB" is the share of the source's bytes in sessions of at least 100 KB. Source names link to the dataset pages; what was taken from each source is in the notes below.</caption>
<tr><th>source</th><th>kind</th><th>agents / models</th><th>licence</th><th>raw GB</th><th>sessions</th><th>text GB</th><th>tokens (B)</th><th>median</th><th>p90</th><th>&ge; 100 KB</th><th>minify saving</th><th>dups</th><th>credentials</th><th>eval overlap</th><th>no tool use</th></tr>
{''.join(rows1)}</table></div>
<details><summary>Table 2 notes: what was taken from each source</summary><ul>{notes1}</ul></details>

<figure id=fig-1><figcaption><b>Fig. 1.</b> Session sizes per source (after filtering), sorted by median. Bar: 10th to 90th percentile; tick: median; dot: largest session. Log scale; hover a row for its numbers.</figcaption>
{fig_lengths(per)}</figure>

<h3 id=sec-3-1>3.1 Licence audit</h3>
<p>Every source must allow commercial use without copyleft: MIT, Apache, BSD, ISC, CC0, CC-BY and ODC-By pass; GPL, AGPL, LGPL, MPL,
CC-BY-SA, non-commercial (PolyForm-NC, Elastic, FSL), custom terms, "other" with no stated grant and no licence fail. The licence of each Hugging Face
source was read from its card, licence files and gating terms (<code>data/agent_logs/audit_licenses.py</code>), of each GitHub source from the repository,
and of moltbook from each of its {len(lraw.get("moltbook", {}).get("repos", {})) or 30} repositories. Two sources were removed whole: Exgentic traces (no licence) and swarmeval (not agent traces, <a href="#sec-3-2">Sec. 3.2</a>); PairLogs was removed for overlap with the evaluation data (<a href="#sec-3-5">Sec. 3.5</a>).
Two sources mix licences per session and are filtered by their own metadata (<code>data/agent_logs/licenses.py</code>, applied in <code>build.py</code>):
SWE-chat sessions keep the licence of the repository they worked on, and pi_sessions copies sessions from {len([1 for v in lic["pi_sessions"]["metadata"]])} kinds of upstream licence.
This drops {lic_drop:,} sessions (<a href="#tab-3">Table 3</a>). Model providers' terms of service can restrict training on their outputs; they are not licences of the data and are not checked here.</p>
<div class="wide scroll"><table id=tab-3><caption><b>Table 3.</b> Licence audit per source. Catalog licence: what the dataset page states; tag: the Hugging Face licence tag (GitHub: the repository's licence). Sessions: converted sessions kept after the licence filter (before deduplication); dropped: sessions removed for their licence, with the licences found in the source's metadata (counts over all metadata rows, including sessions that build.py skips for other reasons).</caption>
<tr><th>source</th><th>catalog licence</th><th>tag</th><th>verdict</th><th>sessions</th><th>dropped</th><th>dropped licences</th></tr>{''.join(rowsL)}</table></div>

<h3 id=sec-3-2>3.2 Trace audit and quality ranking</h3>
<p><code>data/agent_logs/audit_traces.py</code> reads 60 seeded sessions per source and counts tool calls, tool outputs and turns with patterns for each log
format (JSON tool_use / function_call / toolCall fields, harmony recipients, OpenClaw gateway lines, markdown tool calls), and reads the model names in the
sessions' metadata. A session counts as agentic with a tool call, a tool output and at least 4 turns. For training, a session without any tool call or
tool output is dropped ({n_na:,} sessions; <a href="#tab-2">Table 2</a>, last column), except in mast, societysim and rh_swarm, whose agents act through messages, game moves and
unit-tested answers rather than a tool protocol. The quality score (<code>data/agent_logs/rank_quality.py</code>) is the share of frontier models
(Claude Sonnet / Opus / Fable 4+, GPT-5+ without mini / nano / oss, o3 / o4, Gemini 2.5 / 3 Pro) plus the harness tier / 3, where tier 3 is a shipped agent
product recording its native log, 2 a research scaffold with tools, and 1 a simulated world without a tool protocol; a frontier model in a product scores 2.
{n_top} sources score 1.5 or more and hold {top_tok / 1e9:.1f}B tokens ({top_tok / tot["tokens"]:.0%} of the corpus; <a href="#tab-4">Table 4</a>).</p>
<div class="wide scroll"><table id=tab-4><caption><b>Table 4.</b> Sources ranked by quality score = frontier share + harness tier / 3. Frontier: share of sampled sessions naming a frontier model, among those that name a model (* from the dataset card or the run configuration when the logs do not name one). Tool calls: share of sampled sessions with a tool call; agentic: with a tool call, a tool output and 4+ turns. Tokens: after all filters (<a href="#tab-2">Table 2</a>).</caption>
<tr><th>#</th><th>source</th><th>kind</th><th>harness tier</th><th>harness</th><th>frontier</th><th>top models</th><th>tool calls</th><th>agentic</th><th>tokens (B)</th><th>score</th></tr>{''.join(rowsQ)}</table></div>

<h3 id=sec-3-3>3.3 Swarm data</h3>
<div class=wide><table id=tab-5><caption><b>Table 5.</b> Agent swarm projects and what each published (searched 2026-12-05). Rows marked "taken" are in the corpus; AI Village needs written permission for training, and the last three published logs that cannot be used.</caption>
<tr><th>project</th><th>what is public</th></tr>{rows2}</table></div>

<h3 id=sec-3-4>3.4 Found but not downloaded</h3>
<div class="wide scroll"><table id=tab-6><caption><b>Table 6.</b> Candidates found but not downloaded, with size, licence and the reason. Most were left out for the 100 GB budget; the first is the remaining part of a source in <a href="#tab-2">Table 2</a>.</caption>
<tr><th>dataset</th><th>size</th><th>licence</th><th>reason</th></tr>{rows3}</table></div>
<details><summary>Excluded on purpose (authors ask to stay out of training corpora, or unlawful material)</summary><ul>{excl}</ul></details>

<h3 id=sec-3-5>3.5 Overlap with the report 01 evaluation data</h3>
<p>No report 01 evaluation text may reach training or validation. PairLogs, a report 01 benchmark source, is removed whole. SWE-chat is also a benchmark
source and stays a training source, so the corpus is checked against every report 01 evaluation file (<code>data/agent_logs/eval_overlap.py</code>). The check works on Qwen3 tokens, so it ignores format: it hashes every {P["window"]}-token window and keeps
1 in {P["sample"]} by hash value, so the same text gives the same fingerprints wherever it occurs. A fingerprint found in more than
{P["boilerplate_sessions"]} corpus sessions is boilerplate (system prompts, tool schemas) and ignored; the others are rare. A corpus session is excluded when
it shares {"any rare fingerprint" if P["min_hits"] <= 1 else f"at least {P['min_hits']} rare fingerprints"} with an evaluation file.
This removes {n_flag:,} sessions ({gb_flag:.1f} GB) before training (<code>ilogs/finetune/data.py</code> and <code>profile.py</code> drop them by SHA-1).
{exact} of them hold at least 90% of an evaluation file's rare fingerprints, that is a copy of it (the report 01 long sessions: the PairLogs and SWE-chat
shards were built before their ids joined the build's exclusion list); the rest are sessions that share snippets with an evaluation file: the same
repositories and files, common code and log lines. After the exclusion, {max_left:.1%} of any evaluation set's rare fingerprints remain in kept sessions
(left after); what is shared with kept sessions is boilerplate found in more than {P["boilerplate_sessions"]} sessions (agent system prompts, tool schemas), which no evaluation file owns.</p>
<div class=wide><table id=tab-7><caption><b>Table 7.</b> Report 01 evaluation files against the corpus, per evaluation set. Fingerprints: sampled 32-token windows of the files; boilerplate: share found in more than {P["boilerplate_sessions"]} corpus sessions. Found before: share of the rare fingerprints present anywhere in the corpus; sessions excluded: corpus sessions flagged for the set; left after: share of rare fingerprints still present in sessions that are kept.</caption>
<tr><th>evaluation set</th><th>files</th><th>fingerprints</th><th>boilerplate</th><th>found before</th><th>sessions excluded</th><th>left after</th></tr>{''.join(rows6)}</table></div>

<h3 id=sec-3-6>3.6 General text</h3>
<p>To keep the coder from losing its general text model, round 3 mixes general text into training at 20% of the tokens. The source is FineWeb-Edu
(<a href="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu">HuggingFaceFW/fineweb-edu</a>, ODC-By 1.0, which allows commercial use): web pages
that a classifier rated as educational, a filtered subset of Common Crawl. 4 of the 14 shards of its 10B-token sample were downloaded
({G["rows_raw"]:,} pages). Wikipedia is a report 01 test set (enwik8), so it is kept out in two steps: <code>build.py</code> drops the
{G["rows_raw"] - G["rows_kept"]:,} pages ({(G["rows_raw"] - G["rows_kept"]) / G["rows_raw"]:.1%}) whose URL is on Wikipedia or one of its mirrors, and the
overlap check of <a href="#sec-3-5">Sec. 3.5</a> runs on the rest without the boilerplate exemption (a sentence quoted from Wikipedia on many web pages
would otherwise count as boilerplate); it drops {G_ov:,} more pages. {G["rows_kept"]:,} pages ({G["tokens"] / 1e9:.2f}B tokens) remain; the pilot samples
{GEN_CAP / 1e9:.2f}B tokens of them, 0.25 times its agent-log tokens. FineWeb-Edu is not counted in the agent-log tables (<a href="#tab-2">Tables 2</a> to <a href="#tab-5">5</a>).</p>

<h2 id=sec-4>4. Fine-tuning pipeline</h2>
<ul>
<li><b>Training unit</b>: [EOS] + one coder segment (a session's tokens cut every 8,192 tokens from its start), exactly what <code>ilogs/vllm_coder.py</code> codes: the EOS token is the only context and positions start at 0. Units are packed into rows of 16,512 tokens (two full units fit); positions restart and attention is masked per unit, so a packed row trains the coder's own conditionals. Every segment token is a target.</li>
<li><b>Model</b> (<code>ilogs/finetune/qwen3.py</code>): Qwen3-0.6B-Base re-implemented in 200 lines, frozen bf16 weights, LoRA (rank 64, &alpha; 64) on q, k, v, o, gate, up and down of all 28 layers (40.4M parameters, fp32 master, fused AdamW). q/k/v and gate/up run as one matmul each, LoRA included (a block-diagonal B keeps one update per projection, so merging is exact). <code>merge_and_save</code> writes a plain HF checkpoint for the vLLM coder.</li>
<li><b>Speed</b> (<code>ilogs/finetune/train.py</code>; round 2 changes in <a href="#sec-4-1">Sec. 4.1</a>): torch.compile of the decoder stack with static shapes, varlen attention over the flattened rows (round 1: torch's cuDNN SM90 flash kernels; round 2: FlashAttention 4), a chunked fused cross-entropy that computes dL/dh in the forward pass and never stores the [tokens, 151,936] logits, one flat all-reduce of the LoRA gradients per step, and a background data thread.</li>
<li><b>Checks</b> (<code>ilogs/finetune/check_model.py</code>, 2 swe_chat sample segments of 3,000 tokens packed in one row): NLL per token {ck["nll_varlen"]:.4f} (varlen) and {ck["nll_flex"]:.4f} (flex) against {ck["nll_hf"]:.4f} for transformers run on each segment alone ({ck["nll_rel_diff_varlen"]:.3%} and {ck["nll_rel_diff_flex"]:.3%}); fused CE gradient within {ck["ce_grad_rel_err"]:.2%} of autograd through full logits; merged checkpoint within {ck["merge_nll_rel_diff"]:.2%} of the LoRA model in NLL.</li>
</ul>
<div class=wide><table id=tab-8><caption><b>Table 8.</b> Training throughput on H100s, 60 steps on 4 corpus sources, rows of 16,512 tokens, mean over steps 21-60 (after compilation). Tokens/s counts real tokens (padding excluded); MFU = model FLOPs / (time &times; 989 TFLOP/s) with model FLOPs = 4 N<sub>linear</sub> + 4 V d + 6 r (in + out) per LoRA linear per token, plus 12 n<sub>heads</sub> d<sub>head</sub> per causal (q, kv) pair per layer. Diffs against the first working version (flex attention, B 2, shaded) in parentheses (blue higher). B = rows per GPU per step. The first varlen sweep crashed (backward buffer of 259 GiB, fixed by tight cu_seqlens); the FA4 flag routes nothing to FA4, since torch's varlen call keeps dispatching to cuDNN.</caption>
<tr><th>variant</th><th>attention</th><th>B</th><th>GPUs</th><th>rank</th><th>compile</th><th>K tokens/s per GPU</th><th>MFU %</th><th>memory GB</th></tr>
{''.join(rows4)}</table></div>
<h3 id=sec-4-1>4.1 Raising MFU</h3>
<p>Each change was profiled (<code>train.py --profile</code>, CUDA time per kernel family) and the next change aimed at the largest family
(<a href="#tab-10">Table 10</a>), with all variants of a round run side by side on one node (<code>reports/slurm_scripts/il02_ft_mfu.sbatch</code>,
<a href="#tab-9">Table 9</a>). Kernel choices were timed alone first (<code>ilogs/finetune/bench_attn.py</code>, <code>bench_ce.py</code>) and checked
against transformers and against each other (<code>check_model.py</code>).</p>
<ul>
<li><b>Attention</b>: FlashAttention 4's SM90 kernels (flash-attn-4, wrapped as torch custom ops in <code>ilogs/finetune/kernels.py</code> so torch.compile keeps the graph) are 14% faster than cuDNN in the forward and 7% in the backward on the training shapes. NLL matches transformers within 0.05%; LoRA gradients differ from cuDNN's by 3.3%, the same as cuDNN against flex attention (3.2%), so this is the bf16 spread between correct kernels.</li>
<li><b>LoRA adds</b>: the adapter output is added in the base matmul's epilogue (addmm) in the forward and in dL/dx, which removes two elementwise passes over every projection's input and output per layer.</li>
<li><b>RoPE</b>: inductor had fused cos() and sin() into every layer's q / k norm + RoPE kernel, recomputing the tables per head and per layer; computing them once outside the compiled graph made those kernels memory bound again.</li>
<li><b>Gradients</b>: on 8 GPUs, 5% of the step was spent in NCCL waiting for other ranks. The LoRA gradients now live in one flat buffer (no copy kernels, no per-parameter memsets), the token count rides in the same all-reduce, and the loss stays on the GPU until a log step, so the step has no host syncs: the 8-GPU penalty fell from 9.5% to {1 - m8["tok_s_gpu"] / m1["tok_s_gpu"]:.1%}.</li>
<li><b>Cross-entropy</b>: quack's scaled-exp linear cross-entropy (GEMM with a fused log-sum-exp epilogue) is 23% faster than the compiled chunked CE (loss within 4e-7, dL/dh within 0.3%).</li>
<li><b>Rejected</b>: FP8 matmuls for the frozen weights (dL/dx only: slower, the per-row quantization costs more than the matmul saves at hidden size 1,024; forward too: no faster, NLL +0.27% and LoRA gradients 23% off), max-autotune, CUDA graphs, B 2 (no gain) and FA4's V-in-registers backward.</li>
</ul>
<div class=wide><table id=tab-9><caption><b>Table 9.</b> MFU round 2: throughput per GPU over steps 21-40 of 60 (forum_swarm and openresearcher, 300M tokens each, rows of 16,512 tokens, rank 64). Indented rows add one change to the row above. Diffs against the round 1 best (cuDNN varlen, B 3, shaded) in parentheses (blue higher). The pilot (<a href="#sec-4-2">Sec. 4.2</a>) uses the last row's configuration.</caption>
<tr><th>variant</th><th>GPUs</th><th>job</th><th>K tokens/s per GPU</th><th>MFU %</th><th>memory GB</th></tr>{''.join(rowsM)}</table></div>
<div class=wide><table id=tab-10><caption><b>Table 10.</b> Share of CUDA time per kernel family over 3 training steps: round 1 (cuDNN varlen, B 3, 1 GPU; job 2654801) and round 2 (FA4, epilogues, RoPE outside the graph, flat gradients, quack CE, B 3, rank 0 of 8 GPUs; job {MFU_PROFILE[0]}).</caption>
<tr><th>kernel family</th><th>round 1</th><th>round 2</th></tr>{rows5}</table></div>
{pil_txt}

<h2 id=sec-5>5. Analysis</h2>
<ol>
<li><b>Long, raw logs are plentiful; swarm logs are rare.</b> Real coding sessions and long benchmark runs give most of the long documents (<a href="#fig-1">Fig. 1</a>). Public swarm logs exist mainly from research runs (pybot, the autoresearch forums, Claude societies); the large public swarms (P vs NP, the GTA port) kept their transcripts on contributors' machines.</li>
<li><b>Mixture matters more than size.</b> A few sources dominate the tokens (<a href="#tab-2">Table 2</a>). For training, per-source caps (<code>train.py --caps</code>) can balance real sessions, swarms and synthetic rollouts; JSON-heavy sources such as agentlogs repeat structure and may need lower weight, and the quality ranking (<a href="#tab-4">Table 4</a>) suggests giving the frontier, product-harness sources more weight.</li>
<li><b>Attention now bounds the step.</b> After round 2, attention is {prof2.get("attention", 0):.0%} of CUDA time at about 550 TFLOP/s (forward and backward), close to what FA3-class kernels reach on H100 at head dimension 128, and matmuls are {prof2.get("matmul", 0):.0%}; the compiled elementwise share fell from {prof.get("triton (fused elementwise / norm / CE)", 0):.0%} to {prof2.get("triton (fused elementwise / norm / CE)", 0):.0%} (<a href="#tab-10">Table 10</a>). Attention is over half the model FLOPs at 8,192-token segments, so further gains need a faster attention backward. One 8-GPU node trains about {m8["tok_s_gpu"] * 8 * 3600 / 1e9:.1f}B tokens per hour, so one pass over the {tot["tokens"] / 1e9:.0f}B-token corpus would take about {tot["tokens"] / (m8["tok_s_gpu"] * 8 * 3600):.0f} node-hours.</li>
{pil_ana}
<li><b>Caveats.</b> The licence audit trusts the licence each publisher states; the outputs of closed models may also fall under their providers' terms (<a href="#sec-3-1">Sec. 3.1</a>). The trace audit samples 60 sessions per source, so its shares are within about 13 points at 95%. Some sessions in real-user sources contain personal paths and names masked imperfectly by their publishers. Exact deduplication does not catch the same session stored in two formats (for example dataclaw sessions inside PairLogs and in the dataclaw sources).</li>
</ol>

<h2 id=sec-6>6. Next steps</h2>
<ul><li><b>Speed through the next fine-tune</b>: a design written with a Claude Fable 5.2 agent (<code>research/spec_finetune/design.md</code>, with probes and a round simulator) ranks a confidence-based stop rule for speculative unzip (no training, same bytes), local/global attention trained from step 0, and 4,096 log-specific token merges above a learned draft head, whose first probes reached only 36% to 44% top-1. It proposes 6 small experiments (about 2.3 node-hours) before a 15B-token run.</li>

<li><b>Real compression</b>: code the report 01 benchmarks with the pilot's merged checkpoint (<code>/data20/chandan.singh/runs/lp03_ft/pilot_{PILOT_JOB}/merged</code>) in the vLLM coder and check that the measured sizes follow the bits per byte of <a href="#tab-11">Table 11</a>.</li>
<li><b>Longer runs and the mixture</b>: the pilot saw {pil["data"]["train_tokens"] / tot["tokens"]:.0%} of the corpus and flattened by its end at the decayed learning rate; next, 10-20B tokens (5-10 node-hours, needs approval), and caps tuned per source (fewer tokens for the sources the model already codes well, more real sessions and swarms).</li>
<li><b>More data, if wanted</b>: the rest of agentlogs (44 GB), then Open-SWE-Traces or CoderForge for scale; write to AI Digest for permission to use AI Village. (The full forum swarm and pybot runs were downloaded after the user approved going over the 100 GB budget.)</li>
<li><b>Speed</b>: the LoRA rank-64 matmuls run at low efficiency (skinny shapes); folding A into the base weight's matmul ([W; A] in one GEMM) and a fused norm + RoPE kernel are the next candidates; every training run profiles 3 steps (<code>--profile</code>, written to the run's profile.txt) to pick the next change.</li>
</ul>

<details><summary>Computational cost</summary>
<ul>
<li>Downloads ({tot["raw_gb"]:.0f} GB from Hugging Face and GitHub), conversion (<code>build.py</code>, up to 96 processes), the licence and trace audits (minutes) and minification plus tokenization (<code>prepare.py</code>, 80 processes, about 1.5 hours) ran on the login node's CPUs (176 cores), no GPU.</li>
<li>GPU jobs, all at P4: {''.join(f"{j} {n} ({sec / 60:.1f} min, {g} GPUs: {w}); " for j, n, sec, g, w in jobs)}total {node_h:.2f} H100 node-hours.</li>
<li>Training throughput, round 1: {best["tok_s_gpu"]:,.0f} tokens/s on 1 GPU ({best["mfu"]:.1%} MFU), {best8["tok_s_gpu"]:,.0f} tokens/s per GPU on 8 GPUs ({best8["mfu"]:.1%} MFU), {tokens_per_node_h / 1e9:.2f}B tokens per node-hour. Round 2: {m1["tok_s_gpu"]:,.0f} tokens/s on 1 GPU ({m1["mfu"]:.1%} MFU), {m8["tok_s_gpu"]:,.0f} tokens/s per GPU on 8 GPUs ({m8["mfu"]:.1%} MFU), {m8["tok_s_gpu"] * 8 * 3600 / 1e9:.2f}B tokens per node-hour.</li>
</ul></details>

<details><summary>Reproducibility</summary>
<pre>
cd /data/chandan.singh/misc/ilogs     # venv .venv -> /data20/chandan.singh/venvs/ilogs (uv; torch 2.15, transformers, pyarrow; flash-attn-4 4.0.0b42 optional)
export HF_HOME=/data20/chandan.singh/.cache/huggingface    # HF_TOKEN with access to the gated SWE-chat and PairLogs
.venv/bin/python data/agent_logs/download.py --list        # sources and subsets; then download.py NAME ... (raw/ under /data20/chandan.singh/data/agent_logs)
tar --zstd -xf .../raw/subagent_study/subagent_study_v56_supplement.tar.zst -C .../raw/subagent_study/extracted
.venv/bin/python data/agent_logs/audit_licenses.py                  # license_audit_raw.json (HF tags, card lines, GitHub licences)
.venv/bin/python data/agent_logs/build.py SOURCE ... --procs 96      # sessions/&lt;source&gt;/part-*.parquet (licenses.py drops copyleft / non-commercial sessions)
.venv/bin/python data/agent_logs/licenses.py                         # license_audit.json (Table 3), reads the build log for kept / dropped counts
.venv/bin/python data/agent_logs/audit_traces.py --n 60              # trace_audit.json (tool calls, turns, models per source)
.venv/bin/python data/agent_logs/rank_quality.py                     # quality_rank.json (Table 4)
.venv/bin/python -m ilogs.finetune.prepare --procs 80              # minify (minify.py) + tokens/qwen3_min/&lt;source&gt;/part-*.{{bin,docs.npy}}
.venv/bin/python data/agent_logs/eval_overlap.py --procs 64         # data/agent_logs/eval_overlap.json (sessions overlapping report 01 evals)
.venv/bin/python data/agent_logs/profile.py                          # data/agent_logs/stats.json
sbatch reports/slurm_scripts/il02_ft_bench.sbatch                    # round 1: parity check + throughput variants (Table 8); il02_ft_profile.sbatch for Table 10
.venv/bin/python -m ilogs.finetune.bench_attn; .venv/bin/python -m ilogs.finetune.bench_ce      # kernel micro-benchmarks (1 GPU)
sbatch reports/slurm_scripts/il02_ft_mfu.sbatch                      # round 2: check_model (FA4, FP8 parity) + variants side by side (Tables 8, 9)
CAPS='{{"*": 150000000}}' STEPS=0 sbatch reports/slurm_scripts/il02_ft_pilot.sbatch   # round 2 pilot (catalog of 26 sources, no fineweb_edu; R2_PILOT)
CAPS='{{"*": 150000000, "fineweb_edu": 1124012077}}' STEPS=0 sbatch --job-name=il02-ft-pilot-r3 --time=04:30:00 reports/slurm_scripts/il02_ft_pilot.sbatch   # round 3 pilot (Sec. 4.2, Tables 1, 11); fineweb cap = 0.25 x agent tokens; set PILOT_JOB
.venv/bin/python -m ilogs.report_02 --collect                      # this report + reports/index.html
</pre>
<p>Prompt for a coding agent: "In /data/chandan.singh/misc/ilogs, build a fine-tuning corpus of raw AI agent logs for ilogs's coder model.
Search Hugging Face (API keyword, organisation and tag sweeps), GitHub and the web for long multi-turn agent trajectories with tool outputs, especially
logs of agent swarms; prefer real user sessions and permissive licences, skip datasets with training canaries, and stay within 100 GB of downloads.
Download with data/agent_logs/download.py (sources and subsets listed there; metadata in data/agent_logs/catalog.py) to
/data20/chandan.singh/data/agent_logs/raw, convert each session to one document with data/agent_logs/build.py (native files verbatim, rows as JSON
lines, the 48 report 01 benchmark sessions excluded). Keep only text whose licence allows commercial use without copyleft: audit every source's licence
(data/agent_logs/audit_licenses.py) and filter the mixed sources per session by their repository or upstream licence (data/agent_logs/licenses.py).
Check that each source holds agent traces (data/agent_logs/audit_traces.py: tool calls, tool outputs, turns, model names in 60 sampled sessions) and rank
the sources by frontier share + harness tier / 3 (data/agent_logs/rank_quality.py). Minify every JSON line and JSON document losslessly
(data/agent_logs/minify.py: whitespace outside strings only), tokenize with ilogs/finetune/prepare.py (Qwen3 tokenizer, no special tokens), drop sessions
without tool calls or outputs (except mast, societysim, rh_swarm, termgrade and the general text), and
leave PairLogs (a report 01 benchmark source) out entirely and drop every session that shares any rare 32-token window with a report 01 evaluation file (data/agent_logs/eval_overlap.py: sampled window fingerprints, boilerplate found in more than 20 sessions ignored), and compute per-source statistics after exact deduplication and dropping credential-flagged and overlapping sessions with data/agent_logs/profile.py. Then build a LoRA
fine-tuning pipeline for Qwen3-0.6B-Base (ilogs/finetune): [EOS] + 8,192-token segments packed into 16,512-token rows with per-unit positions and
attention, LoRA on all linears, torch.compile, varlen attention, chunked fused cross-entropy, torchrun DDP; check parity against transformers
(check_model.py) and measure tokens/s and MFU for attention, batch, rank and compile variants (reports/slurm_scripts/il02_ft_bench.sbatch).
Then raise MFU in rounds: profile CUDA time per kernel family (train.py --profile), attack the largest family, time kernels alone (bench_attn.py,
bench_ce.py), check parity, and run all variants of a round side by side on one node (reports/slurm_scripts/il02_ft_mfu.sbatch): FlashAttention 4
as torch custom ops, LoRA adds in addmm epilogues, RoPE tables outside the compiled graph, a flat gradient buffer with one all-reduce and no host
syncs, quack's fused linear cross-entropy; FP8 for the frozen weights, max-autotune and CUDA graphs were tried and rejected. Round 3: search again (14 new permissive sources, data/agent_logs/catalog.py) and add FineWeb-Edu (4 shards of sample/10BT, Wikipedia and mirror URLs dropped in build.py, no boilerplate exemption in eval_overlap.py; catalog.GENERAL) at 20% of training tokens (cap 0.25 x agent-log tokens). Run a pilot: one pass over all agent-log sources capped at 150M tokens each plus FineWeb-Edu (reports/slurm_scripts/il02_ft_pilot.sbatch), compared with the round 2 pilot on agent logs only, evaluating bits per byte on each source's validation split and on the report 01 benchmark files. Start the report with a table of the compression ratio of the base model and the pilot on the key evaluation sets (report 01 agent-log sets and their mean, the mean over validation sources, Loghub, enwik8). Render
reports/02_finetune_qwen_log_compression.html with python -m ilogs.report_02 --collect."</p>
</details>
<script>
function openTarget(){{const t=document.getElementById(location.hash.slice(1));if(!t)return;let p=t;while(p){{if(p.tagName==="DETAILS")p.open=true;p=p.parentElement;}}t.scrollIntoView();}}
window.addEventListener("hashchange",openTarget);document.addEventListener("DOMContentLoaded",openTarget);
</script>
</body></html>
"""


def main():
    if "--collect" in sys.argv or not BENCH.exists():
        collect()
    OUT.write_text(render(json.loads(STATS.read_text()), json.loads(BENCH.read_text())))
    print("wrote", OUT)
    subprocess.run([sys.executable, str(ROOT / "reports" / "make_index.py")], check=True)


if __name__ == "__main__":
    main()
