"""Render reports/01b_improvements.html: where GPU unzip and zip time goes after ilogs-gpu-v2, what v2 changed (each change
timed alone), and a ranked list of next speedups brainstormed with a Claude Fable 5.2 agent, with the experiments that test
them. Reads data/benchmarks/results/{v2_where, vllm_step_cost, v2_profile, v2_full, spec_sim}. Then rebuilds
reports/index.html.
  python -m ilogs.report_01b
"""
import glob, json, math, os, re, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "01b_improvements.html")
RES = os.path.join(ROOT, "data", "benchmarks", "results")
R01 = "01_runs.html"
QWEN = '<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>'
KV_TOKEN = 28 * 8 * 128 * 2 * 2  # bytes of KV cache per token: layers x KV heads x head dim x (K, V) x bf16
PART = {"enwik8": "enwik8", "pairlogs": "PairLogsLong"}


def load(*p):
    with open(os.path.join(RES, *p)) as f:
        return json.load(f)


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def cell(new, ref, smaller=True, nd=0):
    x = 100 * (new / ref - 1)
    if abs(x) < 0.5 * 10 ** -nd:
        return '<td class=sub>0%</td>'
    good = x < 0 if smaller else x > 0
    return f'<td class="dd {"pos" if good else "neg"}">{x:+.{nd}f}%</td>'


# ---------------------------------------------------------------- Sec. 1: where the time goes
def where_rows():
    """Profiled runs (ILOGS_PROFILE=1, first 2 inputs, minified): per run, ms per step and its split."""
    out = []
    for f in sorted(glob.glob(os.path.join(RES, "v2_where", "*.json"))):
        r = json.load(open(f))
        p, b = r["profile"], r["batch"]
        st = p["unzip_steps"]
        ms = lambda *ks: 1000 * sum(p.get(k, 0) for k in ks) / st
        spec = bool(r.get("spec"))
        coder = ms("unzip_window", "unzip_search", "unzip_host", "unzip_mask", "spec_draft", "spec_layout", "spec_bounds",
                   "spec_accept", "spec_waves")
        out.append(dict(part=r["part"], seg=r["segment"], tag=r["tag"], spec=spec, segs=b["segments"], tokens=b["tokens"],
                        steps=st, unzip=b["unzip_s"], zip=b["zip_s"], step=1000 * b["unzip_s"] / st, coder=coder,
                        search=ms("unzip_search", "spec_bounds", "spec_waves"), draft=ms("spec_draft", "spec_layout"),
                        host=ms("unzip_window", "unzip_host", "spec_accept"), mask=ms("unzip_mask"),
                        rows=p.get("unzip_rows", 0) / st if not spec else None, gpu_mem=r["gpu_mem"],
                        rounds=(r.get("spec_stats") or {}).get("rounds"), zcdf=p.get("zip_cdf", 0),
                        zlog=p.get("zip_logits", 0), zhost=p.get("zip_host", 0), job=r["slurm_job"], rt=b["roundtrip"]))
    order = {"v1": 0, "v2plain": 1, "v2": 2}
    return sorted(out, key=lambda x: (-x["seg"], x["part"], order.get(x["tag"], 9)))


def step_cost():
    """Plain vLLM decode (no coder), batch-invariant: {(seqs, tokens, kv): result}."""
    out = {}
    for f in glob.glob(os.path.join(RES, "vllm_step_cost", "bi1_*.json")):
        r = json.load(open(f))
        out[(r["seqs"], r["tokens"], r.get("kv_dtype") or "auto")] = r
    return out


def tab_where(n_tab):
    W = where_rows()
    name = {"v1": "ilogs-gpu-v1", "v2plain": "ilogs-gpu-v2", "v2": "ilogs-gpu-v2, <code>spec8</code>"}
    body = []
    for w in W:
        rows = f"{w['rows']:.0f}" if w["rows"] else "&ndash;"
        tpr = f" ({w['tokens'] / w['rounds']:.2f} tokens per round)" if w["rounds"] else ""
        body.append(f"<tr><td>{PART[w['part']]}</td><td>{w['seg']:,}</td><td>{name[w['tag']]}</td><td>{w['segs']:,}</td>"
                    f"<td>{rows}</td><td title='{w['tokens']:,} tokens{tpr}'>{int(w['steps']):,}</td><td>{w['unzip']:.0f} s</td>"
                    f"<td><b>{w['step']:.1f}</b></td><td>{w['coder']:.1f}</td><td>{w['search']:.1f}</td><td>{w['draft']:.1f}</td>"
                    f"<td>{w['host']:.1f}</td><td>{w['mask']:.1f}</td><td>{w['step'] - w['coder']:.1f}</td></tr>")
    jobs = sorted({str(w["job"]) for w in W})
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Where an unzip step&rsquo;s time goes, one H100, '
            f'{QWEN} in FP8, first 2 inputs of each part (minified). ms per step = unzip wall time / vLLM steps; coder = the '
            'coder&rsquo;s own work per step, timed with a GPU sync around each stage (<code>ILOGS_PROFILE=1</code>, so totals '
            'are a little above unprofiled runs), split into CDF bounds and token search, drafting, host range decoding, and '
            'forcing the token; vLLM = the rest (model forward, attention, scheduling). Rows per step: mean active segments '
            '(without drafts). v1 runs use <code>gpu_memory_utilization</code> 0.7, v2 runs 0.92. Hover the steps for token '
            f'counts. Jobs {", ".join(jobs)}.</caption><thead><tr><th>part</th><th>segment</th><th>coder</th><th>segments</th>'
            '<th>rows per step</th><th>steps</th><th>unzip</th><th>ms per step</th><th>coder</th><th>bounds, search</th>'
            '<th>draft</th><th>host</th><th>force</th><th>vLLM</th></tr></thead><tbody>' + "".join(body) + "</tbody></table>")


def tab_step(n_tab):
    S = step_cost()
    keys = [(64, 512, "auto"), (64, 2048, "auto"), (64, 8192, "auto"), (64, 8192, "fp8"), (256, 2048, "auto"),
            (414, 512, "auto")]
    base = S.get((64, 512, "auto"))
    body = []
    for k in keys:
        r = S.get(k)
        if not r:
            continue
        gb = k[0] * k[1] / 2 * KV_TOKEN / (2 if k[2] == "fp8" else 1) / 1e9  # mean KV read per step
        base_gb = 64 * 256 * KV_TOKEN / 1e9
        rate = (f"{(gb - base_gb) / (r['ms_per_step'] - base['ms_per_step']):.1f}"
                if base and k != (64, 512, "auto") and k[2] == "auto" and k[0] == 64 else "&ndash;")
        body.append(f"<tr><td>{k[0]}</td><td>{k[1]:,}</td><td>{'FP8' if k[2] == 'fp8' else 'bf16'}</td>"
                    f"<td><b>{r['ms_per_step']:.2f}</b></td><td>{gb:.1f}</td><td>{rate}</td><td>{r['slurm_job']}</td></tr>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Plain vLLM decoding with no coder '
            '(<code>data/benchmarks/vllm_step_cost.py</code>): greedy decoding of N sequences for T tokens each from a '
            f'2-token prompt, batch-invariant, {QWEN} in FP8, <code>gpu_memory_utilization</code> 0.92 (0.7 for the last row). '
            'ms per step = wall time / T. KV read per step: the mean context (T / 2) &times; N &times; 114.7 KB per token '
            '(28 layers &times; 8 KV heads &times; 128 &times; keys and values &times; 2 bytes; half with an FP8 KV cache). '
            'TB/s: extra KV read over the 64 &times; 512 row divided by the extra time, the bandwidth the step behaves '
            'as if it were bound by (H100 peak: 3.35 TB/s).</caption><thead><tr><th>sequences N</th><th>tokens T</th>'
            '<th>KV cache</th><th>ms per step</th><th>KV read per step (GB)</th><th>TB/s</th><th>job</th></tr></thead>'
            '<tbody>' + "".join(body) + "</tbody></table>")


# ---------------------------------------------------------------- Sec. 2: what v2 changed
V2 = os.path.join(RES, "v2_profile")
V2_WHAT = {"base": "v1 coder with <code>spec8</code> (Python drafter): reference of its job",
           "zn2": "+ <code>block-cdf</code>", "host": "+ <code>batch-dec</code>", "sparse": "+ <code>force-1</code>",
           "cdraft": "+ drafter in C", "skippad": "+ drafter in C, padded rows skipped",
           "plainbase": "v1 coder, no drafts: reference for the row below",
           "plainall": "+ <code>block-cdf</code>, <code>batch-dec</code>, <code>force-1</code>",
           "all": "+ all of the above", "allN3": "+ all, <code>eq-rounds</code>",
           "allCG": "+ all, <code>graphs</code> (v2 with <code>spec8</code>)", "allN3CG": "+ all, <code>graphs</code>, <code>eq-rounds</code>"}


def v2_rows():
    """{job letter: [(tag, {part: result})]} of results/v2_profile/*_<letter><i><name>__*.json (first 2 inputs, seg 8192)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(V2, "*first2__seg8192*_[ABC][0-9]*__*.json"))):
        m = re.search(r"_([ABC])(\d)([A-Za-z0-9]+)__", os.path.basename(f))
        r = json.load(open(f))
        out.setdefault(m.group(1), {}).setdefault((int(m.group(2)), m.group(3)), {})[r["part"]] = r
    return {j: sorted(v.items()) for j, v in out.items()}


def tab_v2(n_tab):
    R = v2_rows()
    body, jobs = [], []
    for j, rows in sorted(R.items()):
        jobs.append(str(next(iter(rows[0][1].values())).get("slurm_job")))
        body.append(f'<tr class=sep><td colspan=9>slurm job {jobs[-1]}</td></tr>')
        base = {}
        for (i, name), d in rows:
            ref_name = "plainbase" if name == "plainall" else ("base" if name != "plainbase" else None)
            if name in ("base", "plainbase"):
                base[name] = d
            cells = []
            for p in ("enwik8", "pairlogs"):
                r = d.get(p)
                b, ratio = r["batch"], gm([f["ratio"] for f in r["files"].values()])
                ok = "" if b["roundtrip"] else " <b>round trip failed</b>"
                ref = base.get(ref_name, {}).get(p) if ref_name else None
                if ref is None or name in ("base", "plainbase"):
                    cells += [f"<td>{ratio:.3f}</td>", f"<td>{b['zip_s']:.1f} s</td>", f"<td>{b['unzip_s']:.1f} s{ok}</td>",
                              f"<td>{100 * b['unzip_mfu']:.2f}%</td>"]
                else:
                    rr = gm([f["ratio"] for f in ref["files"].values()])
                    cells += [cell(ratio, rr, False, 1), cell(b["zip_s"], ref["batch"]["zip_s"]),
                              cell(b["unzip_s"], ref["batch"]["unzip_s"]).replace("</td>", ok + "</td>"),
                              f"<td>{100 * b['unzip_mfu']:.2f}%</td>"]
            cls = " class=ref" if name in ("base", "plainbase") else ""
            body.append(f"<tr{cls}><td>{V2_WHAT.get(name, name)}</td>{''.join(cells)}</tr>")
    head = ("<thead><tr class=grp><th rowspan=2>change</th><th colspan=4>enwik8 (2 slices)</th><th colspan=4>PairLogsLong "
            "(2 sessions)</th></tr><tr>" + "<th>ratio</th><th>zip</th><th>unzip</th><th>unzip MFU</th>" * 2 + "</tr></thead>")
    return (f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> Each ilogs-gpu-v2 change timed alone, one H100 '
            f'(vLLM 0.31.0, batch-invariant, {QWEN} in FP8, <code>gpu_memory_utilization</code> 0.92, minified JSON, 8,192-token '
            'segments, first 2 inputs of each part): ratio (original / compressed bytes, geometric mean), zip and unzip wall time '
            'of the 2-input batch, and unzip MFU (2 &times; 0.6B FLOPs per token against 989 TFLOP/s). Shaded rows: the '
            'reference of each job, absolute values; other rows: change against it (blue: higher ratio or faster). Shorthands '
            f'as in <a href="#sec-2">Sec. 2</a>. Jobs {", ".join(jobs)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>')


SHORT = [
    ("block-cdf", "exact CDF bounds from 297 block sums of 512 vocabulary entries plus one partial block, instead of a "
     "151,936-entry int64 prefix sum per row; exact in float64 because every weight is an integer of at most 2<sup>24</sup>. "
     "Zip passes the bounds of a chunk of tokens to the range encoder in one native call."),
    ("batch-dec", "one native call per unzip step for all range decoders, instead of one Python call per segment."),
    ("force-1", "the decoded token is forced by setting its logit to the largest float instead of masking the whole row "
     "(greedy sampling makes this exact)."),
    ("graphs", "CUDA graphs captured for batches of up to 2,304 rows (vLLM&rsquo;s default stops at 512, so draft "
     "verification ran without graphs) and <code>gpu_memory_utilization</code> 0.92 instead of 0.7."),
    ("spec8", "speculative unzip: an n-gram model of the decoded tokens drafts up to 8 tokens, one forward pass checks them, "
     "and the range decoder accepts tokens while they match. Drafter in C; padded draft rows skipped. Never changes the bytes."),
    ("eq-rounds", "zip cuts each input into 25% more segments, placed so every segment needs about the same number of "
     "<code>spec8</code> rounds (a C simulator replays the drafter at zip time). Changes the bytes; a hyperparameter."),
]


# ---------------------------------------------------------------- Sec. 3: next ideas
# (shorthand, what, expected gain, bytes, single GPU / MacBook, effort and risk, cheapest test, details)
IDEAS = [
    ("draft-head", "a small head on the model&rsquo;s last hidden state, trained to predict the next few tokens (MTP or "
     "EAGLE style), drafts whenever the n-gram match is short",
     "PairLogsLong 1.2x to 1.4x; enwik8 up to about 2x (unmeasured)", "same", "yes / own decode loop",
     "1 to 2 weeks plus training; vLLM&rsquo;s draft-head path may change the target&rsquo;s kernels",
     "replay the model&rsquo;s top-1 guesses from zip logits through <code>spec_sim.py</code> on the slowest tenth of segments",
     "A <code>spec8</code> step costs nearly the same whatever the drafts are (19 to 21 ms at 8,192 tokens, <a href=\"#tab-1\">"
     "Table 1</a>), so unzip time follows the number of rounds. n-gram drafts advance PairLogsLong 2.45 tokens per round and "
     "enwik8 only 1.36, which is why <code>spec8</code> loses on enwik8 (6,783 steps at 21.3 ms against 8,738 at 15.0 ms "
     "without drafts). On PairLogsLong the model&rsquo;s own top-1 guess is right 78% of the time with a mean correct run of 3.6 "
     "tokens (report 01 simulation), so a head that matches it gives up to about 1.5x fewer rounds there. enwik8&rsquo;s top-1 "
     "rate is not measured; prose is where a learned draft gains most over n-grams. A separate tiny draft model is worse: it "
     "runs k sequential passes with their own KV reads."),
    ("kv-fp8", "store the KV cache in FP8 (<code>kv_cache_dtype=\"fp8\"</code>), halving the bytes attention reads; zip "
     "must use it too",
     "1.27x without drafts and 1.21x with <code>spec8</code> at 8,192 tokens; about 1.08x at 512", "format change; ratio cost "
     "unmeasured", "yes / needs its own int8 KV",
     "1 to 2 days; prefill and decode must stay bitwise equal with an FP8 cache",
     "round trip and ratio on the 2-input subset with <code>kv_cache_dtype=\"fp8\"</code>",
     "Plain decoding of 64 sequences of 8,192 tokens goes from 11.2 to 7.9 ms per step with an FP8 KV cache (1.41x, "
     "<a href=\"#tab-2\">Table 2</a>). In a coder step about 9.3 of 15.2 ms is KV reading at 8,192 tokens, so the step "
     "drops to about 11.9 ms (1.27x); with <code>spec8</code> 19.1 to about 15.8 ms (1.21x). FP8 KV saves 3.3 ms on 30 GB, "
     "less than half the traffic time, so it is not a 2x. It also doubles the segments that fit in memory. Files would be "
     "tied to FP8 KV (the config fingerprint already pins the GPU type)."),
    ("fused-cdf", "one custom GPU pass (exp, floor, block sums, in-block sum) replaces about 20 torch kernels over "
     "[rows, 151,936]; the same kernel in zip and unzip",
     "zip 1.2x; unzip 1.08x to 1.1x", "same (elementwise exp, exact integer sums)", "yes / needs a Metal twin",
     "2 to 3 days; zip and unzip must call the same kernel",
     "time the fused pass against <code>block-cdf</code> on saved logits, asserting equal bounds",
     "Zip spends 3.1 to 3.9 s of 9 to 10.6 s on CDF bounds (2 inputs). Unzip spends 2.4 + 1.6 ms of a 19 to 21 ms "
     "<code>spec8</code> step on bounds and decode waves, and 3.6 ms of a 23 to 26 ms step on the search at 512 tokens "
     "(<a href=\"#tab-1\">Table 1</a>). Halving these gives the estimates."),
    ("async-host", "keep the GPU busy while the host decodes: two groups of segments alternate, so group B&rsquo;s forward "
     "runs while group A&rsquo;s tokens are range-decoded",
     "up to 1.4x at 512 tokens if the gap is lost overlap; 1.1x at 8,192", "same", "needs a custom loop in vLLM / natural "
     "on a MacBook loop", "days to weeks; vLLM&rsquo;s scheduler does not overlap steps whose next token depends on the host",
     "plain 512 &times; 512 decoding with no-op logits processors: none, one that writes a logit, one that copies to the host",
     "At 512 tokens a coder step takes 23 to 27 ms with 520 to 615 rows. Plain decoding of a similar shape is 9 to 13 ms and "
     "the coder&rsquo;s own work 4.6 ms, so about 7 to 8 ms per step (30%) is unexplained. If it is the lost overlap between "
     "host and GPU (the next step cannot be scheduled before the host knows the token), alternating two groups recovers most "
     "of it. The gate test separates that from the cost of the logits-processor path itself. Part of the gap may also be the "
     "profiler&rsquo;s own syncs."),
    ("vocab-prune", "drop vocabulary entries the data never uses and renormalize over the rest, with an escape for unseen "
     "tokens", "zip 1.3x; unzip about 1.1x", "format change; ratio unchanged or slightly higher", "yes / helps most",
     "days", "count distinct tokens in the agent-log corpus and time the LM head and CDF at 64k entries",
     "The LM head and the CDF work grow with the vocabulary (151,936 entries). At about 64,000, zip&rsquo;s CDF plus logits "
     "time drops from about 4.3 to 1.8 s of 10 s. Overlaps with <code>fused-cdf</code> (together about 1.4x zip)."),
    ("fast-cuts", "move <code>eq-rounds</code>&rsquo; cut search (a Python greedy loop inside 40 bisection rounds) into C",
     "zip with <code>eq-rounds</code> from 0.44x to about 0.9x at 512 tokens", "same as <code>eq-rounds</code>", "yes / yes",
     "half a day; none (assert identical cuts)", "assert identical cuts and time zip at 512 tokens",
     "Measured by the Fable agent on CPU for 8 enwik8 inputs at 512 tokens: the cut search takes 38.6 s, of which the two "
     "simulator calls are about 3 s."),
    ("traffic-cuts", "change <code>eq-rounds</code>&rsquo; objective from equal rounds to the predicted unzip time: about "
     "10 ms per step plus the KV bytes each round reads", "about 1.1x over <code>eq-rounds</code> at the same ratio loss",
     "as <code>eq-rounds</code>", "yes / yes", "1 to 2 days; none",
     "check on CPU that the predicted time ranks the measured uniform and <code>eq-rounds</code> runs correctly",
     "With step cost about 1.9 ms + 10 &micro;s per row + KV bytes / 3.2 TB/s (<a href=\"#sec-1\">Sec. 1</a>), long "
     "segments late in the run cost more per round than short ones, which equal rounds ignore."),
    ("spec-hint", "zip predicts with its simulator and the step-cost model whether <code>spec8</code> pays and stores one "
     "header byte; unzip follows it", "removes the 0.42x to 0.97x cases (enwik8, about 1,000 or more segments)",
     "one header byte", "yes / yes", "1 day; none",
     "predict on CPU for all Table 1 runs of report 01 and compare with the measured faster mode",
     "vLLM cannot drop draft rows mid-run, so the choice is made once per batch."),
    ("thin-model", "prune layers (28 to 14 to 20) and recover with a fine-tune", "1.2x (20 layers) to 1.45x (14 layers) at "
     "long segments; stacks with <code>kv-fp8</code>", "new model; ratio 3% to 6% lower (a guess)", "yes / helps most",
     "10 to 30 node-hours of training (needs approval)", "prune and fine-tune on the report 02 corpus, then the 2-input subset",
     "KV reads and the Mac&rsquo;s FLOPs both scale with layers."),
    ("dedup", "a CPU pass replaces long repeats from beyond the segment with references before the model",
     "zip and unzip faster in proportion to tokens removed", "format change; ratio about the same or higher", "yes / yes",
     "about a week", "count the share of tokens in repeats of 64 or more tokens (no model needed)", ""),
    ("zip-budget", "raise zip&rsquo;s token budget per forward from 16,384 to 65,536", "zip up to 1.5x (a guess)",
     "same if batch invariance holds (the budget is in the fingerprint)", "yes / n.a.", "hours",
     "zip the 2-input subset at budgets 16k, 32k, 64k and compare bytes", "Zip runs at 8% to 9% MFU."),
    ("admit-control", "start only as many segments as fit in KV memory, instead of letting vLLM preempt and re-prefill",
     "up to 5% where segments overflow memory", "same", "yes / n.a.", "1 day",
     "count steps against the longest segment", "v1 took 9,847 steps for 8,192-token segments at memory 0.7."),
]

NOT_PAY = [
    ("more-rows", "raise <code>max_num_seqs</code> above 1,024 at short segments: step cost is about linear in rows "
     "(10 &micro;s per row plus each row&rsquo;s KV reads), so larger batches buy little."),
    ("drop batch invariance", "custom deterministic kernels instead of vLLM&rsquo;s batch-invariant mode: its measured cost is "
     "19% (9.18 against 7.70 ms per step, 414 &times; 512) for a high exactness risk. Only worth it on a MacBook, where "
     "kernels with equal prefill and decode results must be written anyway."),
    ("context carry", "reusing KV or overlapping context across segments: each token costs in proportion to the context it "
     "attends, so borrowed context buys ratio at the price of a longer segment."),
    ("longer drafts, suffix-array drafter", "rounds are ended by misses, not by short matches; drafts already draw on every "
     "segment of the batch."),
    ("gpu-range-decode", "range decoding on the GPU: host decoding plus its window copy take 0.8 ms of a 23 ms step (3%)."),
    ("tree verification, Jacobi decoding", "unchanged from the earlier round: little gain over a draft head."),
]

EARLIER = [
    ("KV headroom, skip padded rows, faster drafter", "done", "<code>graphs</code> (memory 0.92) and <code>spec8</code>&rsquo;s "
     "C drafter; KV headroom alone gave 1.05x without drafts and nothing with them"),
    ("Cut the fixed cost of each vLLM step (inside vLLM)", "done in part", "<code>batch-dec</code>, <code>force-1</code>, "
     "<code>graphs</code>: about 7%; the custom decode loop is now <code>async-host</code>"),
    ("Equal-rounds segmentation at zip", "done", "<code>eq-rounds</code>; not ratio-neutral (0.6% to 3.2% lower); next: "
     "<code>fast-cuts</code>, <code>traffic-cuts</code>"),
    ("Exact CDF bounds from block sums, batched encoding", "done", "<code>block-cdf</code>: zip 5% to 10% faster, not the "
     "estimated 1.35x; next: <code>fused-cdf</code>"),
    ("One coder process per GPU", "dropped", "ilogs targets one GPU and a MacBook"),
    ("Draft head trained with the fine-tune", "promoted", "<code>draft-head</code>, now first"),
    ("Fine-tune, then spend the ratio gain on shorter segments", "open", "unchanged; stronger now that step cost follows "
     "context length"),
    ("FP8 KV cache", "revived", "<code>kv-fp8</code>; was dropped as tying files to hardware, which the fingerprint already does"),
    ("Faster model body, larger zip budget", "open", "<code>zip-budget</code>"),
    ("Vocabulary pruning, revised vocabulary", "open", "<code>vocab-prune</code>"),
    ("Long-range deduplication", "open", "<code>dedup</code>"),
    ("Layer pruning, distilled student", "open", "<code>thin-model</code>; now an unzip lever too"),
    ("Platform classes, golden files, MacBook replay", "open", "unchanged; see <a href=\"#sec-5\">Sec. 5</a>"),
    ("Factorized output head; tree verification; custom kernels on H100; shared primer", "dropped", "unchanged"),
]


def tab_ideas(n_tab):
    rows = "".join(f'<tr><td>{i + 1}</td><td><a href="#idea-{x[0]}"><code>{x[0]}</code></a></td><td>{x[1]}</td><td>{x[2]}</td>'
                   f'<td>{x[3]}</td><td>{x[4]}</td><td>{x[5]}</td></tr>' for i, x in enumerate(IDEAS))
    return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> Next speedups, ranked by expected gain '
            'per effort. Gain: estimated factor on wall time against ilogs-gpu-v2, from the measurements of <a href="#sec-1">'
            'Sec. 1</a> (factors of different ideas roughly multiply; none is measured end to end). Bytes: whether the '
            'compressed files stay identical to v2. Single GPU / MacBook: whether the idea fits one H100 and a MacBook GPU '
            '(no vLLM there). Each shorthand links to its details and cheapest test below.</caption>'
            '<thead><tr><th>#</th><th>idea</th><th>what</th><th>expected gain</th><th>bytes</th><th>single GPU / MacBook</th>'
            f'<th>effort, risk</th></tr></thead><tbody>{rows}</tbody></table>')


def idea_blocks():
    out = []
    for x in IDEAS:
        out.append(f'<details class=more id=idea-{x[0]}><summary><b><code>{x[0]}</code></b>: {x[2]}</summary><ul>'
                   f'<li><b>Mechanism:</b> {x[1]}.</li>' + (f'<li><b>Estimate:</b> {x[7]}</li>' if x[7] else "") +
                   f'<li><b>Cheapest test:</b> {x[6]}.</li></ul></details>')
    return "".join(out)


def page():
    W = {(w["part"], w["seg"], w["tag"]): w for w in where_rows()}
    S = step_cost()
    s512, s8k, s8kf = (S[(64, t, k)]["ms_per_step"] for t, k in ((512, "auto"), (8192, "auto"), (8192, "fp8")))
    pv1, pv2 = W[("pairlogs", 8192, "v1")], W[("pairlogs", 8192, "v2")]
    e512 = W[("enwik8", 512, "v1")]
    now = time.strftime("%Y-%m-%d", time.localtime())
    short = "".join(f"<li><b><code>{a}</code></b>: {b}</li>" for a, b in SHORT)
    notpay = "".join(f"<li><b>{a}</b>: {b}</li>" for a, b in NOT_PAY)
    earlier = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in EARLIER)
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>01b. Faster unzip and zip: ilogs v2 and next steps</title><link rel=stylesheet href="theme.css"><style>
table.ideas td,table.ideas th{{text-align:left}} table.ideas td{{white-space:normal}} table.ideas td:nth-child(3){{min-width:24ch}} #tab-4 td:nth-child(2){{white-space:nowrap}}
details.more{{margin:.35rem 0}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01b. Faster unzip and zip: ilogs v2 and next steps</h1>
<p class=box><b>Summary.</b> ilogs-gpu-v2 (<a href="#sec-2">Sec. 2</a>) writes ilogs-gpu-v1&rsquo;s bytes and, on the full
1 MB benchmark, zips 1.03x to 1.10x and unzips 1.03x to 1.08x faster at every segment length, 1.59x on PairLogsLong at 8,192
tokens with speculative unzip, and 1.91x with equal-rounds segments for a 1.7% lower ratio
(<a href="{R01}#tab-1">report 01 Table 1</a>). New profiles (<a href="#sec-1">Sec. 1</a>) show that unzip of long
segments is bound by attention reading the KV cache, not by host work: plain decoding costs {s512:.1f} ms per step at 512
tokens of context and {s8k:.1f} ms at 8,192 (64 sequences), about 3.2 TB/s of KV reads, and the coder is only
{pv1['coder']:.1f} of {pv1['step']:.1f} ms of a v1 step at 8,192 tokens. An FP8 KV cache cuts the 8,192-token step to
{s8kf:.1f} ms ({s8k / s8kf:.2f}x). With speculative unzip a step costs about the same whatever the drafts, so time follows
rounds. Twelve next ideas, brainstormed with a Claude Fable 5.2 agent and ranked (<a href="#sec-3">Sec. 3</a>), start with a trained draft head
(1.2x to 2x, same bytes), an FP8 KV cache (about 1.2x to 1.27x at long segments), a fused CDF kernel (zip 1.2x) and
overlapping host and GPU work at short segments (up to 1.4x if a gate test confirms the gap). Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> faster unzip (the main cost) and zip on one GPU, with changes that can later run on a MacBook GPU.</li>
<li><b>Reference:</b> ilogs-gpu-v1, {QWEN} in FP8 on one H100, vLLM 0.31.0 in batch-invariant mode, minified JSON
(<a href="{R01}#v1-notes">report 01, v1 notes</a>); ilogs-gpu-v2 as defined in <code>ilogs/versions.py</code>.</li>
<li><b>Data:</b> the 1 MB benchmark of report 01 (8 enwik8 slices, 6 PairLogsLong agent sessions); profiles and
per-change timings on the first 2 inputs of each part.</li>
<li><b>Method:</b> each v2 change timed alone against a reference in the same job; a profile of v1 and v2 with the
coder&rsquo;s per-stage timers; plain vLLM decoding at several context lengths with and without an FP8 KV cache; the
Fable agent read the code and these numbers and proposed and re-ranked the ideas (read-only, no jobs).</li>
<li><b>Layout:</b> <a href="#sec-1">Sec. 1</a> where the time goes (<a href="#tab-1">Tables 1</a>-<a href="#tab-2">2</a>),
<a href="#sec-2">Sec. 2</a> what v2 changed (<a href="#tab-3">Table 3</a>), <a href="#sec-3">Sec. 3</a> next ideas
(<a href="#tab-4">Table 4</a>), <a href="#sec-4">Sec. 4</a> the earlier ideas (<a href="#tab-5">Table 5</a>),
<a href="#sec-5">Sec. 5</a> next experiments.</li>
</ul>

<h2 id=sec-1>1. Where the time goes</h2>
<ul>
<li><b>Long segments are bound by KV reads:</b> plain decoding grows from {s512:.1f} to {s8k:.1f} ms per step from 512 to
8,192 tokens of context (<a href="#tab-2">Table 2</a>), and 256 sequences of 2,048 tokens cost about the same as 64 of 8,192,
which read the same KV volume. The fitted rate is about 3.2 TB/s, near the H100&rsquo;s peak. A step costs about 1.9 ms +
10 &micro;s per row + KV bytes / 3.2 TB/s; at 8,192 tokens the KV part is about 9 of 15 ms of a v1 coder step.</li>
<li><b>The coder is a small part without drafts:</b> {pv1['coder']:.1f} of {pv1['step']:.1f} ms per step at 8,192 tokens and
{e512['coder']:.1f} of {e512['step']:.1f} ms at 512 (<a href="#tab-1">Table 1</a>). This is why MFU, which counts only weight
FLOPs, stays at 0.5% to 3% at unzip.</li>
<li><b>Speculative unzip makes a step dearer, not the attention:</b> {pv2['step']:.1f} ms per step, of which the coder is
{pv2['coder']:.1f} ms (bounds and decode waves 4 ms), but {pv1['steps'] / pv2['steps']:.1f}x fewer steps on PairLogsLong.
Since a step costs about the same whatever the drafts, unzip time follows rounds: 2.45 tokens per round on PairLogsLong and
1.36 on enwik8, where it loses.</li>
<li><b>Short segments have an unexplained gap:</b> at 512 tokens a step takes {e512['step']:.0f} to 27 ms with 520 to 615 rows,
about 7 to 8 ms more than plain decoding of that shape plus the coder. Lost overlap between host and GPU is the likely cause
(idea <a href="#idea-async-host"><code>async-host</code></a>).</li>
<li><b>Zip:</b> of 9 to 10.6 s for 2 inputs, CDF bounds take 3.1 to 3.9 s, the LM head 0.7 to 0.8 s and host range coding 0.3 to
0.65 s; the rest is the model body and engine.</li>
<li><b>Preemption:</b> v1 at memory 0.7 ran 8,738 and 9,847 steps for 8,192-token segments, so vLLM preempted and re-ran
segments; v2&rsquo;s memory 0.92 avoids it on this subset.</li>
</ul>
{tab_where(1)}
{tab_step(2)}

<h2 id=sec-2>2. What ilogs-gpu-v2 changed</h2>
<p>Each change is a switch of <code>ilogs.vllm_coder.VllmCoder</code>; ilogs-gpu-v2 (<code>ilogs/versions.py</code>) turns
them all on, with <code>spec8</code> used only where it is faster and <code>eq-rounds</code> as a hyperparameter. Every change
except <code>eq-rounds</code> writes the same bytes as v1 (sha256 checked on every input of the full benchmark). Shorthands
(also used in <a href="{R01}#v2-notes">report 01&rsquo;s v2 notes</a>):</p>
<ul>{short}</ul>
{tab_v2(3)}
<p><b>Full benchmark</b> (<a href="{R01}#tab-1">report 01 Table 1</a>): without drafts v2 zips 1.06x to 1.10x and unzips 1.03x to
1.08x faster than v1 in the same job at every length. With <code>spec8</code>, unzip is 1.59x (8,192) and 1.27x (4,096) faster
on PairLogsLong, but slower with about 1,000 or more segments and on enwik8 (0.42x to 0.97x). <code>eq-rounds</code> raises
PairLogsLong at 8,192 to 1.91x for a 1.7% lower ratio, but its zip-time simulation slows zip at short segments (0.44x at 512).
<code>block-cdf</code> gained 5% to 10% at zip, far below the earlier estimate of 1.35x.</p>

<h2 id=sec-3>3. Next speedups</h2>
<p>Brainstormed with a Claude Fable 5.2 agent given the code, the v2 results and then the profiles of <a href="#sec-1">Sec.
1</a>; the profiles reordered its first list (the draft head and overlapping host work moved up, more rows per step moved
down). Constraints: one GPU and later a MacBook GPU; ratio losses only as a labelled hyperparameter.</p>
{tab_ideas(4)}
{idea_blocks()}
<details class="more fail"><summary>Unsuccessful or not expected to pay (6 ideas)</summary><ul>{notpay}</ul></details>

<h2 id=sec-4>4. The earlier ideas</h2>
<details class=more><summary>What became of each idea of the earlier version of this report (<a href="#tab-5">Table 5</a>)</summary>
<table id=tab-5 class="cmp ideas"><caption><b>Table 5.</b> Ideas from the earlier version of this report (before v2), by
name: status and where each went.</caption><thead><tr><th>earlier idea</th><th>status</th><th>now</th></tr></thead>
<tbody>{earlier}</tbody></table></details>

<h2 id=sec-5>5. Next experiments</h2>
<ol>
<li><b><code>async-host</code> gate (one short job):</b> plain decoding of 512 sequences of 512 tokens with three no-op logits
processors (none; one that writes one logit per row; one that copies a small tensor to the host), and unzip at 512 tokens
with profiling off. This tells whether the 7 to 8 ms gap is lost overlap.</li>
<li><b><code>kv-fp8</code> round trip (one short job):</b> zip and unzip the 2-input subset with an FP8 KV cache; check
the bytes decode, the ratio change and the speed at 8,192 tokens with and without <code>spec8</code>.</li>
<li><b><code>draft-head</code> ceiling (one short job plus CPU):</b> the model&rsquo;s top-1 runs from zip logits on both parts
through <code>spec_sim.py</code>, for the slowest tenth of segments, before any training.</li>
<li><b><code>fast-cuts</code> and <code>spec-hint</code> (CPU only):</b> the cut search in C with identical cuts; the predicted
faster mode against every measured run of report 01 Table 1.</li>
</ol>

<details><summary>Computational cost</summary><p>All on one H100 per job, P4. Sec. 1: profiles 2656253 and 2656254 (16 and 8
min) and plain decoding 2656259 (8 min), 0.53 GPU-hours; unzip at 0.5% to 3% MFU (weight FLOPs only; the KV reads run near
the memory bandwidth), zip at 8% to 9%. Sec. 2: per-change timings 2656096 and 2656102-2656106 (1.6 GPU-hours) and the full
benchmark 2656146-2656150 and 2656180-2656184 (4.7 GPU-hours; the first five ran out of memory in the speculative variants),
about 6.3 GPU-hours. In total about 6.8 GPU-hours, 0.85 node-hours. The Claude Fable 5.2 agent sessions used no GPU.</p></details>
<details><summary>Reproducibility</summary>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write reports/01b_improvements.html with the generator ilogs/report_01b.py (python -m ilogs.report_01b, then it runs reports/make_index.py). Content: (1) where GPU unzip and zip time goes for ilogs-gpu-v1 and ilogs-gpu-v2 (ilogs/versions.py): run data/benchmarks/vllm_long_bench.py with ILOGS_PROFILE=1 on the first 2 inputs of each 1 MB part (--size 1m --inputs 2 --minify --quantization fp8, Qwen/Qwen3-0.6B-Base) at segment 8192 (v1; v2 with --spec 8 --gpu-mem 0.92 --opts with all v2 switches) and 512 (v1; v2 without spec), OUT=data/benchmarks/results/v2_where, via reports/slurm_scripts/il01_vllm_long.sbatch; and plain vLLM decoding with data/benchmarks/vllm_step_cost.py (--seqs 64 --gpu-mem 0.92 --quantization fp8; --tokens 512, 2048, 8192, 8192 with --kv-dtype fp8; --seqs 256 --tokens 2048) into data/benchmarks/results/vllm_step_cost. Tabulate ms per step, the coder's split and the KV read rate. (2) what v2 changed: each VllmCoder switch timed alone (results/v2_profile, jobs A/B/C) with shorthands block-cdf, batch-dec, force-1, graphs, spec8, eq-rounds, and the full benchmark summary (results/v2_full; report 01 Table 1). (3) Give the code and these numbers to a strong model (Claude Fable 5.2, read-only) to brainstorm next speedups for one GPU and a MacBook: mechanism, estimated gain with arithmetic, bytes, portability, effort, cheapest test; rank them and list ideas that do not pay. (4) The status of the earlier ideas, by name. (5) Next experiments. Follow AGENTS.md report rules.</pre></details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


def main():
    with open(OUT, "w") as f:
        f.write(page())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
