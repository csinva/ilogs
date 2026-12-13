"""Build the compression research plan and its archive of earlier experiments."""
import cProfile  # Load stdlib profile before adding the benchmark directory.
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/benchmarks"
RESULTS = BENCH / "results"
sys.path.insert(0, str(BENCH))
from long_bench_table import gb_estimate, gb_steady, mb10_estimate

BASE = "ilogs-gpu-v16.8-l18-s8k"
PARTS = {"enwik8": "enwik8", "pairlogs": "PairLogsLong"}
TARGET = 1200


def historical_estimate(archive, rate):
    """Archived sections used the estimator before the enwik9 wall-time calibration."""
    z, u, parts = gb_estimate(archive, rate)
    return z / parts["zip_cal"], u / parts["unzip_cal"], parts


def budget():
    rows = {}
    for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["version"] == BASE and r["job"] == "2669144" and r["arm"] == "gb64/192/marker/gains":
            rows[r["set"]] = r
    result = []
    for part in PARTS:
        archive, rate = rows["t1_" + part], rows["rate_" + part]
        assert archive["roundtrip"] and rate["roundtrip"]
        z, u, p = historical_estimate(archive, rate)
        tokens = archive["stats"]["residual"] * 1e9 / archive["bytes"]
        fixed_z, fixed_u = z - p["zip_gpu"], u - p["unzip_steady"]
        result.append(dict(name=PARTS[part], z=z, u=u, zwork=p["zip_gpu"], uwork=p["unzip_steady"],
                           fz=fixed_z, fu=fixed_u, tokens=tokens,
                           zfactor=p["zip_gpu"] / (TARGET - fixed_z), ufactor=p["unzip_steady"] / (TARGET - fixed_u),
                           speed=tokens / (TARGET - fixed_u)))
    return result


def table(number, caption, headers, rows, anchor=None):
    anchor = anchor or f"tab-{number}"
    head = "".join(f"<th scope=col>{h}</th>" for h in headers)
    body = "".join(f'<tr class="{style}">' + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>" for style, cells in rows)
    return (f'<div class=scroll><table id={anchor}><caption><b>Table {number}.</b> {caption}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def earlier_draft():
    data = budget()
    avg = {k: sum(r[k] for r in data) / len(data) for k in data[0] if k != "name"}
    timing = table(1, "Estimated minutes per decimal GB on one H100, job 2669144. Other time includes startup, CPU work and, on unzip, queue drain. Required factors apply only to the GPU coding time if other time stays fixed.",
                   ["Input", "Zip", "Other zip", "GPU zip gain needed", "Unzip", "Other unzip", "GPU unzip gain needed", "Required steady ktoken/s"],
                   [(style, [r["name"], f'{r["z"]/60:.1f}', f'{r["fz"]/60:.1f}', f'{r["zfactor"]:.2f}×',
                             f'{r["u"]/60:.1f}', f'{r["fu"]/60:.1f}', f'{r["ufactor"]:.2f}×', f'{r["speed"]/1000:.0f}'])
                    for style, r in [*(("", r) for r in data), ("mean", dict(avg, name="Mean"))]])
    scenarios = []
    for label, block, local in [("Reference", 1, 0), ("8 tokens, 10% local cost", 8, .10),
                                ("16 tokens, 10% local cost", 16, .10), ("16 tokens, 7% local cost", 16, .07)]:
        u = (avg["fu"] + avg["uwork"] * (1/block + local)) / 60
        delta = 100 * (u / (avg["u"]/60) - 1)
        scenarios.append(("ref" if block == 1 else "", [label, f"{1/block+local:.3f}", f"{u:.1f}" +
                         (f' <span class="dd pos">({delta:.0f}%)</span>' if block > 1 else "")]))
    model = table(2, "Unzip sensitivity on the two reference workloads, mean min/GB. One heavy update costs one current committed token. Local cost includes all token-level work and dispatch. Blue parentheses show time saved versus the reference. The candidate costs are assumptions.",
                  ["Assumption", "GPU cost / current cost", "Unzip min/GB"], scenarios)
    probe = []
    for key, label in [("enwik8","enwik8"),("pairlogs","PairLogsLong"),("agent","Held-out agent"),("syslog","Held-out syslog")]:
        d = json.loads((RESULTS / "patch_probe" / (key + ".json")).read_text())
        probe.append(("", [label, d["exact"], d["edited"], f'{100*d["covered_tokens"]/d["tokens"]:.3f}%']))
    patch = table(3, "Blocks with an affordable backward reference among 32,768 aligned blocks per stream. Coverage includes exact matches and matches with one to four edits. Counts come after the existing archive deduplication.",
                  ["Input", "Exact blocks", "Edited blocks", "Residual tokens covered"], probe)
    now = "2026-12-10 10:19"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name=viewport content="width=device-width,initial-scale=1">
<title>01c. A 20-minute budget for lossless compression</title><link rel=stylesheet href="theme.css">
<style>.scroll{{overflow-x:auto}} .scroll table{{min-width:32rem}} p.box{{max-width:none}} .route li{{margin-bottom:.55em}} h3{{scroll-margin:1rem}} </style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01c. A 20-minute budget for lossless compression</h1>
<p class=box><b>Summary.</b> The fast 18-layer model takes an estimated 33 min to zip and 104 min to unzip 1 GB on one H100. I would test a model that reads 16 tokens per expensive update and uses a small causal decoder inside each group. At a local cost of 7% of today’s GPU time per token, it projects to about 16 min for unzip. At 10% the mean is about 19 min, but prose takes 21 min. Compression ratio is the decisive unknown. Generated {now} ET.</p>
<ul class=lead><li><b>Goal.</b> Reach 20 minutes in each direction on existing text, with exact recovery. Keep results at 1%, 3% and 5% relative ratio loss visible. My proposed promotion gate is at most 3% loss on each workload.</li>
<li><b>Reference.</b> v16.8-l18-s8k, 8,192-token segments, GB copies, markers, vocabulary mask and gains. The published ratio is 12.01 on the figure’s adjusted scale. A 3% loss gives 11.65 there. Compare actual archive ratios within each dataset and job. <a href="01_runs.html#fig-2a">Report 01, Fig. 2a</a> · <a href="01b_plan.html#tab-0-ladder">Report 01b, Table 0</a></li>
<li><b>Decision.</b> Fund the block model’s cost and coding-loss probes first. Test a segment router next for a lower-risk intermediate version. Keep a parallel decoding experiment contingent on a zip kernel that clears the 20-minute budget. <a href="#sec-2">Sec. 2</a></li></ul>

<h2 id=sec-1>1. Where the 20 minutes have to come from</h2>
<p>PairLogs and prose need different speedups. The baseline decodes approximately 270M and 267M residual tokens per GB respectively. Its steady rates are 48k and 40k tokens/s. Startup, expansion and the final partially occupied batch consume 2–3 minutes even with an arbitrarily fast model. This leaves a stricter GPU budget than the 5.2× end-to-end unzip target suggests. <a href="#tab-1">Table 1</a></p>
{timing}
<details><summary>Table 1 inputs and estimation</summary><p>Each dataset pairs its Table 1 files with its own 64 MiB rate run, same version, arm and job. The repository’s <code>gb_estimate</code> scales residual token counts and CPU work to 10⁹ input bytes. It charges load, capture, drain and gain fitting where applicable once. The benchmark recorded one timed archive per arm, including a source-text round trip. These are extrapolations. The figure’s ratio uses additional header and per-file normalization. The mean row averages the two values in each column. <a href="01b_plan.html#tab-1-gb">Report 01b, Table 1b</a></p></details>
<p>The PairLogs decode profile assigns 31.5% to attention and its helpers, 24.6% to integer GEMMs and 13.4% to the head. Even removing the head entirely buys only 1.15× at that mix. The 768-wide student still spent 21% more bits on agent logs and 10% more on syslog after 500 recovery steps. These results favor spending the full model less frequently. The existing work on fusion and depth can improve the reference independently. <a href="01b_plan.html#sec-0-1">Report 01b, Sec. 0.1</a> · <a href="01b_plan.html#tab-0-plan">Table 0b</a></p>

<h2 id=sec-2>2. Three experiments in priority order</h2>
<h3 id=sec-2-1>2.1 Run the expensive model once per group of tokens</h3>
<p><b>Largest expected gain in both directions.</b> Pack 8 or 16 consecutive residual IDs into a group. A learned projection of the previous completed group updates the long-context transformer once. A small causal decoder conditions on its output and the true prefix of the current group. The group model carries document context. The local model handles spelling, punctuation and nearby syntax. Each original token still receives its own integer distribution. This avoids the dependence on frequent merged phrases seen on prose in the earlier tokenizer probe. <a href="02_finetune_qwen_log_compression.html#sec-6-3-2">Report 02, Sec. 6.3.2</a></p>
<p><b>First implementation.</b> Keep the 8K segment boundary and the existing copy/marker semantics. Start with a learned pooling projection, one or two 256-wide local layers, and a tied low-rank output projection. Train on post-dedup streams with markers visible but unscored. Distill next-token distributions from v18wd_long, add the true-token coding loss, then compare full integer CDF lengths. Zip knows all previous groups and all within-group prefixes, so it can teacher-force the two stages in batches. Unzip batches segments at the same local position. Only a completed group enters the long-context cache. Specify tail padding, rounding and marker handling in a new model fingerprint.</p>
<p><b>Cost probe before training.</b> Time a real group update and a full local step, including the vocabulary projection, integer CDF, range decoder, KV traffic and kernel launches at production batch sizes. Measure both the 8- and 16-token variants. Speculative acceptance, row count and head time may all change. Normalize each cost to the measured time per <em>committed</em> baseline token. For an update costing <i>g</i> baseline units, group size <i>B</i> and local cost <i>l</i>, steady GPU time scales as <i>g/B + l</i>. Reprofile zip independently. <a href="#tab-1">Table 1</a> · <a href="#tab-2">Table 2</a></p>
{model}
<p><b>Failure test.</b> For each input use <i>g/B + l ≤ (1,200 − other unzip seconds) / baseline steady seconds</i>. Prose is the binding case. If 16-token groups pass on cost, compare 8 vs 16 at equal training tokens. If local bits rise sharply at the end of each group, try an 8-token refresh only for segments flagged in the header. Charge the flag and both execution paths. Stop if the measured cost and held-out bits offer no point within the 5% frontier.</p>
<h3 id=sec-2-2>2.2 Choose model capacity once per independent segment</h3>
<p><b>Best chance of a smaller gain with controlled ratio loss.</b> Keep the 18-layer coder for difficult segments. Train a much cheaper integer predictor for the rest, using the same tokenizer and copy stream. Route a whole 8K segment with one transmitted mode bit and batch segments by mode. Both models start at the existing reset boundary, so the decoder can skip the entire expensive path and its KV cache on routed segments.</p>
<p><b>Cheap decision test.</b> Score identical held-out segments with the two models. For each, record the additional bits including the flag and the time saved. Sort by extra bits per second saved to get the best attainable routing curve under a 1%, 3% or 5% ratio budget. This oracle uses both encoders. A deployable zip must predict the mode cheaply, for example from token frequencies, repeat density and the first 64 tokens. Fit on training documents and charge feature extraction, both model loads, and any duplicated prefix work on test documents. Rare fallback batches can be slow. Measure both queue drains.</p>
<p>If the small model costs one fifth as much per token and serves half the baseline GPU work, the steady gain is 1.67×. At 80% coverage it is 2.78×. Even 100% coverage at that cost misses the prose unzip target. I would ship this as an intermediate step if the learned router saves at least 20% wall time at ≤1% ratio loss on both primary inputs. It can later fall back from 16-token groups to the full model on expensive segments.</p>
<h3 id=sec-2-3>2.3 Decode anchors first and fill gaps in parallel</h3>
<p><b>Highest parallelism, highest ratio risk.</b> Train a different joint distribution. Code every eighth token as a sequence of anchors, then code midpoints in three passes, at offsets 4, then 2 and 6, then the odd positions. Each pass sees only anchors and earlier passes. Sites in one pass have independent conditional distributions and separate interleaved range streams. Both encoder and decoder know the length, masks, stream order and padding. Decoding the anchors exposes left and right context for each gap. Conditioning on later text is legal because the archive transmits those anchors first.</p>
<p>Unlike speculative verification, a midpoint pass commits every symbol it scores. The risk is the conditional dependence discarded among sites in the same pass, plus the weaker model for the anchor subsequence. Measure actual total bits across all four streams, termination, headers and the incompletely filled last batch. Start with anchor strides 2 and 4. Compare against a causal student of equal parameter count on the same residuals to isolate the price of changing order. Train explicit masks to prevent target leakage. Preserve cross-segment independence.</p>
<p>Dense parallel scoring alone leaves roughly 28 minutes/GB of GPU prefill work at today’s zip rate, before CPU and startup. Advance only with measured anchor-plus-gap kernels below the available 15-minute zip GPU budget and total held-out ratio loss ≤3%. Use a cached anchor representation and a shallow gap model. Recomputing a full sequence four times would consume the budget. This is a separate research arm from the group model. Their gains cannot be multiplied.</p>

<h2 id=sec-3>3. What existing results rule out</h2>
<p>The current plan already covers CPU draft trees, selective GPU verification, integer layer fusion and a two-level output head. I would carry successful implementations into the comparison. The 512-cluster head’s first trained map increased held-out coding bits by 32.49% on agent and 26.50% on syslog. Its oracle cluster masses reproduce the full distribution by construction. A small local decoder still has to pay for an accurate output head. The CPU draft prototype recovered the exact 8 MiB agent sample. Its baseline arm failed in that job, so that run establishes correctness only. <a href="01b_plan.html#tab-0-plan">Report 01b, Table 0b</a> · <a href="../data/benchmarks/results/head2/km_C512.json">Head probe</a> · <a href="../data/benchmarks/results/specx/proto/heldout_agent.json">Draft prototype</a></p>
<p>An inexpensive check on copying nearly identical residual blocks found just 0.021% coverage on prose and 0.220% on PairLogs. I would defer this parser. The Hutter timestamp experiment also shows how removing predictable material can raise the cost of what follows. Congruent decoding changed the generated text itself, which cannot help recover an existing archive. <a href="#tab-3">Table 3</a> · <a href="../research/hutter_prize/reports/02_examples_of_failure.html#sec-6">Hutter 02, Sec. 6</a> · <a href="../research/congruent_decoding/reports/01_congruent_gpt2.html#sec-4">Congruent decoding, Sec. 4</a></p>
<details class="more fail"><summary>Unsuccessful probe of aligned copies with edits</summary>
{patch}
<p>One CPU process read the first 1,048,576 cached post-dedup token IDs per dataset. For each aligned 32-token block it searched the eight most recent earlier aligned blocks sharing a four-token seed at offset 0 or 16. Blocks containing a splice marker were skipped. A match needed ≤4 replacements and a command cost no higher than the block’s stored unmasked teacher bits. The code charged a mode bit, backward distance, edit count, positions and literal IDs, and reconstructed every accepted block exactly. Flags on rejected blocks, context damage after removal and actual archive coding would need evaluation. Other alignments and longer searches remain untested. No complete archive was produced in this diagnostic. <a href="../data/benchmarks/patch_probe.py">Probe source</a></p></details>

<h2 id=sec-4>4. Protect zip time and compression ratio</h2>
<p><b>Zip.</b> The mean estimate spends 28.2 min in GPU scoring and 4.8 min elsewhere. About 3.3 min is CPU preparation and 1.4 min is gain fitting. Even perfect overlap of CPU preparation cannot reach 20 min alone. Keep global dedup and the final vocabulary mask fixed before coding. Once those are known, pack residual tiles into pinned host buffers while the GPU scores the preceding tile. Order output by segment ID. A byte-identical A/B isolates overlap. Treat it as incremental headroom. The architecture must still cut GPU scoring by roughly 1.85× at today’s overhead. <a href="#tab-1">Table 1</a></p>
<p><b>Ratio.</b> For baseline archive length <i>L</i> bits, preserving 97% of its ratio permits at most <i>L × (1/0.97 − 1)</i> extra bits, or 3.09%. Charge mode flags, restart offsets, all side streams, active vocabulary and model-specific metadata. Report the raw input/archive ratio for each corpus alongside the figure’s normalized ratio. Keep trained weights fixed across test archives and disclose model size and cold-load cost. Separate shared model weights from any archive-specific parameters, which travel in the archive.</p>

<h2 id=sec-5>5. Order of work and release test</h2>
<ol class=route><li><b>Screen compute and ratio separately.</b> Use the cached residuals and existing teacher checkpoints. Run a one-GPU local-step and group-step cost sweep, then a short distillation pilot for the cheapest passing shapes. Also score a cheap existing checkpoint for the segment router. Select models on training/validation documents, freeze them before final evaluation. Costs and thresholds here are proposed.</li>
<li><b>Build only the passing format.</b> Start with the integer reference decoder, then the single-H100 implementation. Check original bytes including whitespace, empty inputs, copy markers, truncated last groups and mixed route boundaries. Re-encode identically across batch shapes. Compare H100 output with an independent CPU integer decoder before adding the Metal path. Same-format kernel changes must preserve the reference archive hash.</li>
<li><b>Measure the frontier.</b> In the same single-H100 job run baseline and candidate on matching 64 MiB rate cuts, with the same CPU allocation, randomized order and at least three interleaved repeats. Record zip and unzip separately, medians and ranges, ratio, exact hash, CPU stages, model load, gain tuning, GPU time, drain, peak memory, tokens/s and GPU utilization. Use the existing per-dataset estimator for comparability. Publish every passing point at 1%, 3% and 5% relative loss with 8K and 16K settings if supported.</li>
<li><b>Confirm a real GB.</b> Time both directions on distinct, nonrepeated 10⁹-byte PairLogs and prose archives, plus held-out agent and syslog separately. enwik8 contains only 100 MB. Use a disjoint 1 GB Wikipedia corpus for a long prose check, identify the source and overlap, and retain enwik8 for figure comparability. Report machine, input manifest, cold and warm times and exact hashes. Claim the target only when both directions meet it per primary 1 GB workload at the stated ratio floor.</li></ol>
<details><summary>Computational cost</summary><p>This plan used existing H100 outputs, with zero additional H100 node-hours. The copy diagnostic used a single CPU process. It compared token blocks and verified their reconstruction. Archive zip/unzip time, MFU and GPU throughput do not apply to that diagnostic. Budget the first screening runs at ≤0.5 H100 node-hours total and the first short training comparison at ≤2 node-hours, stopping early on the cost or coding-loss gates. Use separate accounting for each follow-up.</p></details>
<details><summary>Reproducibility</summary><pre class=prompt>In ~/misc/ilogs read reports/01b_plan.html, report 01 Fig. 2a and report 02 Sec. 6. Rebuild the CPU coverage screen with .venv/bin/python data/benchmarks/patch_probe.py using /data20/chandan.singh/runs/specx/{{streams,model}}. Regenerate this report with .venv/bin/python ilogs/report_01c.py. For job 2669144 in data/benchmarks/results/v15_gb/bench.jsonl pair t1_enwik8 and t1_pairlogs with their rate rows, gains on. Use long_bench_table.gb_estimate, 10⁹ bytes and a 1,200 s budget. Recompute each speed requirement after subtracting other time. Check the group-cost scenarios against Table 2. No GPU training or timing is needed to reproduce this plan.</pre></details>
<script>function reveal(){{let e=document.getElementById(location.hash.slice(1));if(e){{for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}}}}addEventListener('hashchange',reveal);if(location.hash)reveal()</script>
</body></html>"""


FAST = "ilogs-gpu-v17.4q-s4k"
ARM = "gb64/192/marker/gains"
WEIGHTS = {"enwik8": .25, "pairlogs": .75}


def fast_budget():
    rows = [json.loads(line) for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines()]
    result = {}
    for part in PARTS:
        def select(job, set_name, size_limit):
            found = [r for r in rows if r["version"] == FAST and r["arm"] == ARM and r["job"] == job
                     and r["set"] == set_name and r["bytes"] < size_limit and r["segment"] == 4096]
            assert len(found) == 1 and found[0]["roundtrip"]
            return found[0]
        archive = select("2672791", "t1_" + part, 80_000_000)
        rate = select("2672790", "rate_" + part, 80_000_000)
        z, u, p = historical_estimate(archive, rate)
        tokens = 1e9 * archive["stats"]["residual"] / archive["bytes"]
        result[part] = dict(z=z, u=u, zg=p["zip_gpu"], ug=p["unzip_steady"], zf=z-p["zip_gpu"],
                            uf=u-p["unzip_steady"], tokens=tokens, gains=p["gains"], rate=tokens/p["unzip_steady"])
    return result


def probe_results(folder):
    return {k: json.loads((RESULTS / folder / f"{k}.json").read_text()) for k in PARTS}


def change(value, reference):
    diff = 100 * (value / reference - 1)
    color = "pos" if diff < 0 else "neg"
    return f'{value:,} <span class="dd {color}">({diff:+.1f}%)</span>'


def time_table(data):
    def cells(name, a):
        return [name, f'{a["z"]/60:.1f}', f'{a["zg"]/60:.1f}', f'{a["u"]/60:.1f}', f'{a["ug"]/60:.1f}',
                f'{a["zg"]/(TARGET-a["zf"]):.2f}×', f'{a["ug"]/(TARGET-a["uf"]):.2f}×',
                f'{a["tokens"]/(TARGET-a["uf"])/1000:.0f}k']
    mean = {k: sum(WEIGHTS[s] * data[s][k] for s in PARTS) for k in next(iter(data.values()))}
    rows = [("", cells(PARTS[s], data[s])) for s in PARTS] + [("mean", cells("Weighted mix", mean))]
    return table(1, "Estimated minutes per decimal GB on one H100. GPU zip is scoring time. Steady unzip is GPU time with full occupancy. Required factors speed up only those stages with all other seconds held fixed. The last column gives required committed residual tokens/s. The mix uses ¼ enwik8 and ¾ PairLogs and recomputes the requirements on the weighted budget.",
                 ["Input", "Zip", "GPU zip", "Unzip", "Steady unzip", "Zip gain needed", "Unzip gain needed", "Unzip target/s"],
                 rows, "tab-budget")


def phrase_table(probes):
    rows = []
    names = {"frequency": "Most frequent pair", "two_misses": "Two adjacent misses"}
    for part, d in probes.items():
        assert d["exact_ids"]
        basen, baser = d["data_tokens"], d["original_rounds"]
        rows.append(("ref", [PARTS[part], "Original residual", f"{basen:,}", f"{baser:,}", "0"]))
        for arm, s in d["books"].items():
            rows.append(("", [PARTS[part], names[arm], change(s["events"], basen), change(s["rounds"], baser),
                              f'{s["header_bytes"]:,}']))
    return table(2, "Paired CPU measurements on 96 segments from the second half of each stream. Each dictionary replaces up to 4,096 pairs. Events count model inputs excluding markers. Rounds come from a local n-gram simulator at depth seven. Parentheses are changes from the original for the same sample. Blue means fewer. Header bytes contain the ordered pair list only.",
                 ["Input", "Dictionary criterion", "Events", "Simulated rounds", "Header bytes"], rows, "tab-pairs")


def replay_table(probes):
    rows = []
    for part, d in probes.items():
        assert d["exact_ids"]
        n, r = d["data_tokens"], d["original_rounds"]
        rows.append(("ref", [PARTS[part], "Original", f"{n:,}", f"{r:,}"]))
        for length, arm in d["min_runs"].items():
            rows.append(("", [PARTS[part], f"Replay ≥{length}", change(arm["events"], n), change(arm["rounds"], r)]))
    return table(3, "Matched CPU control. One event replaces 3–16 or 6–16 consecutive correct predictions. The 96 segments are spaced across each entire 4K stream. Parentheses compare with that sample’s original counts. Blue means fewer events or rounds and red means more.",
                 ["Input", "Event rule", "Events", "Simulated rounds"], rows, "tab-replay")


def scenarios(data, probes):
    rows = []
    for s, a in data.items():
        d = probes[s]
        arm = d["books"]["two_misses"]
        event_fraction = arm["events"] / d["data_tokens"]
        round_fraction = arm["rounds"] / d["original_rounds"]
        z = a["zf"] + a["zg"] * event_fraction
        u = a["uf"] + a["ug"] * round_fraction
        stacked_work = a["ug"] * round_fraction * .90 / 1.12
        stacked = a["uf"] + stacked_work
        remaining = 1 - (TARGET - a["uf"]) / stacked_work
        rows.append(("", [PARTS[s], f'{z/60:.1f}', f'{u/60:.1f}', f'{stacked/60:.1f}', f'{remaining:.0%}']))
    return table(4, "Sensitivity calculation in minutes/GB on one H100. Assume GPU zip scales with event count and steady unzip with simulated rounds, at unchanged cost per event or round. The stacked column also assumes a 10% shorter step from GEMMs and 12% higher throughput from windows, independent of the transform. The final column is the further share of remaining steady GPU time that must disappear for 20 minutes. CPU, load, tuning, capture and drain stay at reference cost. These are hypothetical times.",
                 ["Input", "Pairs · zip", "Pairs · unzip", "Pairs + engine · unzip", "Further cut needed"], rows, "tab-scenario")


def december_10():
    data = fast_budget()
    pair = probe_results("phrase_rounds")
    replay = probe_results("replay_events")
    earlier = earlier_draft().split("<p class=box>", 1)[1].split("<script>", 1)[0]
    # Keep historical fragment IDs so the incoming links from 01b continue to work.
    for number in (1, 2, 3):
        earlier = earlier.replace(f"Table {number}.", f"Table A{number}.").replace(
            f">Table {number}<", f">Table A{number}<").replace(f">Table {number} notes", f">Table A{number} notes")
    now = "2026-12-10 23:18"
    wall = {k: sum(WEIGHTS[s]*data[s][k] for s in PARTS)/60 for k in ("z", "u")}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>01c. Which work can a 20-minute archive skip?</title><link rel="stylesheet" href="theme.css">
<style>.scroll{{overflow-x:auto;margin:.7rem 0 1rem}} .scroll table{{margin:0}} .scroll caption{{padding-bottom:.4rem}} .scroll th{{white-space:normal}} p.box{{max-width:none}} .lead li{{margin:.32rem 0}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}} details p,details pre{{max-width:100%}} pre{{white-space:pre-wrap;overflow-wrap:anywhere}} code{{overflow-wrap:anywhere}} summary{{cursor:pointer}} .archived{{border-left:3px solid var(--border);padding-left:1rem}} </style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01c. Which work can a 20-minute archive skip?</h1>
<p class=box><b>Summary.</b> v17.4q-s4k estimates {wall['z']:.1f} minutes to zip and {wall['u']:.1f} minutes to unzip a decimal GB at a weighted compression ratio of 12.14 on one H100. Test packed token pairs first. On two 4K residual streams they removed 23–25% of model inputs and 15–16% of simulated decode rounds. Their archive ratio and GPU time are open. Reaching 20 minutes on prose still needs a larger change. Generated {now} ET.</p>
<ul class=lead>
<li><b>Best new experiment for both directions.</b> Give common pairs a single model step and evaluate them by the verification rounds they eliminate. A frequency dictionary already captured most of the measured benefit. <a href="#tab-pairs">Table 2</a></li>
<li><b>Best chance of preserving ratio.</b> Run the existing integer GEMM work against the current engine. For speculation, train a cheap selector to choose the next candidate from decoder-visible alternatives. Its first test requires only a trace and a timing model. <a href="#selector">Sec. 4.2</a></li>
<li><b>Largest upside.</b> Move unpredictable structured fields into a separate stream on logs. On prose, test whether a small code sent ahead for each text block lets a shallow decoder recover several positions in parallel. Neither idea has a measured GB speedup. <a href="#fields">Sec. 4.1</a> · <a href="#latent">Sec. 4.3</a></li>
</ul>

<h2 id=budget>1. What 20 minutes requires</h2>
<p>The latest plan’s 23:00 ET handoff supersedes the older summary boxes. v17.4q uses the v24w 14-layer integer model, 4,096-token segments, archive-wide copies, splice markers, packed vocabulary, fitted gains, the fused gate and a 480 MB corpus index. The 12 source archives in jobs 2672790–91 round-tripped. The 1 GB times below extrapolate from those runs. The figure weights Wikipedia ¼ and mixed PairLogs ¾. The separate per-agent calculation gives 11.97, 21.7 and 41.1 minutes for v17.4q and essentially ties v17.4. Its per-agent rates depend on scaling the mixed rate. <a href="01b_plan.html#sec-0-1">01b, Sec. 0.1</a> · <a href="01_runs.html#fig-2a">01, Fig. 2a</a> · <a href="01_runs.html#tab-1d">01, Table 1d</a></p>
{time_table(data)}
<p>Zip is about 96–98 seconds over budget. Gain fitting takes 56–66 seconds, so removing all of it alone still misses. Unzip is a different problem. Prose needs about 260k committed tokens/s against 103k measured. PairLogs needs about 274k against 132k. Assuming a uniform 2× improvement in steady throughput would still leave prose above 24 minutes. <a href="#tab-budget">Table 1</a></p>
<p>The 01b plan already budgets an 8–12% unzip time reduction if in-graph GEMMs close part of their throughput gap. Shorter mix_s10 windows gave 12–13% more steady tokens/s <em>before</em> healing, with ratio losses of 2.4% on prose and 4.5% on PairLogs. Keep the corpus index and fused gate in the control arm. The healed v25k4 test subsequently lost 7.2% in steady unzip on both sets despite nearly equal ratio (job 2672797). At 2,500 healing steps, v26s10 with K8 evaluation was +2.66% in bits versus v24w at 4K (fd83fc4). That is a model evaluation. The final windowed K8 archive still needs a same-job test of ratio and wall time. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>

<h2 id=pairs>2. Spend each model step on more than one token</h2>
<p>The archive already hoists long reversible JSON strings, tokenizes, and takes long copies across files (64-token far and 192-token near thresholds). Short phrases remain. If two adjoining tokens each end a speculative chain, putting both in one codeword can remove a serial decision. Folding an easy continuation often saves a zip row while leaving the same difficult token at the end of the chain. On earlier PairLogs data, 4,096 BPE merges removed 28.4% of tokens but only 7.1% of misses. <a href="00_blog_post.html#sec-3">00, Sec. 3</a> · <a href="02_finetune_qwen_log_compression.html#tab-17">02, Table 17</a></p>
{phrase_table(pair)}
<p>The extra gain from scoring adjacent misses instead of frequency was only about 0.5 percentage points of original rounds on enwik8 and 1 point on PairLogs. Start with frequency as the control. The larger opportunity is representing two tokens per event. CPU packing and expansion recovered every sampled ID, including marker positions. The local simulation has no corpus index, row budget, GPU costs or trained phrase probabilities.</p>
<details><summary>Sampling, simulator and header accounting</summary><p>Both inputs use cached 32 MiB streams after the GB copy parse, divided at their original 4K boundaries. Build each dictionary from 256 evenly spaced segments of its first half. Greedily replace nonoverlapping pairs on 96 evenly spaced segments of its second half. An ordered array of little-endian uint32 pairs compressed with zlib gives the header sizes. This is a within-archive adaptation test. Cross-file transfer and the cost of discovering pairs on zip require separate measurement.</p><p>After a splice or segment boundary, reset the local predictor. Otherwise take the most recent follower of the longest available suffix of length 4, 2 or 1. A simulated round commits up to seven correct guesses then one actual token if present. Rerun that predictor on the new event alphabet. Compression ratio and archive wall times require a model trained to assign probabilities to the events. <a href="../data/benchmarks/phrase_round_probe.py">Pair probe</a> · <a href="../data/benchmarks/replay_event_probe.py">Simulator and inverse</a></p></details>
<p><b>First trainable version.</b> Freeze a shared 1,024- or 4,096-pair dictionary learned on training documents. Keep original literal IDs and add one ID per pair; expand to original IDs before applying the existing copy list and detokenizer. Pack only inside an original segment, never across a marker, copy splice or file boundary. Preserve original positions for expansion and test event-index versus original-index RoPE. Encode the original segment lengths and marker coordinates or supply the converted offsets explicitly. A literal-only format remains available per archive.</p>
<p>Initialize phrase inputs from both constituent embeddings and add trainable phrase output rows. On training data apply the actual 4K parse, packed mask, integer quantization and marker rule. Minimize total event negative log-likelihood per original byte. Distill the old model by scoring a phrase’s constituent sequence under the old causal model. Overlapping spellings make raw sequence probabilities an auxiliary target; the new code must learn a normalized event distribution over the canonical parse. Compare equal training tokens and a same-data literal-only heal. Pack only active IDs in the output head. Further tries can extend the highest-value pairs to triples or add a few per-archive phrases with compositional embeddings; charge their dictionary, model load, discovery and inference.</p>
<details class="more fail"><summary>Folding already-correct n-gram runs had little effect on simulated rounds</summary>
{replay_table(replay)}
<p>The length is the replay command. The inverse makes each next prediction using only the IDs it has reconstructed. It updates the predictor inside the command. With minimum length three, PairLogs lost 31% of its events but used 0.8% more simulated rounds. At length six it saved 1.4% of rounds. Defer this variant for unzip. Fixed aligned copy-with-edits also covered only 0.021% of enwik8 and 0.220% of PairLogs residual tokens in the earlier screen. <a href="#tab-replay">Table 3</a> · <a href="#tab-3">Table A3</a></p></details>

<h2 id=arithmetic>3. The gap after pair packing</h2>
{scenarios(data, pair)}
<p>Under these assumptions the weighted mix lands near 17.5 minutes zip and 34.3 minutes unzip with pairs alone. The zip result leaves roughly 2½ minutes for new work, including a larger head and packing. Even with both proposed engine gains the weighted unzip estimate is about 28.3 minutes. Count only marginal gains measured after packing: changing the event distribution can change acceptance, attention traffic, packed head width and slot occupancy. On prose the last step to 20 minutes would need to remove another 42% of steady work. <a href="#tab-scenario">Table 4</a></p>

<h2 id=designs>4. Three ways to remove the remaining work</h2>
<h3 id=fields>4.1 Send variable fields before modeling the surrounding text</h3>
<p><b>Highest potential on structured logs.</b> In two otherwise identical tool records, a timestamp, changing path component or request ID can break both a long copy and an n-gram run. Split the record into a byte-exact template and typed slots. Encode timestamp deltas, counters, repeated path prefixes and high-entropy hex or base64 payloads with separate simple coders. Repeated skeletons can then produce a single long copy despite different values. Keep free text in the LLM stream. Give it a small embedding of the field type, length bucket or repeated-value ID at the hole so the next word still has context. The decoder reads the field columns first, sees exactly those features, then reconstructs the original record in order.</p>
<p><b>Cheap falsifier.</b> Start with two arms on the same records. One moves just the variable byte spans after the current parse. The other extracts slots before global dedup so long skeleton copies can emerge. Compare <em>incremental</em> residual tokens, verified rounds and excess bits in the next 16–32 tokens after every hole. Old splice measurements found about 16 bits of context damage per hole in one setting. Count all template definitions, value bits, variant spellings, escape maps, positions and headers. Preserve field order, leading zeros, case, whitespace and escape spelling; use a raw literal whenever parsing cannot invert the original bytes. Hash both intermediate bytes and final output. Small records with little reuse may cost more than they save. <a href="01b_plan.html#h-tab-57">01b, Table H57</a> · <a href="../ilogs/hoist.py">Current JSON hoist</a></p>
<p>Rank candidate field families by baseline GPU milliseconds avoided per additional archive bit. Measure overlap with the packed-pair arm on the surviving stream. Keep a field family if the learned, deployable rule saves ≥10% end-to-end unzip on a held-out log type within 1% ratio loss; report prevalence on the other three primary types. Prose with few such fields will still need a different route.</p>

<h3 id=selector>4.2 Train for the speculator’s actual decisions</h3>
<p>The range decoder recovers a fixed next token from the archive. Given a fixed prefix and proposal, agreement depends only on whether that proposal equals the source token. Raising its probability in the verifier changes coding bits but cannot turn a wrong guess into a hit. Fine-tuning helps speed when it changes the <em>proposal, row allocation or representation</em>. The existing index illustrates the distinction: 10–13% more accepted drafts translated to only 2–3% more steady tokens/s. Earlier dense draft heads also cost more to run than they saved. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a> · <a href="02_finetune_qwen_log_compression.html#sec-6-5-2">02, Sec. 6.5.2</a></p>
<p><b>First screen.</b> Log each actual round start, including the first mismatch, under v17.4q. Record the candidate IDs from the in-archive, CPU and corpus chains, their agreement, prefix length, current gate allocation and the original source ID. Ignore duplicates. Replay the current gate and an oracle that chooses only among available candidates at each reachable depth with the same total verified rows. Compare committed tokens/s using the measured graph cost at each row count. This gives the selector’s ceiling. Keep documents and entire sessions disjoint when building indices, fitting the selector, calibrating it and testing. Freeze external index order and check for train/eval overlap.</p>
<p><b>Training arm.</b> Freeze the coding trunk first. Fit a tiny candidate-rank or stop head from the last <em>committed</em> hidden state, cheap prefix features, candidate IDs and match provenance. Later depths may see draft-prefix features but never the target position’s verified hidden state. Train on 4K post-dedup streams and re-collect round starts after changing the policy. Weight a correct choice by downstream prefix survival and measured cost of wasted rows. Compare against the existing calibrated mixer and the same features without the hidden state. Fuse scores into the current gate. A frozen trunk and unchanged integer CDF should reproduce identical archive bytes; new encoder work is zero for a decoder-only selector.</p>
<p>Only if training the selector alone leaves an actionable gap, add a small auxiliary ranking loss to the trunk’s true-token coding loss, optionally distilling the old distribution on literal and miss-heavy contexts. Sweep its weight against zero and validate the integer archive ratio including gains. Any changed trunk gets a new fingerprint. A proposed gate is ≥5% steady improvement in a paired H100 run, faster GB wall time, and ≤1% ratio loss on every primary input. With gate_k=1 the verifier budgets about one extra row per live slot at full occupancy. Even a perfect selector at that budget commits at most about two tokens per full slot-step. For scale, the rate runs averaged 0.31 and 0.63 accepted drafts per live slot-step on prose and PairLogs over the whole run. Moving from 1.31 or 1.63 committed tokens to two at unchanged cost would buy about 1.53× or 1.23×. Check steady-only counters before using these ceilings for a forecast. This is an incremental unzip bet.</p>

<h3 id=latent>4.3 Send a short code for a block, then decode its positions together</h3>
<p><b>Largest possible gain on prose, least certain ratio.</b> Let zip choose a discrete code for a block of four or eight residual tokens. Transmit one stream of these codes first with a causal model. Unzip can now compute a contextual representation of <em>all decoded block codes</em> in parallel, including the code on the right of a gap. For each within-block offset, a shallow conditional head predicts its original token from those representations. Use independent entropy streams across offsets and batch across blocks. The expensive serial sequence shrinks by the block size. A block code costs bits, but it can convey exactly the information that a frozen, stale hidden state lacked in the earlier group pilot.</p>
<p>For a deterministic code <i>Z=f(X)</i>, an ideal coder satisfies <i>H(Z)+H(X|Z)=H(X)</i> for block <i>X</i>. The price of independently predicting positions is their remaining conditional dependence, plus model error and framing. This makes a quick test possible. Try a small explicit code (shape or token class) and a learned codebook with 16 or 256 entries. Compare the measured cost of the transmitted codes plus conditional tokens against the original coder. An oracle seeing the original block may <em>select</em> its code on zip; every bit of that selection must travel. Train and evaluate with decoded discrete codes only. If independent offsets cost too many bits, permit one refinement pass that also sees the first recovered offsets, then charge its latency.</p>
<p>Time code selection on zip, causal code decoding, parallel context scoring, heads, range streams and buffer movement at realistic batch sizes. At four tokens per block, a code update costing one baseline committed token consumes 25% of steady compute before local work. Prose allows about 39.5% in total, leaving about 14.5% for everything else under this illustrative cost assumption. Start with a rate-only pilot at two block sizes and an integer kernel cost probe; require a point within 3% ratio loss and both wall-time budgets before extending training. The old group pilot’s best B2 arm used 1.87×/2.10× the teacher’s bits on agent/syslog; rerunning its frozen decoder would spend the budget on an already measured failure. <a href="#tab-budget">Table 1</a> · <a href="../data/benchmarks/results/group/NOTE.md">Group pilot</a></p>

<h2 id=release>5. What to run and when to stop</h2>
<ol>
<li><b>Replay before training.</b> Replace the local probe with v17.4q’s real gated CPU/GPU/index candidates. Test frequency pairs, miss-selected pairs, literal-only and one typed-field family on identical files. Log committed originals per verification row, round time, GPU occupancy and costs of the transformed head. Stop a preprocessing arm if it cannot plausibly save 10% GPU zip or unzip after its CPU cost. Screen the selector with its oracle before giving it a training job.</li>
<li><b>Measure ratio on archives.</b> Use per-corpus ratio = original bytes / full archive bytes, including dictionaries, field lanes, gains, restarts and any archive-trained parameters. Compare against v17.4q on matching documents. Report the 0%, 1% and 3% relative-loss frontiers, and show every dataset separately. A 1% ratio loss allows 1.0101× as many bits; a 3% loss allows 1.0309×. Prefer the smallest loss for the same minutes. Count changed model weights and index bytes separately as shared deployment costs, plus cold-load time. Changed formats need versioned integer CDFs and an independent CPU decoder.</li>
<li><b>Bank marginal gains.</b> Use the same one-H100 job, CPU allocation, model state and input order for baseline and candidate. Run interleaved ABBA pairs on the 64 MiB rate cuts. Measure zip and unzip separately, warm and cold, actual archive ratio, original-byte SHA, load, preparation, gain fitting, GPU time, drain and peak memory. Verify byte-identical archives for proposal-only changes. For new formats require original-byte equality and same-format batch-invariant CPU/CUDA test vectors (including markers, resets, Unicode, added tokens and short tails); check Metal exactness on promoted versions.</li>
<li><b>Test a real GB.</b> Publish estimated and measured times separately. Time a distinct 10⁹-byte workload from the three agent types and a disjoint 1 GB Wikipedia source with provenance, avoiding repeated enwik8. Keep enwik8, held-out syslog and held-out agent as separate checks. Publish the equal-type weighted result, the worst type and actual per-type times wherever there is enough data. Describe a mixed 20-minute result as such; a per-type claim requires both directions at or below 1,200 s for each input at the stated ratio.</li>
</ol>
<details class=archived><summary>Earlier 01c draft · 18-layer reference and original proposals (historical)</summary>
<p>The following draft predates the group-model and segment-router evaluations. The router oracle missed its 20% time-saving gate at 3% ratio loss across workloads. The current priorities are above. Original section links are preserved. <a href="../data/benchmarks/results/router/NOTE.md">Router oracle</a></p>
<p class=archived><b>Earlier summary.</b> {earlier.replace('<b>Summary.</b>', '', 1)}</details>
<details><summary>Computational cost</summary><p>The new probes used one CPU process per script. They packed and expanded token IDs without training or running an archive coder. Additional H100 node-hours were zero; MFU and timed GPU zip/unzip do not apply. Per-arm CPU transform and inverse seconds are recorded in the result JSONs. Jobs 2672790–91 provide the existing GPU baseline. The scenario rows are arithmetic only.</p></details>
<details><summary>Reproducibility</summary><pre>In ~/misc/ilogs use the handoff in reports/01b_plan.html (de30afb, plus K4 and K8 updates 2729e2e and fd83fc4), reports/01_runs.html Fig. 2a and Table 1d, and report 02 Table 17. Check the main-session history against the report if needed. Use .venv/bin/python and existing /data20/chandan.singh/runs/specx/streams/{{enwik8,pairlogs}}_32_4096.npz.
Run data/benchmarks/replay_event_probe.py and data/benchmarks/phrase_round_probe.py. Read their per-set results in data/benchmarks/results/{{replay_events,phrase_rounds}}. Verify exact ID recovery and compare event and simulated round counts with each arm’s own sample.
Run .venv/bin/python ilogs/report_01c.py to regenerate this report and the report index. For v17.4q-s4k use t1_* from job 2672791 and rate_* under 80 MB from 2672790 in data/benchmarks/results/v15_gb/bench.jsonl, arm gb64/192/marker/gains. Use long_bench_table.gb_estimate at 10⁹ bytes. Weight enwik8 ¼ and PairLogs ¾. Hold non-GPU costs fixed for the 1,200 s budget and scenario arithmetic. Treat corpus coverage, simulated rounds, ratio and GPU wall time as distinct quantities.</pre></details>
<script>function reveal(){{let e=document.getElementById(location.hash.slice(1));if(e){{for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}}}}addEventListener('hashchange',reveal);if(location.hash)reveal()</script>
</body></html>"""


CURRENT = "ilogs-gpu-v17.6-s4k"
CURRENT_ARM = "gb48/128/marker/gains"


def current_data():
    rows = [json.loads(line) for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines()]
    times, probes = {}, {}
    for part in PARTS:
        for key, job in (("rate", "2673937"), ("t1", "2673936")):
            name = f"{key}_{part}"
            hits = [r for r in rows if r["job"] == job and r["version"] == CURRENT and r["set"] == name
                    and r["arm"] == CURRENT_ARM and r["segment"] == 4096 and r["bytes"] < 80_000_000]
            assert len(hits) == 1 and hits[0]["roundtrip"]
            row = hits[0]
            probe = json.loads((RESULTS / "event_bank" / f"{name}.json").read_text())
            assert probe["input_bytes"] == row["bytes"] and probe["residual"] == row["stats"]["residual"]
            assert probe["arms"]["shipped"]["events"] == row["stats"]["events"]
            assert all(a["exact_ids"] for a in probe["arms"].values()) and probe["rank_probe"]["exact_ids"]
            probes[name] = probe
            if key == "rate":
                rate = row
        z, u, p = historical_estimate(row, rate)
        times[part] = dict(z=z/60, u=u/60, work=p["unzip_steady"]/60,
                           other=(u-p["unzip_steady"])/60, zip_work=p["zip_gpu"]/60,
                           ev=row["stats"]["events"] * 1e9/row["bytes"])
    return times, probes


def cost_budget(times):
    rows = []
    for part, label in [*PARTS.items(), ("mix", "Weighted mix")]:
        a = times.get(part)
        if part == "mix":
            a = {k: sum(WEIGHTS[s]*times[s][k] for s in PARTS) for k in times["enwik8"]}
        keep = (20 - a["other"]) / a["work"]
        rows.append(("mean" if part == "mix" else "", [label, f'{a["z"]:.1f}', f'{a["u"]:.1f}', f'{a["other"]:.1f}',
                    f'{1-keep:.1%}', f'{a["ev"] / (60*(20-a["other"]))/1000:.0f}k']))
    return table(1, "Estimated minutes per decimal GB on one H100. Other unzip time includes load, capture, CPU work and drain. Required savings apply to steady GPU time alone if those other costs stay fixed. The last column gives the required committed pair events/s. Mix weights are ¼ enwik8 and ¾ mixed PairLogs.",
                 ["Input", "Zip", "Unzip", "Other unzip", "Steady time to remove", "Target events/s"], rows, "budget-176")


def screen_tables(probes):
    banks, ranks = [], []
    labels = {"shipped": "Shipped 4,096", "chosen": "Archive selects 4,096", "entire_pool": "Enable all 65,536"}
    for part, name in PARTS.items():
        p = probes["rate_" + part]
        base = p["arms"]["shipped"]
        for mode in labels:
            a = p["arms"][mode]
            def cell(k, nice):
                val = nice(a[k])
                if mode == "shipped":
                    return val
                d = a[k]/base[k]-1
                return f'{val} <span class="dd {"pos" if d < 0 else "neg"}">({d:+.1%})</span>'
            banks.append(("ref" if mode=="shipped" else "", [name, labels[mode],
                         cell("events",lambda v:f"{v/1e6:.2f}M"), cell("sim_rounds",lambda v:f"{v/1e6:.2f}M"),
                         cell("active_ids",lambda v:f"{v:,}"), f'{a["vocabulary_record_bytes"]:,}']))
        rp = p["rank_probe"]
        c = rp["label_counts"]
        n = sum(c)
        ranks.append(("", [name, f"{n:,}", f"{c[1]/n:.1%}", f"{1-c[0]/n:.1%}", f"{8*rp['deflate_bytes']/n:.2f}",
                            f"{p['cached_contexts']['2']/n:.1%}", f"{p['cached_contexts']['3']/n:.1%}"]))
    t2 = table(2, "CPU parsing of the 64 MiB rate cuts. Each cell in parentheses compares with the shipped dictionary on the same input. Blue means fewer events, rounds or active head columns. Rounds simulate a local depth-seven verifier. Mask bytes are the serialized active-vocabulary payload. Archive ratio and GPU time require trained pair rows.",
               ["Input", "Pair vocabulary", "Events", "Sim. rounds", "Active IDs", "Mask bytes"], banks, "bank-176")
    t3 = table(3, "CPU probes on 96 evenly spaced 4K segments per rate cut, using shipped pair events. Top 1 and top 4 are observed next-event coverage. Label bits/event charges a separate DEFLATE stream per segment for the rank or escape label only. Last two columns give the share of event endings whose exact suffix occurs in a frozen 65,536-entry table of that order.",
               ["Input", "Events", "Top 1", "Top 4", "Label bits/event", "2-event cache", "3-event cache"], ranks, "hits-176")
    return t2, t3


def frontier(times, probes):
    rows = []
    for s, label in PARTS.items():
        a, p = times[s], probes["t1_"+s]["arms"]
        events = p["chosen"]["events"] / p["shipped"]["events"]
        rounds = p["chosen"]["sim_rounds"] / p["shipped"]["sim_rounds"]
        z = a["z"] - a["zip_work"]*(1-events)
        u = a["other"] + a["work"]*rounds
        after = a["work"] * rounds * .92
        coverage = (1 - (20-a["other"])/after)/.8
        rows.append(("", [label,f"{z:.1f}",f"{u:.1f}",f'{a["other"]+after:.1f}',f"{coverage:.0%}"]))
    return table(4, "Sensitivity in min/GB. Pair zip scales GPU scoring by the event fraction on the Table 1 input files. Pair unzip scales steady work by the simulated round fraction at unchanged step cost. The next column also assumes 8% less steady work from fusion. The last column asks how much of the remaining GPU time a new path must cover if it eliminates 80% of the time it covers. Fixed overhead stays at baseline throughout.",
                 ["Input", "Pair zip", "Pair unzip", "Pair + fusion unzip", "Work new path must cover"], rows,"frontier-176")


def cdf_results():
    rows, rate_notes = [], []
    for name, label in (("rate_pairlogs","PairLogs"),("rate_enwik8","enwik8")):
        r = json.loads((RESULTS/"selector_hints"/f"cdf_{name}.json").read_text())
        rate_notes.append(f'{label} had {r["events"]:,} events from {r["documents"]} documents and {r["segments"]} segments. Reordering changed their combined payload by {r["new_bytes"]-r["old_bytes"]:+,} bytes')
        for scope, scope_label in (("all","All eligible starts"),("allocated","v18 assigned ≥1 row")):
            for margin in (0,0.05,0.10):
                d = r["stats"][f"{scope}_{margin:.2f}"]
                n = d["n"]
                base, new = d["v18_hits"]/n, d["new_hits"]/n
                rows.append(("",[label,scope_label,f"{margin:.2f}",f"{base:.1%}",
                                 f'{new:.1%} <span class="dd {"pos" if new>base else "neg"}">({100*(new-base):+.1f} pp)</span>',
                                 f'{d["rescued"]:,} / {d["spoiled"]:,}',f'{d["runner_up_rescues"]:,}',
                                 f'{d["shuffled_code_hits"]/n:.1%}']))
    result = table(7,"First proposed event matching the source at the actual saved v18 step starts. A cheap table estimates the widths of two canonical candidate intervals from suffix length and source distance. A guard of 0.05 subtracts five percentage points from each usable edge. Elsewhere the policy keeps v18’s original proposal. Δ is percentage points versus v18. Rescue/spoil counts are swaps from wrong to right and right to wrong. The last column permutes the code positions within each sampled stream while keeping estimated masses and the existing proposal. Every document’s width estimates were fitted on other documents of the same rate cut.",
                   ["Set","Starts","Guard","v18 hit","With code position (Δ)","Rescued / spoiled","Runner-up rescues","Shuffled position"],rows,"hint-cdf-real")
    return f"""<h3 id="hint-cdf-trace">6.5 What the code position reveals on actual v18 events</h3>
<p>We ran the standard v18 archive preprocessing, packed vocabulary and gain fitting, then scored true and candidate integer bounds with the same verifier. For 160 sampled segments per set we actually encoded the original intervals and the permuted intervals, read the latter’s native range windows, and checked the true event against its new interval at every position. The CDF reordering preserved each symbol width. {". ".join(rate_notes)}. These are range payloads for the sampled segments. The test did not time a complete reordered archive decoder. <a href="../data/benchmarks/hint_cdf_probe.py">CDF experiment</a></p>
{result}
<p>A correct first proposal can still hit the same next mismatch as v18. The closed-loop span experiment in <a href="#hint-live">Table 6</a> illustrates how much of a one-step gain can disappear. For the next H100 test, use the code position to <em>withdraw</em> unpromising rows as well as to select the runner-up. First compare the three gate sizes on identical reordered archives and publish events per step, milliseconds per step and the true output hash. Train depth-two predictions only if the first-event policy buys throughput after these costs. <a href="../data/benchmarks/results/selector_hints/cdf_rate_pairlogs.json">PairLogs results</a> · <a href="../data/benchmarks/results/selector_hints/cdf_rate_enwik8.json">enwik8 results</a></p>"""


def live_hint_test():
    folder = RESULTS / "selector_hints"
    labels = {"v18":"v18 default", "all":"Every eligible run ≥8", "one_pct":"At most 1% ratio loss", "zero_loss":"Zero ratio loss"}
    rows, payments, modes = [], [], []
    for part, label in (("pairlogs","PairLogs"),("enwik8","enwik8")):
        result = json.loads((folder / f"live_rate_{part}_64.json").read_text())
        by_floor = {t["min_original_bits"]: t for t in result["trials"]}
        sample = result["decode"]
        base = [r["unzip_s"] for r in sample if r["arm"] == "v18"]
        assert len(base)==2 and all(r["roundtrip"] for r in sample)
        baseline = sum(base)/len(base)
        ratio0 = result["input_bytes"]/result["base_bytes"]
        screen = result["baseline_zip_s"]+result["screen_extra_zip_s"]
        for kind, cutoff in result["selected"].items():
            if kind=="v18":
                rows.append(("ref",[label,labels[kind],f"{ratio0:.3f}×",f'{result["baseline_zip_s"]:.1f}',
                                      f"{baseline:.1f}",f"{min(base):.1f}–{max(base):.1f}","–","yes"]))
                continue
            if cutoff is None:
                rows.append(("",[label,labels[kind],"v18 fallback",f"{screen:.1f}",f"{baseline:.1f}",
                                 "same archive","0%","yes"]))
                continue
            record = by_floor[cutoff]
            actual_kind = next(k for k,v in result["selected"].items() if v==cutoff)
            repeats = [r["unzip_s"] for r in sample if r["arm"]==actual_kind]
            assert len(repeats)==2
            mean = sum(repeats)/len(repeats)
            dt = 100*(mean/baseline-1)
            dr = 100*(record["ratio"]/ratio0-1)
            speed_color = "pos" if dt<0 else "neg"
            rate_color = "pos" if dr>0 else "neg"
            rows.append(("",[label,labels[kind],f'{record["ratio"]:.3f}× <span class="dd {rate_color}">({dr:+.2f}%)</span>',
                             f"{screen:.1f}",f'{mean:.1f} <span class="dd {speed_color}">({dt:+.1f}%)</span>',
                             f"{min(repeats):.1f}–{max(repeats):.1f}",
                             f'{record["covered"]/result["events"]:.1%}',"yes"]))
        all_runs = by_floor[0]
        replay = json.loads((folder/f"rate_{part}.json").read_text())["policies"]["copy8"]
        assert replay["covered"]==all_runs["covered"]
        credit = result["base_bytes"]+all_runs["map_bytes"]-all_runs["bytes"]
        recovered_bpe = 8*credit/all_runs["covered"]
        required_bpe = 8*replay["side_bytes"]/replay["covered"]
        size_with_ranks = all_runs["bytes"]-all_runs["map_bytes"]+replay["side_bytes"]
        payments.append(f"{label} recovered {recovered_bpe:.2f} bits per covered event against {required_bpe:.2f} needed with rank commands")
        modes.append(f'{label} would give {result["input_bytes"]/size_with_ranks:.3f}× ({100*(result["base_bytes"]/size_with_ranks-1):+.2f}%)')
    grid = table(6, "Closed-loop archive test on the 64 MiB rate cuts, one H100 per job. Both arms use default v18 4K speculation throughout. Zip is wall seconds for one standard model score plus, for the new format, discovering matches and constructing all eight alternatives. Each unzip is the mean and range of two full decodes in one job. The baseline appears first and last. Parentheses compare with that set’s baseline. All metadata, source offsets and framing are charged. Exact checks compare every recovered input. Model load excluded.",
                 ["Set","Archive","Ratio (Δ)","Zip s","Unzip s (Δ)","Range, s","Events covered","Exact"],rows,"hint-live")
    return f"""<h3 id="hint-h100">6.4 What survives a live comparison with default v18?</h3>
<p>Zip ran the normal v18 score once and retained its true integer intervals. A command records a gap, length and backward distance so the GPU can fetch the known events as soon as the decoder reaches them. Positions stay in the transformer history. Their original arithmetic intervals are removed. The decoder gives earlier source events full-width intervals at these positions, reprioritizes the existing draft rows and decodes ordinary literals normally. All token, marker and KV positions advance as in v18. The prototype still computes logits at known positions. Every decode constructed the lookup table from the archive and previously recovered events. <a href="../data/benchmarks/v18_hint_bench.py">H100 benchmark</a> · <a href="../data/benchmarks/hint_gate.patch">Opt-in gate hooks</a></p>
{grid}
<p>The one-step result overstates the closed-loop benefit. In a replay, a baseline can visit several positions inside the same difficult run, and each recorded start can earn credit for the remaining suffix. In a live decode the first jump removes later opportunities. Real launches, map inflation, synchronization and drain are included here. On PairLogs v18 accepted about 0.418 extra events per slot-step. The full run map accepted about 0.457. Its larger headline replay difference was computed on v18’s original starts.</p>
<p>The credit for dropping all covered intervals can be measured exactly in bytes by subtracting the literal-only body from the baseline. {". ".join(payments)}. Using the shorter rank maps from <a href="#hint-results">Table 5</a> and the measured literal-only body, {" and ".join(modes)}. These last ratios price the rank representation. The timed GPU decoder used explicit distances.</p>
<details><summary>Candidate selection and time accounting</summary><p>The full map chooses the first available non-overlapping match of 8–32 events. Zip also tries requiring at least 2, 4, 6, 8, 12, 20 or 32 original teacher bits for a span. Under each byte budget it picks the qualifying archive covering the most events. It emits the original v18 format if no map qualifies. Every tested new archive has a distinct signature and a compressed command stream before the literal payload. Candidate zip time includes the entire search and producing the original for fallback. The eight candidate settings reuse the same model scores. Zip had one timing per set. The two timed decodes of each unique archive reuse a loaded model and rebuild the lookup table, range streams and graphs. First-use compilation may affect the first visit. Absolute input sizes, step counts, steady and drain times, hashes and each price threshold are in the per-set results. <a href="../data/benchmarks/results/selector_hints/live_rate_pairlogs_64.json">PairLogs H100 result</a> · <a href="../data/benchmarks/results/selector_hints/live_rate_enwik8_64.json">enwik8 H100 result</a></p></details>"""


def encoder_hints():
    folder = RESULTS / "selector_hints"
    runs = [json.loads((folder / f"rate_{part}.json").read_text()) for part in ("pairlogs", "enwik8")]
    smoke = json.loads((folder / "interval_check.json").read_text())
    sources = [run["policies"] for run in runs]

    def gain(value):
        color = "pos" if value > 0 else "neg"
        return f'<span class="dd {color}">{value:+.1f}%</span>'

    policies = [("control","Current gate"),("region128","One priority bit per 128 events"),
                ("sample_truth128","Same bit chosen from replay truth¹"),
                ("copy24","Run ≥24"),("copy16","Run ≥16"),("copy12","Run ≥12"),
                ("copy8_first","Run ≥8, first source only"),("copy8","Run ≥8, either source"),
                ("copy4","Run ≥4, either source")]
    rows = []
    for policy, label in policies:
        cells = [label]
        for base in sources:
            p = base[policy]
            if policy == "control":
                cells += ["reference", f'{p["ratio"]:.3f}×', "–"]
                continue
            delta = p["ratio_loss_pct"]
            price = 8*p["side_bytes"]/p["covered"] if "covered" in p else None
            cells += [gain(p["gain_pct"]), f'{p["ratio"]:.3f}× <span class="dd neg">(−{delta:.2f}%)</span>',
                      "–" if price is None else f'{price:.2f}']
        rows.append(('ref' if policy == "control" else '',cells))
    grid = table(5, "Stored hints on the two 64 MiB rate cuts. Each replay has 2,007 slots and 2,007 extra verification rows per sampled step. Δ events is the change in committed events at those same round starts. Ratio charges the full serialized map alongside the existing archive. Δ ratio is relative to the control. Bits/event is the average original payload the map would have to replace per covered event to break even, before changes in range termination. Blue marks gains and red marks losses. ¹Uses the same sample to choose and evaluate each bit.",
                 ["Hint","PairLogs Δ events","PairLogs ratio (Δ)","Bits / covered event","enwik8 Δ events","enwik8 ratio (Δ)","Bits / covered event"], rows, "hint-results")
    return f"""
<h2 id="encoder-hints">6. Where should zip tell unzip to speculate?</h2>
<p>The default short-window <b>v18</b> uses 4,096-event segments, seven draft positions, the GPU n-gram drafter, eight CPU draft workers and a shared budget of one extra row per active slot. Its version configuration equals <code>v17.6-s4k</code> field for field. Every gain in <a href="#hint-results">Table 5</a> is incremental over that speculative gate, with the same rows. The separate high-ratio v18 long-window model uses different weights and has no pair dictionary. The cited 4K figure estimates <b>17.6 min zip and 28.4 min unzip per decimal GB at 11.77×</b> on one H100 under the figure’s weighting. Twenty minutes requires 42% higher end-to-end unzip throughput. Even granting 31% higher throughput to <em>every second</em> of that mix would give 21.7 minutes. The actual selector oracle achieved that gain only in a steady PairLogs replay. A faster gate can help, but a plan for 20 minutes also needs to eliminate work per recovered event. <a href="01_runs.html#fig-2a">01, Fig. 2a</a> · <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>
<p>The existing traces distinguish two uses for an encoder hint. For PairLogs and enwik8 respectively, choosing the better of the GPU and CPU chains under the gate’s scoring rule projected +2.8% and +5.0% steady throughput. Keeping the chosen chain and perfectly allocating rows gave +22.7% and +10.8%. Doing both gave +31.0% and +16.3%. Adding 50% more rows slowed measured throughput. A hint should preferably free a row for another stream, identify several correct rows at once, or let the decoder run a cheaper step. <a href="../data/benchmarks/results/selector/rate_pairlogs.json">PairLogs selector replay</a> · <a href="../data/benchmarks/results/selector/rate_enwik8.json">enwik8 selector replay</a></p>
<h3 id="hint-runs">6.1 Send the start of a recoverable run</h3>
<p>Zip sees the original event sequence after fields, copies and token pairs. At each position, reconstruct the two most recent distinct followers of a matching suffix, scanning three-event suffixes first, then two, then one. Each candidate points at an earlier occurrence whose following events are already available to unzip. Zip compares up to 32 events from each continuation with the actual input. If the longer match passes the length threshold, it writes the gap from the previous command’s end, the length and the candidate rank. A single runner-up choice can recover the following phrase. Restart lookup at each splice and segment boundary. An instruction never refers beyond the already decoded prefix. <a href="../data/benchmarks/selector_hint_probe.py">Probe source</a></p>
{grid}
<p>Against the already-speculating gate, the eight-event arm increased committed PairLogs events from 980,790 to 1,120,013 over the same sampled steps. On enwik8 the counts were 1,091,968 and 1,142,011. A useful control is lowering the gate budget with zero hint bytes. In same-job H100 tests (2675353), the full PairLogs cut took 95.8 s on average at k=1 and 93.8 s at k=0.75. On enwik8, k=0.5 took 139.5 s versus 147.1 s at k=1, both averaged over two complete decodes. A deployable hint should beat a well-tuned gate at matched ratio as well. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>
<p>At a minimum of eight events, the two-source map covered <b>14.5%</b> of PairLogs events and <b>4.7%</b> of enwik8 events. The runner-up supplied 24.7% and 31.3% of commands. Removing it still gave +13.0% and +4.0% committed events at the sampled steps. Knowing the exact start and extent buys most of the gain. A regional predictor that boosted rows in the more repetitive half of 128-event regions actually lost 1.9% and 0.7%. Even selecting the bit from the observed errors at the same sampled positions gave only +3.6% and +2.0% with this rule. <a href="#hint-results">Table 5</a></p>
<p><b>Use the command as payload.</b> On PairLogs the length-eight map cost 176,775 bytes and recovered 1,631,265 events. Omitting their ordinary range codes breaks even if they averaged over <b>0.87 bits/event</b>. On enwik8 the corresponding threshold is <b>1.08</b>. Easy continuations can be cheaper than this. Keep all events in the transformer’s original history, feed a known run through causal prefill, write its KV state, and retain the boundary logits needed for the next literal. Inside the run omit its token intervals and, where possible, its vocabulary projection and CDF. Bucket known spans across streams so prefill still fills the GPU. The advisory replay retains the original payload. The live implementation measured in <a href="#hint-live">Table 6</a> omits covered codes and verifies within the existing seven-position gate. Bulk prefill beyond seven positions remains a proposal.</p>
<p><b>First implementation.</b> During the usual teacher-forced zip pass, collect the existing integer bounds once. Finish both the baseline stream and the literal-only stream from them, including the entire command map, segment framing and termination. Select commands by avoided rounds per <em>net</em> bit, using longer matches and costly first wrong guesses as candidates. Compare final encoded lengths after selection. Return the ordinary archive if the complete new archive is larger under a zero-loss budget. At decode, validate offsets, rank, source availability and boundaries before expanding a command. Only a versioned segment-local lookup can reconstruct payload. The existing concurrent cross-stream GPU drafter can still make advisory proposals.</p>
<details><summary>Replay construction, negative controls and cost</summary><p>We rebuilt all packed events and checked every valid logged truth ID across the recorded depth against the reconstructed stream. We decoded the serialized run maps and checked every recovered span. They use a five-byte signature/threshold, unsigned variable-length gaps, a joint length/rank byte and DEFLATE. The fixed-bit regional map has a five-byte prefix and one bit per region including segment tails. A run gives priority to its remaining certified rows when a recorded step starts anywhere inside it. Existing tails stay eligible if the incumbent chain agrees through the certificate. Each replay reserves marker rows, preserves prefix order, and commits only legal events. Zip chooses the actual regional bits from the archive median of mean clipped first-match length. The diagnostic instead uses the sign of the mean error in the gate’s estimated accepted length on the recorded starts. The latter benefits from using the same sample.</p><p>Logs cover 352 PairLogs steps in 22 bursts and 448 enwik8 steps in 28 bursts, each at steady occupancy. With a minimum of eight, the 6–8 seconds of CPU match discovery per cut could consume much of the weighted zip headroom if it runs serially. Overlap it with GPU scoring and time the actual encoder. New policies change later starts, scheduling, prefill demand and drain. The map is priced over the <em>whole archive</em>. CPU match discovery took {runs[0]['map_match_s']:.1f} and {runs[1]['map_match_s']:.1f} seconds on these cuts, including compilation in each process. This excludes map serialization. The separate closed-loop test in <a href="#hint-live">Table 6</a> measures actual archive wall time. The CPU replay and actual code use different wire representations and schedules. <a href="../data/benchmarks/results/selector_hints/rate_pairlogs.json">PairLogs measurements</a> · <a href="../data/benchmarks/results/selector_hints/rate_enwik8.json">enwik8 measurements</a></p></details>
<h3 id="hint-cdf">6.2 Let the arithmetic code tell the drafter which branch to try</h3>
<p><b>A small change with measured leverage.</b> A single archive-header value can select among the existing 0.5, 0.75 and 1.0 row budgets. At zip, sample post-pair events and estimate the extra correct prefix length bought by the last quarter of the verification rows. Pick the budget maximizing expected committed events per measured millisecond on the target device. On the two rate cuts the best tested settings reduced actual unzip time by 2.1% and 5.1% over default v18 without changing the token code. The per-corpus settings were identified from the sweep. A practical selector must also beat always choosing 0.75 on unseen archives. Even a whole byte for the choice has negligible cost at these archive sizes. Use the current byte stream as a fallback for readers that ignore the advisory hint. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>
<p>This is the experiment I would prioritize for a strict ratio budget. The decoder already holds a code position inside its current arithmetic interval. Zip can give this position a useful interpretation. At each history, choose two distinct, decoder-reproducible candidates A and B. Move A’s already quantized interval to the bottom of the CDF, move B’s to the top, and keep all other tokens in their previous relative order. Every symbol retains its integer width. The ideal token code lengths are therefore identical. The changed order is a format choice, with no per-event hint stream. A one-candidate case uses only the lower edge. <a href="../ilogs/gpu_range.py">Existing range window</a></p>
<p>For example, if the cheap predictor estimates A’s mass at 0.40 and B’s at 0.15, normalized code positions near 0.10 and 0.96 suggest A and B respectively, before the transformer runs. Near 0.40 or 0.85, reduce priority or let another stream use the verification row. Train the cheap head or lookup table against the verifier’s <em>interval widths</em> from quantized teacher rows and calibrate guard bands on held-out archives. Unzip verifies with the true integer bounds and advances the authoritative range state only on exact decoding. Start with one event. For several drafts, advance a scratch range state with estimated bounds and stop when uncertainty compounds. Multiple depths are a separate measurement.</p>
<p>Use the existing block-prefix sums to gather the original bounds of A, B and the target. For an ordinary token, shift its original lower bound by A’s width, then subtract the widths of A and B that lay below it in the old order. Add its original width for the new upper bound. This avoids a per-position vocabulary sort. The native integer range coder recovered {smoke['events']:,} synthetic events exactly in a {smoke['segments']}-segment check. Ordinary and reordered payloads took {smoke['baseline_payload_bytes']:,} and {smoke['reordered_payload_bytes']:,} bytes. Finite precision and termination can change the actual length even when every ideal width matches. The synthetic test used exact masses for classification. A separate experiment with estimated widths on real v18 events appears in <a href="#hint-cdf-real">Table 7</a>. <a href="../data/benchmarks/hint_interval_check.py">Native coder check</a></p>
<h4 id="hint-edge">Use the distance to an edge to encode the length of a whole run</h4>
<p>The strongest version makes the ordering persist across positions. Give each segment an orientation bit initialized to “low.” Put the canonical primary candidate A against its current outer edge, the distinct alternate B against the opposite edge, and ordinary tokens in the middle. Taking A preserves the orientation. Taking B flips it, so the preferred continuation of B stays flush against B’s outer edge. Reset on escape, splice or segment start. Zip can compute this state from the source, and unzip can reconstruct it from recovered IDs. Rank and tie-breaking must be deterministic. A format can hold a chosen past n-gram continuation until a mismatch or length limit, or recompute a canonical primary at each prefix. The two sides must use the same rule.</p>
<p>In ideal arithmetic, measure the current code position <i>u</i> from the primary edge on a scale of 0 to 1. The interval for the first <i>d</i> primary events is exactly [0, <i>P</i><sub>d</sub>), where <i>P</i><sub>d</sub> is the product of their true conditional probabilities along the path. The interval for “take B, then its next <i>d</i>−1 primaries” is [1−<i>Q</i><sub>d</sub>, 1), with the analogous product starting at B. There is no need to guess a new range position at every depth to rank those two paths. Compare −log₂(<i>u</i>) and −log₂(1−<i>u</i>) to the respective cumulative path costs. One window can identify the likely branch, the depth worth verifying, or a miss on both. The codeword chooses between different futures even when two streams have identical observed n-gram histories.</p>
<p><b>Example.</b> Suppose A has mass 0.55 and B has 0.24. The next three primary events after B have conditional probabilities 0.80, 0.75 and 0.90. The high interval for the four-event path is [0.8704, 1). A code position of 0.94 falls inside it. At 0.66 neither root candidate is right, so its speculative row can go to another stream. A default decoder proposing A already gets B as its mandatory fallback on a miss. The extra commits are the three events after B. The nested intervals hold for exact ideal masses. With estimated masses use guard bands and exact verification. The native 32-bit range state has finite lookahead and rounds the interval at each update.</p>
<p><b>Where to spend explicit hint bits.</b> Fit a few shared profiles predicting cumulative path costs by candidate source, suffix order, depth and recent history. If a file needs calibration, choose one of eight profiles per 1,024 absolute events using zip’s known source and teacher intervals. That is 0.00293 bits/event before framing. Choosing the profile from the archive’s forward pass avoids simulating GPU scheduling. The same three bits adjust thresholds for many decisions, while each stream’s existing code position provides the individual outcomes. Score incremental commits beyond v18’s forced fallback, rows released on predicted escapes, lookup/gather cost, and complete archive growth. The mirrored multi-event construction and profile hints are proposals. <a href="#hint-cdf-real">Table 7</a> tests only the first event under an unmirrored ordering.</p>
<p><b>Cheapest decisive test.</b> Save the native range windows, true IDs and original candidate bounds on separate calibration and evaluation archives. Try estimating the existing intervals first. Then actually re-encode with the new order and capture <em>its own</em> windows. Fit the width estimates on calibration only. Replay the current gate, a gate that sees the estimated masses only, and one that also sees the code position, at identical row counts. This isolates information already in the payload. Measure wrong confident guesses, B hits above the mass-only control, accepted depth and GPU cost including the extra gathers. Use the signal to choose the row budget as well. Between two captured gate sizes, choose the larger only when predicted committed events grow proportionately more than measured step time. Compare against the best fixed smaller budget in the same job. A good width model is a training target for the drafter. Increasing the verifier’s probability on a fixed wrong proposal cannot make it agree with the input.</p>
<h3 id="hint-split">6.3 Spend a runner-up hint at the first fork that costs v18 another round</h3>
<p>Suppose the source says <code>A C D E</code> and v18 proposes <code>A B …</code>. In the current step v18 already accepts A <em>and decodes C</em> from the ordinary range code. An instruction saying only “C was correct” saves a round only if knowing C before the forward lets the engine also commit D or E, or allows it to launch a cheaper step. Score a hint by the additional work it eliminates after v18’s first rejected draft. A top-two accuracy gain alone cannot measure this.</p>
<h4 id="hint-pivot-code">A sparse code for the one event that unlocks the suffix</h4>
<p><b>Wire format.</b> Define an eligible fork solely from the recovered segment prefix, for example two distinct followers with reproducible source continuations and at least three positions before a marker. Number eligible forks in source order. Put a short, independently readable lane at the segment or chunk front with the gaps between overridden fork numbers. At a signalled fork the second candidate is the pivot, so a two-choice list needs no additional rank bit. Zip omits that event from the ordinary range stream. <em>Keep coding the suffix normally.</em> Unzip knows the pivot before the forward, drafts from its source, and the ordinary range stream verifies exactly as many trailing guesses as happen to be right. No suffix length or per-token success mask travels. An unsignalled fork uses the original token distribution, including the possibility of B. Absence can mean that B was correct but did not buy another useful commit.</p>
<p><b>Make the location usable before the forward.</b> Define eligibility by absolute event history with a versioned segment-local candidate list. A decoder may encounter the fork inside its speculative prefix. Peek ahead with a temporary fork counter and pending gap, then commit only the counter state up to the accepted prefix. Restore the prior state on a miss. This lets zip price a pivot without reproducing the order in which GPU slots ran. The ordinary concurrent v18 n-gram tables still participate in scheduling.</p>
<p><b>Bit test.</b> For an ordinary baseline pivot of probability <i>p</i>(B), omitting its interval recovers about −log₂ <i>p</i>(B) bits. Debit the incremental coded location, any rank beyond two, change in the next gap, lane framing and termination. A flag rate of one in 32 eligible forks costs about 6.42 bits per selected fork under an independent Bernoulli code including the unselected positions. A pivot the verifier prices at 8 bits could cover that bill. A 2-bit pivot would need its speed to justify about 4.4 extra bits. Conditional gap models can change the bill in either direction. Price exact completed archives and retain the original bytes as a zero-loss fallback. Using the rank of an eligible fork helps when most absolute positions can be ruled out at both ends.</p>
<p><b>Time test.</b> At zip, propose B only where the unpaid path, including any code-position hint, would otherwise stop. A cheap first filter is three additional true events <em>after B</em>. Then compare both paths until they reach the same event frontier, under the same row budget. Subtract rows displaced from other streams and the cost of fetching the command. Five extra correct tokens are worth little if v18 immediately takes all five together in its next batch. Keep only pivots that save estimated milliseconds against that counterfactual. Choose non-overlapping bridges under the archive byte cap, counting a shared avoided round once. Sparse corrections should target a costly surprise followed by an easy suffix. Merely finding an easy suffix gave back only 0.17 and 0.25 bits per covered event in the live test.</p>
<p><b>How many forks does v18 expose?</b> On the two logged candidate chains, PairLogs had 17,498 reached first-miss forks where the other chain shared the true prefix and supplied the correct pivot. At 4,654 of those it also supplied three further true events. Only 1,221 fit all three inside the rows v18 had already allocated. The corresponding enwik8 counts were 22,983, 2,541 and 523. These are counts over 705,649 and 897,381 live slot-steps. They explain why isolated runner-up hits overstate the opportunity and why a good pivot code must also redirect verification rows. They are one-step counts from schedule-dependent chains. The training pilot in <a href="#pivot-train">Sec. 6.6</a> prices a reproducible local shortlist and measures complete decodes. Its shortlist and the two trace chains can disagree. <a href="../data/benchmarks/hint_pivots.py">Fork accounting</a> · <a href="../data/benchmarks/results/selector_hints/pivot_rate_pairlogs.json">PairLogs</a> · <a href="../data/benchmarks/results/selector_hints/pivot_rate_enwik8.json">enwik8</a></p>
<p>For a sparse correction, search for an earlier phrase with the same prefix and one divergent event. Transmit a reproducible source, the divergence position, the alternate rank or escaped event, and the verified suffix length in one command. This can bridge an expensive fork that straight copies miss. Compare the actual skipped integer interval bits with the <em>whole</em> command. Discard low-value runs where most of the prefix was already free. Limit candidates to current, marker-free segments and sources already decoded. Run this search on v18’s post-copy, post-pair stream, then replay the resulting schedule to completion. Earlier aligned near-copy screens in the archived plan found little coverage, so this fork-conditioned variant needs to earn its own timing run.</p>
<p>If approximate bounds yield reliable first events but drift at depth, split the code at a few <em>decoder-recognizable</em> ambiguity points. Both ends can, for example, test for two distinct followers with repeated support and a narrow predicted gap. Encode A, B or escape under a cheap distribution <i>q</i>. A/B recover the next event immediately. On escape, use the old model conditioned on the IDs outside A/B. For class <i>C</i>, the ideal change is log₂[<i>p</i>(C|history)/<i>q</i>(C|history)] bits. If the masses match, the factorization has the same ideal length. Learned masses, integer rounding and framing require actual byte accounting. A separate per-segment rank stream makes labels available before the forward pass, up to the first escape whose literal is still unknown. Batch the known prefixes into prefill. A zip-selected exception list needs its gap costs counted too.</p>
<p>The older dense accept-length experiment cost 1.63 bits per PairLogs round and added 5.9% net stream bits after the token code was conditioned on the flags. enwik8 lost 14.8% in net bits. Another pilot spent 6.0% of stream bits to flag bridges for just 1.2% of tokens. These results set a high bar for individual overrides. First compare the actual packed baseline and span-replacement bytes. In parallel, screen the code-position predictor without changing any learned verifier weights. Advance exact A/B/escape coding only if measured class loss, bytes and prefix lengths justify it. Benchmark promising arms with gains frozen in the same H100 job, interleave repeats, and report complete archive ratio, zip time, unzip time including drain, and exact input hashes. <a href="02_finetune_qwen_log_compression.html#tab-20">02, Table 20</a> · <a href="02_finetune_qwen_log_compression.html#sec-6-5-3">02, Sec. 6.5.3</a></p>
"""


def training_pivots():
    from statistics import mean
    folder = RESULTS / "train_pivots"
    dev, check = (json.loads((folder / f"{name}.json").read_text()) for name in ("dev", "check"))
    frozen = json.loads((folder / "frozen.json").read_text())
    ordinal = json.loads((folder / "dev_fork_address.json").read_text())
    threshold = frozen["chosen_threshold"]
    assert dev["threshold"] == check["threshold"] == threshold
    assert dev["frozen_sha"] == check["frozen_sha"]
    costs, times = [], []

    def change(value, reference, better_up=True):
        delta = (value / reference - 1) * 100
        color = "pos" if (delta > 0) == better_up else "neg"
        precision = 4 if better_up else 2
        return f' <span class="dd {color}">({delta:+.{precision}f}%)</span>'

    for label, result in (("Development", dev), ("Confirmation", check)):
        base = result["base_bytes"]
        raw = result["original_bytes"]
        base_u = mean(r["unzip_s"] for r in result["decode"] if r["omit"] == 0)
        z = result["base_zip_s"]
        trials = {t["omit"]: t for t in result["trials"] if t["threshold"] == threshold}
        for omit, arm in ((0, "Default v18"), (1, "Code one event by command"), (4, "Code four events by command")):
            runs = [r for r in result["decode"] if r["omit"] == omit]
            assert all(r["exact"] for r in runs)
            us = [r["unzip_s"] for r in runs]
            depth = mean(r["accepted"] for r in runs)
            steps = mean(r["steps"] for r in runs)
            if omit:
                trial = trials[omit]
                n = trial["commands"]
                ratio = raw / trial["bytes"]
                zip_s = z + result["discover_s"] + trial["finish_s"]
                removed = trial["old_payload_bytes_removed"]
                side = trial["side_bytes"]
                costs.append(("", [label, arm, f"{n:,}", f"{8*side/n:.2f}", f"{8*removed/n:.2f}",
                                  f"{8*(removed-side)/n:+.2f}", f"{ratio:.4f}×" + change(ratio, raw/base)]))
            else:
                ratio = raw/base
                zip_s = z
                costs.append(("ref", [label, arm, "0", "–", "–", "–", f"{ratio:.4f}×"]))
            times.append(("ref" if omit == 0 else "", [label, arm, f"{zip_s:.2f}" + (change(zip_s, z, False) if omit else ""),
                f"{mean(us):.2f}" + (change(mean(us), base_u, False) if omit else ""),
                " / ".join(f"{u:.2f}" for u in us), f"{steps:,.0f}", f"{depth:.4f}", "Yes"]))
    ledger = table(8, "Archive economics at the threshold frozen on development. The three bit columns are per command. Location includes the full compressed position stream and 14-byte frame. Displaced bits are the actual reduction in the ordinary archive body after re-encoding, including termination and length fields. Net savings subtract location cost. Ratio is input bytes divided by all archive bytes, with relative change from default v18 in parentheses. Blue indicates improvement.",
                   ["Archive", "Method", "Commands", "Location bits", "Displaced bits", "Net bits saved", "Ratio (Δ)"], costs, "pivot-train-cost")
    timing = table(9, "End-to-end seconds on one H100 with 16 CPU cores. Zip for a frozen candidate sums one baseline score, shared search and that candidate’s repack. Each phase was timed once, with JIT and cache effects. Unzip includes reading the command map, graph setup, drain and original-text reconstruction. The exact check ran after timing. Parentheses show change in elapsed time from v18. Blue means faster. Steps and accepted draft events per active slot-step are means over that arm’s decodes. The individual times are in execution order within each arm.",
                   ["Archive", "Method", "Zip s (Δ)", "Mean unzip s (Δ)", "Unzip runs, s", "Graph steps", "Accepted / slot-step", "Exact"], times, "pivot-train-time")
    full, single = (next(t for t in check["trials"] if t["omit"] == o) for o in (4, 1))
    n = full["commands"]
    assert n == single["commands"] and full["side_bytes"] == single["side_bytes"]
    U = {o: mean(r["unzip_s"] for r in check["decode"] if r["omit"] == o) for o in (0, 4)}
    def steady(omit):
        runs = [r for r in check["decode"] if r["omit"] == omit]
        seconds = sum(r["steady_s"] for r in runs)
        return sum(r["steady_events"] for r in runs) / seconds if seconds else 0

    drain_s = {o: mean(r["drain_s"] for r in check["decode"] if r["omit"] == o) for o in (0, 4)}
    net = full["old_payload_bytes_removed"] - full["side_bytes"]
    passing = [t["threshold"] for t in dev["trials"] if t["omit"] == 4 and t["bytes"] <= dev["base_bytes"]]
    arm_sizes = ", ".join(f'{t["threshold"]} bits ({t["commands"]:,} commands, {t["bytes"]-dev["base_bytes"]:+,} bytes)'
                          for t in dev["trials"] if t["omit"] == 4)
    sparse = {r["split"]: r for r in json.loads((folder / "sparse_prices.json").read_text())}
    sparse_dev = sparse["dev"]["frame_bytes"] + sparse["dev"]["rank_bytes"]
    sparse_check = sparse["check"]["frame_bytes"] + sparse["check"]["rank_bytes"]
    sparse_net = sparse["check"]["net_saved"]
    sparse_difference = f"{abs(sparse_net)} bytes {'smaller' if sparse_net > 0 else 'larger'}" if sparse_net else "the same size"

    all_dev = next(t for t in dev["trials"] if t["omit"] == 4 and t["threshold"] == 0)
    chosen_dev = next(t for t in dev["trials"] if t["omit"] == 4 and t["threshold"] == threshold)
    sign = "smaller" if net > 0 else "larger" if net < 0 else "equal in size"
    byte_result = f"{abs(net):,} bytes {sign}" if net else sign
    summary = (f'On {check["original_bytes"]/1e6:.1f} MB from three training sources held out from rule selection, a command certifying four events made the archive '
               f'{byte_result} than default v18 ({check["original_bytes"]/check["base_bytes"]:.4f}× → {check["original_bytes"]/full["bytes"]:.4f}×). '
               f'Mean H100 unzip went from {U[0]:.2f} to {U[4]:.2f} s. The commands covered {4*n/check["events"]:.3%} of residual events.')
    body = f"""<h3 id="pivot-train">6.6 Can one paid correction cover four events?</h3>
<p><b>{summary}</b> Zip and unzip derive the same alternate source from the preceding events in their own segment. A command means “use the second distinct follower and its next three events.” This pays for a location once. It requires no token ID, source pointer, length or additional rank. We compared it with a control that issues exactly the same commands and proposes the same four events but retains the ordinary code for the last three. The candidate finder chooses the second source in a canonical local ranking. The live v18 gate can choose a different chain from its CPU or GPU drafter. Only the end-to-end comparison credits a speedup over that gate.</p>
{ledger}
<p>On confirmation the location stream cost {full["side_bytes"]:,} bytes. Omitting only the first event displaced {single["old_payload_bytes_removed"]:,} bytes. Omitting all four displaced {full["old_payload_bytes_removed"]:,} bytes. The three continuation events contributed {8*(full["old_payload_bytes_removed"]-single["old_payload_bytes_removed"])/n:.2f} additional bits per command. The complete four-event archive was {byte_result} than v18. Under a zero-growth rule zip would return the v18 archive on both sets. The table reports the raw candidate to show its cost. The {n:,} commands occur once per {check["events"]/n:,.0f} residual events. A different admission rate or source distribution can change both the bits and the timing.</p>
{timing}
<p>The decoder still runs its usual transformer rows and maintains every historical position. Four extra graph kernels locate commands, change row priorities and override arithmetic intervals. A command can pay for the bits of a surprising branch even when ordinary v18 would recover that branch and its suffix cheaply on the next step. The confirmation archive has {check["segments"]:,} segments and the baseline’s reported slot capacity was {check["decode"][0]["slots"]:,}. Its first baseline run logged {check["decode"][0]["steady_events"]:,} events at full occupancy. Across the repeats, steady throughput was {steady(0)/1000:.1f}k events/s for v18 and {steady(4)/1000:.1f}k for four-event commands. Mean drain time was {drain_s[0]:.2f} and {drain_s[4]:.2f} s, respectively. The measured times apply to this archive. They give no direct estimate of a one-GB steady-state benefit.</p>
<details><summary>Data splits, the frozen choice and selection costs</summary><p>Both archives use the training split. Development drew {dev["documents"]:,} documents ({dev["original_bytes"]:,} bytes) from agent_waste, pkgforge_logs and fineweb_edu. Confirmation drew {check["documents"]:,} documents ({check["original_bytes"]:,} bytes) from kernelbench_hard, rcaeval and openresearcher. Although each source contributed about 12 MiB to confirmation, 20,953 of its documents were short RCAEval records. The input builder hashes document order, excludes secret-flagged rows, minifies records and caps each at 256 KiB. Source names, session hashes and content hashes are disjoint across the two sets. The round trips check all original strings of these benchmark slices. The first six OpenResearcher metadata shards contained no eligible rows, so the loader continued to the next shard before it scored any confirmation archive. Source composition and the cap limit generalization. No PairLogs or enwik8 results selected the threshold for this study.</p>
<p>Both sides look back 16–256 positions, prefer a two-event suffix over a one-event suffix, break ties by recency, and rank distinct next IDs. Zip accepts only a four-event match and enforces 16 positions between starts. It compares DEFLATE on varint gaps with DEFLATE on a bitmap, signals the shorter mode and stores the location stream before the ordinary body. Development compared the following minimum total costs under v18, with change in complete archive bytes in parentheses: {arm_sizes}. The rule chose the most commands at zero growth, with smallest archive as a fallback. The passing thresholds were {", ".join(map(str,passing)) or "none"} and the selected threshold was {threshold} bits. Confirmation read that choice before loading its texts and ran the raw candidate with no threshold search or fallback.</p>
<p>Development decoded baseline, omit-one and omit-four once each. Confirmation ran baseline, four, one, one, four, baseline on the same H100. The model was already loaded and warmed up. Search took {dev["discover_s"]:.2f} s on development and {check["discover_s"]:.2f} s on confirmation. The timings in <a href="#pivot-train-time">Table 9</a> price one frozen encoder. Building and timing all the alternative repacks on development took {sum(t["finish_s"] for t in dev["trials"]):.2f} s in addition to search and baseline zip. Each candidate zip starts by building the original v18 archive to obtain exact bounds for selection. Both zip arms score the full model stream.</p>
<p><a href="../data/benchmarks/pivot_train_data.py">Training data selection</a> · <a href="../data/benchmarks/pivot_train_bench.py">Encoder and decoder</a> · <a href="../data/benchmarks/results/train_pivots/dev.json">Development results</a> · <a href="../data/benchmarks/results/train_pivots/frozen.json">Frozen rule</a> · <a href="../data/benchmarks/results/train_pivots/check.json">Confirmation results</a> · <a href="../data/benchmarks/results/train_pivots/dev_manifest.json">Development manifest</a> · <a href="../data/benchmarks/results/train_pivots/check_manifest.json">Confirmation manifest</a></p></details>"""
    body += f"""<h3 id="pivot-next">6.7 Where can a fast decoder get the branch information?</h3>
<p><b>Price the address before predicting more tokens.</b> On development, taking all {all_dev["commands"]:,} eligible matches covered {4*all_dev["commands"]/dev["events"]:.2%} of events. The four ordinary symbols together cost just {8*all_dev["old_payload_bytes_removed"]/all_dev["commands"]:.2f} bits per command on average. Even a free map would have saved only {all_dev["old_payload_bytes_removed"]:,} bytes on that archive. At the frozen threshold an enumerative alternative would use {sparse_dev} bytes on development and {sparse_check} on confirmation, versus {chosen_dev["side_bytes"]} and {full["side_bytes"]} measured. At the confirmation threshold, replacing only the address stream would therefore produce an archive {sparse_difference} than v18. Its coded length depends only on the number of events, segments and commands. We verified the encoder and inverse on every legal placement in small universes and 32 random placements at each experiment’s dimensions. This size calculation uses the measured literal body. All H100 timings use the original gap/bitmap stream. Store a four-byte format tag, the universe size and command count as varints, then the byte-rounded rank of the sorted subset. Subtract 15 times the zero-based rank of each start to exploit minimum spacing. This prices a fixed-width code over all admissible subsets. Predictable fork locations and clustering can do better. <a href="../data/benchmarks/pivot_sparse_code.py">Enumerative code</a> · <a href="../data/benchmarks/results/train_pivots/sparse_prices.json">Wire sizes</a></p>
<p><b>Count only recognizable forks.</b> A second CPU pass rebuilt the same {ordinal["commands"]:,} development commands and coded their ordinals among {ordinal["eligible_forks"]:,} positions that actually had two distinct historical followers. Keeping the same 14-byte frame reduced the map from {ordinal["absolute_wire"]:,} to {ordinal["same_frame_ordinal_wire"]:,} bytes. A shorter frame brought it to {ordinal["ordinal_wire"]:,} bytes, or {8*ordinal["ordinal_wire"]/ordinal["commands"]:.2f} bits per command. All selected positions round-tripped. Against {ordinal["original_body_saving"]:,} displaced bytes, that still adds {ordinal["ordinal_wire"]-ordinal["original_body_saving"]:,} bytes. The implied full-archive ratio is {ordinal["ratio"]:.4f}×. This uses one ordered stream and excludes parallel segment framing. The CPU test checked the address stream only. Just {ordinal["commands"]/ordinal["eligible_forks"]:.2%} of eligible forks were selected. If every selected phrase saves 1.04 bits, an independent binary flag with a well-calibrated constant probability breaks even near 76% success, before framing. This is a diagnostic for an unstructured flag stream. Concentrating decisions at surprising phrases or exploiting predictable clusters changes the calculation. <a href="../data/benchmarks/pivot_fork_address.py">Fork-address experiment</a> · <a href="../data/benchmarks/results/train_pivots/dev_fork_address.json">Development result</a></p>
<p><b>Give the alternate phrase a probability at a fork both sides recognize.</b> For example, open a fork when two distinct followers recur after the same two-event suffix, with a minimum support fixed on training. Let <i>E</i> mean that the next four events equal the alternate source. A separate range stream carries one binary decision at each eligible fork, with probability <i>q</i> predicted from the known history, source distance, previous matches and field type. The stream can often code “no” cheaply. Both sides consume decisions in segment order and advance a cursor only on committed history. Zip can prepare this stream before the ordinary body. Unzip can test the next shared fork while building a draft, then roll back speculative cursors after a miss. A true flag identifies every event in the phrase immediately.</p>
<p><b>Cheap first implementation.</b> On “no”, send the ordinary v18 code as it stands. On “yes”, skip all four intervals. This avoids scoring the counterfactual continuation on misses. If one in 64 eligible forks is selected, a calibrated independent yes/no stream costs about 7.43 bits per selected phrase including all the no decisions. At 16 displaced bits per phrase, that leaves about 8.57 bits for amortized framing or a net gain. These are illustrative prices. To learn whether a fork is worth opening, train the binary model on causal features, compare actual lane bytes with displaced v18 bytes, and add the measured cost of keeping separate segment streams. Any lookahead feature visible only to zip must be represented by a paid decision.</p>
<p><b>Reclaim the probability of rejected phrases.</b> Suppose the v18 verifier assigns the four-event phrase probability <i>r</i>, the product of its four conditionals along the alternate path. On a true flag the ideal change in length is log₂(<i>r/q</i>). When the format requires a true flag for <em>every</em> exact match at an eligible fork, a false flag excludes that phrase. Code ordinary events conditioned on this exclusion. The sparse prototype allows zip to pass over a real match because of its bit threshold or spacing. Its unmarked positions can still contain that phrase. Reserve its probability there unless the decoder can reproduce the admission test. As long as the decoded prefix matches it, subtract its remaining probability mass from the child that would continue it, then renormalize the allowed children. At the first divergence all later probabilities revert to v18. The ideal change on that branch is log₂[(1−<i>r</i>)/(1−<i>q</i>)]. Setting <i>q=r</i> preserves ideal length on both outcomes. Beating the verifier’s binary log loss on training-source holdouts makes a ratio gain possible. A model that already prices an alternate run correctly offers no such gain. Keeping the original v18 code on a rejection costs only −log₂(1−<i>r</i>) bits more than this conditional escape. If <i>r</i> is tiny, that waste can be cheaper than evaluating the hypothetical continuation. Sample rejected forks to measure it. Count that GPU work, integer rounding, escape handling, and every side-stream termination.</p>
<p><b>Spend the known events on a cheaper model operation.</b> First keep v18’s historical positions and fuse the sparse lookup into the existing gate. Use the four known IDs for a batched causal prefill, retain their KV states and score only positions whose arithmetic intervals are still needed. Time the switch into prefill and the return to decoding. For a bigger reduction, train a phrase event that expands to a canonical source span. Both sides can supply its length, source rank and a cheap embedding of the copied content to the next model step. Then the residual model consumes the span once, including on zip. Train on the post-dedup, post-pair stream with these exact events and measure the extra bits on the following literals. This changes the model and archive format. A simpler selector head can learn the fork probability and expected additional committed prefix with the coding trunk frozen.</p>
<p><b>Order of investment.</b> Start with the address-free code-position selector in <a href="#hint-cdf-trace">Sec. 6.5</a>. It already improved first-event agreement on allocated rows without material payload growth. Test its wall time against default v18 and the v18.2 engine with its lower row budget separately. For paid flags, first price the complete branch-and-escape code on fresh training sessions and measure how many more events each flag commits through the next shared frontier. Trace where those opportunities fall on the GPU critical path. Advance a prefill or phrase-event prototype only if the surviving forks cover enough baseline milliseconds to matter. At 28.4 min/GB, a 20-minute target needs 29.6% of end-to-end time removed. The newer v18.2 4K estimate of about 21 min/GB puts the corresponding gap at roughly 5% while retaining 12.02×. The 2K configuration already rounds to 20 min at 11.63×. These are weighted projections. The separate deterministic-successor study found 83–97% of its implied events already hit the speculator. All of these comparisons favor measuring recoverable milliseconds over counting matching symbols. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>"""
    return body, summary


def pass_search():
    from statistics import mean
    folder = RESULTS / "passdp"
    read = lambda s: json.loads((folder / (s+".json")).read_text())
    proxy, priced, full = (read(s) for s in ("dev","priced_dev","priced_gb"))
    frozen = read("priced_frozen")
    gap = read("gap_dev")
    quick = read("fastprice_dev")
    assert gap["input_sha"] == priced["input"]["sha"] == quick["input"]["sha"]
    assert quick["complete"] and all(r["exact"] for r in gap["arms"].values())
    assert all(r["complete"] for r in (proxy,priced,full))
    assert full["input"]["bytes"] == 10**9 and frozen["arm"] == full["chosen"]
    assert not (full["input"]["sources"].keys() & priced["input"]["sources"].keys())

    def u(r, key="s"):
        return mean(x[key] for x in r["decode"])

    def diff(val, ref, up=False):
        delta=100*(val/ref-1)
        return f'<span class="dd {"pos" if (delta>0)==up else "neg"}">({delta:+.2f}%)</span>'

    base=full["arms"]["baseline"]
    chosen=full["arms"][full["chosen"]]
    eligible=[(n,r) for n,r in full["arms"].items() if r["bytes"]<=base["bytes"] and u(r)<u(base)]
    best_name,best=min(eligible,key=lambda a:u(a[1])) if eligible else ("baseline",base)
    labels={"baseline":"Default v18.2 4K","rate":"Measured bits, 28-bit splice price",
            "work":"Measured bits + 0.8 bit/round","reach":"Measured bits + 1.8 bits/round",
            "portfolio":"Region selection","conservative":"Proxy bits, 36-bit splice price",
            "balanced":"Proxy bits + 2 bits/round","fast":"Proxy bits + 5 bits/round","greedy24":"Greedy 24/64"}
    if eligible:
        method = 'the frozen copy search' if best_name == 'rate' else 'the regional copy search'
        headline=(f'On one 1 GB training archive, {method} moved unzip from {u(base)/60:.2f} to {u(best)/60:.2f} minutes '
                  f'({100*(1-u(best)/u(base)):.2f}% less elapsed time) and raised the compression ratio from {base["ratio"]:.4f}× to {best["ratio"]:.4f}×. '
                  f'The GPU ran {u(base,"unzip_steps"):,.0f} versus {u(best,"unzip_steps"):,.0f} decoder steps.')
    else:
        headline=(f'On one actual decimal GB the frozen copy policy moved unzip from {u(base)/60:.2f} to {u(chosen)/60:.2f} minutes '
                  f'and compression ratio from {base["ratio"]:.4f}× to {chosen["ratio"]:.4f}×. Default v18.2 remained the best measured option '
                  f'under a zero-growth archive budget.')
    rows=[]
    total_zip=base["zip_stage_s"]
    full_zip = {k: base["zip_stage_s"] for k in full["arms"]}
    for name,r in full["arms"].items():
        is_ref=name=="baseline"
        total_zip+=0 if is_ref else r["zip_stage_s"] + (full.get("portfolio",{}).get("search_s",0) if name=="portfolio" else 0)
        full_zip[name] = total_zip
        cells=[labels[name],f'<span title="{r["bytes"]:,} stored bytes">{r["ratio"]:.4f}×</span>',f'{total_zip/60:.2f}',f'{u(r)/60:.2f}',
               f'{u(r,"unzip_steps"):,.0f}',f'{u(r,"slot_steps")/1e6:.2f}',f'{r["zip_stats"]["events"]/1e6:.2f}',"Yes"]
        if not is_ref:
            for i,a,b,up in ((1,r["ratio"],base["ratio"],True),(2,total_zip,base["zip_stage_s"],False),
                             (3,u(r),u(base),False),(4,u(r,"unzip_steps"),u(base,"unzip_steps"),False)):
                cells[i]+=" "+diff(a,b,up)
        assert all(t["exact"] for t in r["decode"])
        rows.append(("ref" if is_ref else "",cells))
    main_table=table(10,"One 1,000,000,000-byte training archive on one H100, with 4K segments and the v18.2 CPU/GPU speculators enabled. Compression ratio includes every stored byte. Times are measured wall minutes with a loaded model. Zip includes the baseline scoring pass and every subsequent search or re-encode required by the row. The reference zip also collected symbol prices. Unzip includes archive parsing, graph capture, CPU expansion and drain. One complete GB decode per row. Parentheses compare with the default. Blue means a higher ratio or lower time or step count. Slot-steps count active streams across graph replays. Model events count the residual after token pairs.",
                     ["Method","Ratio (Δ)","Zip min (Δ)","Unzip min (Δ)","Graph steps (Δ)","Million slot-steps","Million events","Exact"],rows,"dp-gb")
    if eligible:
        headline += (f' Zip took {full_zip[best_name]/60:.2f} minutes including the price pass, '
                     f'against {base["zip_stage_s"]/60:.2f} for the reference.')
    dev_rows=[]
    for method,d in (("Proxy",proxy),("Priced",priced)):
        b=d["arms"]["baseline"]
        for n,r in d["arms"].items():
            zip_s=r.get("zip_s",r.get("zip_stage_s",0))
            if method=="Priced" and n!="baseline":zip_s+=b["zip_stage_s"]
            dev_rows.append(("ref" if n=="baseline" else "",[method,labels[n],f'{r["ratio"]:.3f}×'+(' '+diff(r["ratio"],b["ratio"],True) if n!="baseline" else ''),
                f'{zip_s:.1f}',f'{u(r):.2f}'+(' '+diff(u(r),u(b)) if n!="baseline" else ''),f'{int(u(r,"slot_steps")):,}',f'{r["zip_stats"]["events"]:,}',str(len(r["decode"])),"Yes"]))
    dev_table=table(11,"Development only. Two H100 jobs each include their own same-job v18.2 reference. Ratios cover complete archive bytes. Zip is seconds per candidate, with one gain fit charged on each proxy arm and the reference pass included on measured-price arms. Unzip is mean wall seconds. Deltas and colours refer to the reference in the same job. All decodes recovered every input string. This 24 MB archive did not fill the GPU during the steady phase.",
                    ["Study","Method","Ratio (Δ)","Zip s","Unzip s (Δ)","Slot-steps","Model events","Runs","Exact"],dev_rows,"dp-dev")
    timed = best if eligible else chosen
    old_body = base["bytes"] - base["zip_stats"]["hdr_bytes"]
    new_body = timed["bytes"] - timed["zip_stats"]["hdr_bytes"]
    old_header = base["zip_stats"]["hdr_bytes"]
    new_header = timed["zip_stats"]["hdr_bytes"]
    delta_body = old_body - new_body
    delta_header = new_header - old_header
    timing_note = (f'Default v18.2 processed {base["zip_stats"]["events"]:,} model events. The comparison arm processed '
                   f'{timed["zip_stats"]["events"]:,}. Accepted extra events per active slot-step were {u(base,"accepted_per_step"):.3f} and '
                   f'{u(timed,"accepted_per_step"):.3f}. The per-document bodies shrank by {delta_body:,} bytes and '
                   f'the shared header grew by {delta_header:,} bytes. The complete archives were {base["bytes"]:,} and '
                   f'{timed["bytes"]:,} bytes, a saving of {base["bytes"]-timed["bytes"]:,}.')
    d0, d1 = base["decode"][0], timed["decode"][0]
    gpu_gain = d0["unzip_gpu_s"] - d1["unzip_gpu_s"]
    other_cost = gpu_gain - (d0["s"]-d1["s"])
    timing_note += (f' The GPU decoder saved {gpu_gain:.1f} seconds. Work outside it took {other_cost:.1f} seconds longer. '
                    'The remaining events had a lower draft acceptance rate, so event reduction exceeded the reduction in forward passes.')
    portfolio=full.get("portfolio")
    if portfolio:
        portfolio_text=(f'The fixed region rule selected {portfolio["selected"]} of {portfolio["groups"]} groups. '
                        f'The selection pass took {portfolio["search_s"]:.1f} s. ')
    else:portfolio_text="The frozen candidate met the byte budget directly. "
    ph=chosen["parse"]
    wire=(f'The candidate’s distance column and other copy fields took {ph["native_copy_bytes"]:,} bytes in the native format. '
          f'With source ranks the same commands took {ph["rank_copy_bytes"]:,} bytes, a saving of {ph["native_copy_bytes"]-ph["rank_copy_bytes"]:,}. The encoder selected the smaller header. '
          f'{sum(ph["source_modes"][:-1]):,} of {sum(ph["source_modes"]):,} sources could be inferred. ') if "source_modes" in ph else ""
    rates = []
    for name,r in full["arms"].items():
        d = r["decode"][0]
        rates.append(f'<li><b>{labels[name]}.</b> {d["steady_tokens"]/d["steady_s"]:,.0f} model events/s in steady operation '
                     f'({d["steady_s"]:.1f} s), {d["drain_s"]:.2f} s in drain, {d["capture_s"]:.2f} s in graph capture '
                     f'and {d["unzip_gpu_s"]:.1f} s in the GPU decoder. {d["n_jobs"]:,} segments shared {d["cap_slots"]:,} slots.</li>')
    schedule = "".join(rates)
    if eligible:
        zip_premium = full_zip[best_name] - base["zip_stage_s"]
        unzip_gain = u(base) - u(best)
        import math
        break_even = math.ceil(zip_premium/unzip_gain)
        schedule += (f'<li>The search adds {zip_premium/60:.2f} minutes to zip and saves {unzip_gain:.1f} seconds each time this GB is decoded. '
                     f'At the measured times, {break_even} decodes recover the extra encoding time.</li>')
    g0, g1 = gap["arms"]["exact"], gap["arms"]["one_edit"]
    qb, qa = quick["arms"]["baseline"], quick["arms"]["one_pass"]
    quick_text = (f'On 24 MB, the single-pass policy obtained {qa["ratio"]:.3f}× versus {qb["ratio"]:.3f}×, '
                  f'{qa["zip_stats"]["events"]:,} versus {qb["zip_stats"]["events"]:,} model events, '
                  f'zip {qa["zip_stage_s"]:.1f} versus {qb["zip_stage_s"]:.1f} s, and unzip {u(qa):.2f} versus {u(qb):.2f} s. '
                  f'Both archives decoded exactly. Each source used a price model fitted only on the other source’s measured symbol costs. '
                  f'Cross-source token-price R² was {quick["crossval"][0]["r2"]:.2f} on CCBench and {quick["crossval"][1]["r2"]:.2f} on Agent Waste.')
    qrows = []
    for n, r in quick["arms"].items():
        ref = n == "baseline"
        cells = ["Default v18.2 4K" if ref else "Estimated literal prices",
                 f'{r["ratio"]:.3f}×', f'{r["zip_stage_s"]:.1f}', f'{u(r):.2f}',
                 f'{u(r,"unzip_steps"):,.0f}', f'{r["zip_stats"]["events"]:,}', "Yes"]
        assert all(t["exact"] for t in r["decode"])
        if not ref:
            for i, a, b, up in ((1,r["ratio"],qb["ratio"],True),(2,r["zip_stage_s"],qb["zip_stage_s"],False),
                                  (3,u(r),u(qb),False),(4,u(r,"unzip_steps"),u(qb,"unzip_steps"),False)):
                cells[i] += " " + diff(a,b,up)
        qrows.append(("ref" if ref else "", cells))
    quick_table = table(12, "Single-pass price development on 24 MB. Each arm fitted its own archive gains. The baseline ran first and collected teacher prices. The candidate used cross-fitted prices and a warmed tuner. Its zip timer includes computing features. The regression fit is offline. Both complete archives were decoded once in the same H100 job. Parentheses compare with the native reference. Blue denotes a higher ratio or lower time or step count.",
                        ["Method","Ratio (Δ)","Zip s (Δ)","Unzip s (Δ)","Graph steps (Δ)","Model events","Exact"],qrows,"dp-fastprice")
    quick_gb = ""
    if quick["proceed_gb"]:
        confirm = read("fastprice_gb")
        assert confirm["complete"] and confirm["input"]["sha"] == full["input"]["sha"] and confirm["weight_sha"] == quick["weight_sha"]
        qr, qt = confirm["arms"]["baseline"], confirm["arms"]["one_pass"]
        quick_gb = (f' On the same 1 GB input, a second H100 job ran the single-pass policy first and the native reference second. '
                    f'The one-pass archive reached {qt["ratio"]:.4f}× against {qr["ratio"]:.4f}×, with zip {qt["zip_stage_s"]/60:.2f} against {qr["zip_stage_s"]/60:.2f} min, '
                    f'unzip {u(qt)/60:.2f} against {u(qr)/60:.2f} min and {u(qt,"unzip_steps"):,.0f} against {u(qr,"unzip_steps"):,.0f} graph steps. '
                    f'<a href="../data/benchmarks/results/passdp/fastprice_gb.json">Single-pass GB measurements</a>')
    else:
        quick_gb = (' The development rule required at most 0.5% relative ratio loss and at least 3% fewer model events before a GB timing. '
                    'This version missed that screen.')
    credit_bits = 8*(base["bytes"] - chosen["bytes"])
    d0 = base["decode"][0]
    budgeted_hints = credit_bits / 2 / 10
    steps_for_one_pct = .01 * d0["s"] * d0["unzip_steps"] / d0["unzip_gpu_s"]
    slots_per_hint = .01 * d0["s"] * d0["slot_steps"] / d0["unzip_gpu_s"] / budgeted_hints
    full_cost = base["zip_stage_s"] + chosen["zip_stage_s"]
    target_gap = full_cost - 1200
    prep_room = chosen["zip_stage_s"] - chosen["zip_stats"]["zip_gpu_s"]
    tech=f"""<h2 id="pass-dp">7. Which hints can remove a forward pass and pay for their address?</h2>
<p><b>{headline}</b> The archive contains 250 MB each of Hermes Traces, BCP Search, SWE Chat and FineWeb-Edu. It has {full["input"]["documents"]:,} documents. All were drawn from training rows, with separate sources, session hashes and content hashes from the 24 MB development archive. The four sources occupy contiguous quarters of the archive. Its ratio and times describe this mix. The project’s 21.2-minute reference is a separate weighted projection. <a href="01_runs.html#fig-2a">01, Fig. 2a</a></p>
{main_table}
<p>{timing_note} One GB timing per arm establishes the observed effect on this archive. It gives no estimate of run-to-run variation.</p>
<details><summary>What the H100 actually saved</summary><ul>{schedule}</ul><p>The reference zip collected symbol prices. The ordinary decode ran first. Model loading and parser warm-up took {full["load_s"]:.1f} and {full["jit_s"]:.1f} s before timing. Initial compilation of the source-rank packer and inverse is included in their first use. Active slot-steps count live streams, and each replay of the batched GPU graph advances many streams. A reduction in either work or calls can yield a different percentage change in wall time.</p></details>
<h3 id="dp-command">7.1 Tell the decoder which work to omit</h3>
<p>The earlier four-event commands kept the copied events in the transformer. Here a command removes an exact span from the model input. Unzip first decodes the remaining events, then restores copies in target order from already reconstructed text. The source can be in an earlier document, and an overlapping copy expands in forward order. The model sees a splice marker at the end of a hole when another literal follows. Two adjacent copied spans can share this boundary. For example, if a block repeats with one changed token between two long matches, that one token can itself be a one-token copy of an earlier occurrence. If the three addresses are affordable, none of that region goes through the model. The full decode checks subsequent context, arithmetic coding, tokens, fields and text against the original input. <a href="../ilogs/gb_archive.py">GB archive path</a></p>
<p>At zip, keep the original far/near copies as fixed anchors. Within a remaining gap the dynamic program chooses a literal or a backward copy. Its two states record whether the preceding token was copied. A literal pays an estimated bit price and the price placed on a speculative round. A copy pays for its length and source distance, plus a splice penalty when it opens a new hole. It can reuse the source alignment on either flank. The search also considers a recent six-token match, shorter endpoints within a match, and one-token references for tiny gaps between anchors. Every proposed copy is checked against the true source. The recurrence finds the least estimated cost within each bounded window for its candidate edges and fixed boundary costs. Actual archive size also depends on later model probabilities, packed pairs and how well the complete command stream compresses.</p>
<p>The speed estimate replays a local two-token predictor with up to three accepted drafts plus the first miss. It divides one predicted round across those committed tokens. Charging a miss separately would double-count work v18 already does in the same forward pass. The production verifier still uses its real global row gate and seven-position drafts. Slot-steps measure the work saved across streams. GPU graph replays and elapsed time show how much survives batching. The search caps matches at 96 original tokens and divides long literal gaps into 16,384-token windows. <a href="../data/benchmarks/passdp_parse.py">DP implementation</a></p>
<h3 id="dp-rate">7.2 How the rate constraint changes the answer</h3>
<p>On development the fastest heuristic fell from 21.57× to 14.90× while cutting mean unzip from 23.80 to 16.94 s. Many of the removed events had little probability cost in the ordinary model. We then scored the actual integer intervals of the reference archive and assigned each pair’s bit price equally to its two constituent tokens. This buys better span-level accounting at the cost of a reference zip pass. We tested three bit/round prices on development. None preserved the complete ratio. The prespecified fallback froze the smallest archive, with zero extra bits per predicted round and a 28-bit penalty at a new splice. It still removed model events. Both the stronger speed preferences and the losing arms are in <a href="#dp-dev">Table 11</a>.</p>
<details><summary>Archive-size fallback</summary><p>{portfolio_text}When the candidate archive grows, zip compares the two real per-document body sizes in roughly 2 MB regions and estimates each region’s added header cost by serializing its copy columns. Regions that remove tokens and save bytes go first. Up to 80% of those estimated savings can fund other regions, in descending order of removed tokens per added byte. The combined parse is encoded again to charge changes in the actual model context, vocabulary, marker pattern and global header. Retaining the reference gives an exact archive-size fallback. Tokens saved are a scheduling proxy; the measured comparison above gives the time result.</p></details>
<p>{wire}A source can be named by one of the last three copy distances, the previous source start or end, or the most recent follower of a two-token or one-token context. Zip can substitute another earlier source only when the entire phrase matches. Otherwise it writes the backward distance. The rank is usable after literal decoding, when both sides reconstruct the original history in the same order. The signature identifies the experimental decoder. A stock reader can read candidates that retained native source distances. <a href="../data/benchmarks/passdp_source.py">Source rank encoder and inverse</a></p>
<details><summary>Development times and complete rate–time trade-offs</summary>{dev_table}</details>
<h3 id="dp-next">7.3 Which hints deserve another GB run?</h3>
<p><b>Use a copy command when its complete price beats the model bits it replaces.</b> At a fork compare both paths through the first common decoder position. The ordinary path can already commit several matching drafts and its first miss in one pass. A corrected choice is valuable when it advances beyond that position or removes model work on the way there. Charge the location, source rank, length, escapes, and the change in the cost of the following literals. A common phrase that v18 codes in three bits cannot fund a six-bit command. A phrase that costs 35 bits can fund the same command even if a few later literals become more expensive. These are examples. The 1 GB byte accounting above includes those effects.</p>
<p><b>First priority for a one-pass encoder. Predict the price of a whole splice.</b> We tested a one-pass estimator. A small table learned the reference model’s literal prices from training data using token frequencies, recent n-grams, distance from a splice and token identity. It stays on the encoder. The decoder needs only the selected commands. {quick_text}{quick_gb} The approximate development zip timings include a separate gain fit per arm and a warmed tuner on the second run. For a stronger estimator, train on the measured change in complete body bytes for sampled local edits, including the following literals and marker. Keep a source-disjoint validation set and reapply the 1 GB wall-time and byte tests. <a href="../data/benchmarks/passdp_fastprice.py">Encoder price study</a> · <a href="../data/benchmarks/results/passdp/fastprice_dev.json">Development measurements</a> · <a href="#dp-fastprice">Table 12</a></p>
<details><summary>Single-pass development timing</summary>{quick_table}</details>
<p><b>Lowest-risk route to 20-minute zip on this GB.</b> The encoder needs to recover {target_gap:.0f} seconds from its two passes. The second pass spent {prep_room:.0f} seconds outside its GPU-scoring interval, including work that has to be redone. Cache the first pass’s hoisted and field-transformed inputs, token IDs, document offsets and native anchors. Both passes already share the tuned gains. Keep the final pair packing, vocabulary and CDFs exact. Log the time avoided by each cached stage and compare the final archive hash. Reusing {100*target_gap/prep_room:.0f}% of the second pass’s time outside scoring would meet the target. The reusable fraction has not been measured.</p>
<p><b>Largest remaining speed opportunity. Spend bits on the expensive forks.</b> Collect the actual native draft candidates, row allocations and accepted prefixes on fresh training documents. Add a DP edge for a second-ranked source or a correction followed by a variable-length replay. Compute its incremental committed positions through the next common frontier. Measure time per batch shape and include CPU expansion. Select edges with a budget on total archive bytes, then close the loop with exact re-encoding. The frozen price setting assigned zero reward to predicted rounds. The measured byte credit is {8*(base["bytes"]-chosen["bytes"]):,} bits per GB. On this file, an encoder could reserve half of it for a ratio gain and budget the remainder for hints with the most incremental milliseconds saved per bit. At ten net bits per extra hint this buys about {budgeted_hints:,.0f} hints. To remove another 1% of baseline end-to-end time at the observed average GPU cost, these hints would need to eliminate about {steps_for_one_pct:,.0f} batched graph calls, or about {slots_per_hint:.1f} active slot-steps per purchased hint at the same occupancy. A second-choice token that unlocks three tokens often falls short of this example. Prefer longer runs, cheaper net hints or positions that shorten a slow batch. The conversion assumes proportional GPU time and fixed CPU work. Price and time the new joint parse again, since overlapping hints can spend the same saved work twice. Keep the reference available when the candidate grows. A weighted 21.2-to-20-minute result needs 5.66% less elapsed time on the project mix. Repeat the mixed-GB test on fresh source-disjoint GB archives before extrapolating.</p>
<p><b>Fine-tune the choice a decoder can act on.</b> Changing the LLM’s logits alone cannot change the next token in the file. Keep the ordinary entropy model as a control. Train a small ranker over the real shared drafts to predict extra committed work relative to v18.2. Train a separate conditional entropy head for the literal after a paid correction or splice, retaining ordinary-context likelihood with the original loss. Use out-of-fold parse decisions for training and weight the auxiliary loss by incremental saved rounds. Compare ranker only, conditional head only and both. The ranker can save hint bits when the best source becomes predictable from reconstructed history. The conditional head can repay splice damage even when the ranking stays the same.</p>
<details><summary>Can the original copy list supply a hint’s address for free?</summary><p>Two adjacent native copy commands already imply the address and length of their intervening literal gap. On the 24 MB development archive we tried six decoder-reproducible sources for gaps of 4–128 tokens. A compressed mode stream selects a source, optionally with one correction given by its offset and token ID. The ordinary mode is covered by that same stream. Exact copies reconstructed {g0["tokens"]:,} tokens for {g0["bytes"]:,} hint bytes. Allowing one correction reconstructed {g1["tokens"]:,} for {g1["bytes"]:,} bytes over {g1["selected"]:,} gaps. Both inverses recovered all {gap["tokens"]:,} original token IDs using just the retained tokens, original copies and serialized hint. The latter spent {8*g1['bytes']/g1['tokens']:.2f} hint bits per removed token before any change in model context. It covers {100*g1["tokens"]/gap["residual"]:.2f}% of native residual tokens. This CPU test measured hint bytes and coverage only. The strict whole-gap rule has too little coverage here to prioritize an H100 timing. <a href="../data/benchmarks/passdp_gap_probe.py">Gap encoder and inverse</a> · <a href="../data/benchmarks/results/passdp/gap_dev.json">CPU results</a></p></details>
<details><summary>Inputs, accounting and evidence</summary><p>The data builder takes each eligible row once, caps each source document at 512 KiB, applies the existing lossless minifier when applicable, then trims the last document of each source to its byte budget on a UTF-8 boundary. The resulting benchmark strings define the byte counts and the exact round-trip test. The same framed input hash was checked on load. Development used 12 MB each of CCBench and Agent Waste. The GB archive uses equal bytes per source, so document counts are uneven. JIT and model setup were recorded separately. A selected parse reuses the gain fit from the reference pass. MFU was uninstrumented. <a href="../data/benchmarks/results/passdp/gb_input.json">GB inputs and hash</a> · <a href="../data/benchmarks/results/passdp/dev.json">Proxy study</a> · <a href="../data/benchmarks/results/passdp/priced_dev.json">Priced development</a> · <a href="../data/benchmarks/results/passdp/priced_frozen.json">Frozen choice</a> · <a href="../data/benchmarks/results/passdp/priced_gb.json">Full GB measurements</a></p></details>"""
    return headline,tech


def model_kernel_study():
    from math import comb, log2
    from statistics import mean

    folder = RESULTS / "fk"
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    tiles, gain, heads, precision, memory, routes = [
        read("codesign_" + name) for name in ("tiles", "gain", "heads", "p7", "memory", "routes")]
    prof = read("step_codesign_train96")
    costs = read("codesign_allocations")
    one_zip = read("codesign_head_zip")
    mixed = read("codesign_gb")
    refit = read("codesign_refit")
    assert refit["complete"] and refit["input"]["sha256"] == tiles["input"]["sha256"]
    first_gb = read("codesign_gb_2676767")["arms"]["learned4"]
    assert first_gb["exact"] and one_zip["complete"] and mixed["input"]["bytes"] == 10**9
    assert one_zip["arms"]["learned4"]["sha256"] == heads["arms"]["learned4"]["sha256"]
    assert all(r["complete"] for r in (tiles, gain, heads, precision, memory, routes))
    assert all(r["input"]["sha256"] == tiles["input"]["sha256"] for r in (gain, heads, precision))
    assert prof["roundtrip"] and prof["bytes"] == tiles["input"]["bytes"] == 96_000_000
    with (RESULTS / "v15_gb/bench.jsonl").open() as f:
        gb = next(r for r in map(json.loads, f) if str(r.get("job")) == "2676595" and r.get("bytes") == 10**9)
    assert gb["roundtrip"]

    def decodes(arm):
        if "decode" not in arm:
            return [dict(s=arm["unzip_s"], steady_s=arm["steady_s"], steady_tokens=arm["steady_tokens"],
                         exact=arm["exact"], unzip_steps=arm["steps"])]
        first_kernel = arm["decode"][0].get("merged")
        return [x for x in arm["decode"] if x.get("merged") == first_kernel]

    def metrics(arm):
        runs = decodes(arm)
        assert runs and all(r["exact"] for r in runs)
        return (arm["ratio"], arm["zip_s"], mean(r["s"] for r in runs),
                sum(r["steady_tokens"] for r in runs) / sum(r["steady_s"] for r in runs) / 1000)

    def pretty(val, ref, places, higher, show):
        s = f"{val:,.{places}f}"
        if show:
            d = val / ref - 1
            s += f' <span class="dd {"pos" if (d > 0) == higher else "neg"}">({d:+.2%})</span>'
        return s

    trials = [
        (tiles, "Windows", (("native", "v18.5"), ("locals", "Short locals"),
                            ("short_globals", "Short locals and both long layers"))),
        (gain, "Gain fit", (("native", "Equally tuned v18.5"), ("locals", "Tuned short locals"))),
        (heads, "Head split", (("native", "v18.5"), ("learned4", "Short locals + 4 long KV heads"))),
        (one_zip, "One zip launch", (("native", "v18.5"), ("learned4", "Same head split, single zip launch"))),
        (precision, "Precision", (("native", "v18.5"), ("p7", "7-bit attention weights"))),
        (refit, "Projection fit", (("unfitted", "Same head split"), ("refit", "Two int8 projections refit")))]
    archive_rows = []
    for study, label, arms in trials:
        ref_key = arms[0][0]
        ref = metrics(study["arms"][ref_key])
        for key, name in arms:
            arm = study["arms"][key]
            ratio, z, u, rate = metrics(arm)
            times = ", ".join(f'{r["s"]:.1f}' for r in decodes(arm))
            archive_rows.append(("ref" if key==ref_key else "", [label, name,
                pretty(ratio,ref[0],3,True,key!=ref_key), pretty(z,ref[1],1,False,key!=ref_key),
                pretty(u,ref[2],1,False,key!=ref_key),times,pretty(rate,ref[3],1,True,key!=ref_key), "Yes"]))
    seconds_by_job = {str(r["job"]): r["seconds"] for r in costs["jobs"]}
    archive_minutes = sum(seconds_by_job[str(study["job"])] for study, _, _ in trials)/60
    archives = table(13,"Complete 96 MB training archive on one H100 with the ordinary gated speculator. "
        "Ratios are input/archive bytes. Zip and unzip are elapsed seconds with a loaded model. Zip has one "
        "observation per arm, except for the one-launch zip study, which shows the mean of two. Unzip shows its mean and individual observations. Steady rate is thousands of "
        "committed model events/s. Parentheses compare with the reference in the same job. Blue is better. "
        f"These jobs used {archive_minutes:.1f} single-H100 minutes including the profile. MFU was uninstrumented.",
        ["Study","Model / kernel","Ratio ×","Zip s","Unzip s","Unzip runs s","Steady k/s","Exact"],archive_rows,"codesign-archive")

    up, zp = prof["unzip_prof"], prof["zip"]["prof"]
    ub, zb = up["busy_ms_per_step"], zp["busy_ms_per_call"]
    groups = [
        ("Local attention", ["_iattn_loc"]),("General attention", ["_iattn"]),
        ("MLP gate, SiLU and down projection", ["_igemm_gu_silu_b","_igemm_down_b"]),
        ("Other projections using integer GEMM", ["_igemm_rq"]),("Q/K normalization and RoPE", ["_qkrope3"]),
        ("Vocabulary projection", ["_ihead8"])]
    kernel_rows = []
    used = [0.,0.]
    for name, keys in groups:
        cells = []
        for i, (p, total) in enumerate(((up,ub),(zp,zb))):
            ms = sum(p["kernels"].get(k,{}).get("ms",0) for k in keys)
            used[i]+=ms
            cells += [f"{ms:.2f}",f"{ms/total:.1%}"]
        kernel_rows.append(("",[name]+cells))
    kernel_rows.extend([("",["Other kernels",f"{ub-used[0]:.2f}",f"{1-used[0]/ub:.1%}",f"{zb-used[1]:.2f}",f"{1-used[1]/zb:.1%}"]),
                        ("mean",["All sampled GPU work",f"{ub:.2f}","100%",f"{zb:.2f}","100%"])])
    kernels_table = table(14,"Native v18.5 on the same 96 MB. Mean GPU busy milliseconds and shares for "
        f"{up['steps']} sampled steady unzip graph steps and {zp['calls']} zip forward calls. The general attention "
        "kernel serves the two long layers on unzip and all layers on zip. Zip samples contained 9,581, 14,848 and 16,160 rows. The two directions process different batch shapes.",
        ["Kernel group","Unzip ms/step","Unzip share","Zip ms/call","Zip share"],kernel_rows,"codesign-profile")

    sources = ("hermes_traces","bcp_search","swe_chat","fineweb_edu")
    def sums(r, mode):
        rows = r["modes"][mode]
        return [sum(row["bits"] for row in rows.values())] + [rows[key]["bits"] for key in sources]

    rate_rows = []
    for study,label,modes in [
        (memory,"First clips",[("dense","Dense"),("teacher","Native FA4"),("short","Short long layers"),
                          ("last","Keep last of eight"),("learned","Learn one of eight")]),
        (routes,"Next clips",[("dense","Dense"),("short","Short long layers"),("fixed2","Two fixed long heads"),
                              ("learned2","Two learned long heads"),("learned4","Four learned long heads"),
                              ("centroid","Route whole blocks from the first query"),("oracle","Hindsight block choices")])]:
        ref = sums(study,"dense")
        den = [sum(r["events"] for r in study["modes"]["dense"].values())]+[study["modes"]["dense"][s]["events"] for s in sources]
        for mode,name in modes:
            bits = sums(study,mode)
            cells = []
            for b, base, n in zip(bits,ref,den):
                d = b/base-1
                cells.append(f"{b/n:.3f}" if mode=="dense" else f'<span class="dd {"pos" if d < 0 else "neg"}">{d:+.2%}</span>')
            rate_rows.append(("ref" if mode=="dense" else "",[label,name]+cells))
    rate_table = table(15,"Teacher-forced coding bits for the two long attention layers’ visibility rules on separate "
        "sets of 48 training documents. Each dense reference gives bits per scored event. Every other row shows its change in bits "
        "against the dense reference on the same clips. Blue is lower. Pooled percentages weight actual bits. "
        "The hindsight choices use future queries and cannot be decoded from the previous prefix. "
        f"The two studies used {sum(seconds_by_job[j] for j in ('2676727','2676730','2676747'))/60:.1f} H100-minutes including the first retry. MFU was uninstrumented.",
        ["Clips","Long-memory rule","Pooled","Hermes","BCP Search","SWE Chat","FineWeb-Edu"],rate_rows,"codesign-bits")

    t0,tl,ts = [metrics(tiles["arms"][k]) for k in ("native","locals","short_globals")]
    h0,h4 = [metrics(heads["arms"][k]) for k in ("native","learned4")]
    rz,az = [one_zip["arms"][k] for k in ("native","learned4")]
    p0,p7 = [metrics(precision["arms"][k]) for k in ("native","p7")]
    g0,gl = [metrics(gain["arms"][k]) for k in ("native","locals")]
    unfitted, fitted = [metrics(refit["arms"][k]) for k in ("unfitted", "refit")]
    custom=tiles["arms"]["locals"]["decode"][-1]
    assert not custom["merged"] and custom["exact"]
    total_s = sum(r["seconds"] for r in costs["jobs"])
    allocations = ", ".join(f'{r["job"]} ({r["seconds"]//60}m {r["seconds"]%60:02d}s)' for r in costs["jobs"])
    cost_html = (f'The model/kernel studies used {total_s/3600:.2f} H100-hours, equivalent to {total_s/(8*3600):.3f} '
                 f'eight-H100 node-hours. Each job held one H100. Slurm allocations were {allocations}. '
                 'The first memory diagnostic stopped on a boolean subtraction. The successful retry used an explicit cast. The first GB allocation completed the candidate, then exhausted device memory while constructing the stock engine. The repeat starts each arm in a fresh process on the same allocated GPU. '
                 'The profile is included in the window job. Actual committed-event throughput appears in '
                 '<a href="#codesign-archive">Table 13</a>. MFU was uninstrumented.')
    gb_gpu=gb["unzip_stats"]["unzip_gpu_s"]
    long_share=up["kernels"]["_iattn"]["ms"]/ub
    loc_share=up["kernels"]["_iattn_loc"]["ms"]/ub
    target_wall=gb["unzip_s"]-1200
    ngroups=sum(routes["clips"].values())*2048//16
    route_budget=(sums(routes,"centroid")[0]-sums(routes,"oracle")[0])/ngroups
    dense_credit=(sums(routes,"dense")[0]-sums(routes,"oracle")[0])/ngroups
    list_cost=8*(log2(comb(30,4))+log2(comb(62,12)))
    if mixed.get("complete"):
        mb, ma = [mixed["arms"][k] for k in ("native","learned4")]
        assert mb["exact"] and ma["exact"] and mb["zip_stats"]["events"] == ma["zip_stats"]["events"]
        def gb_cells(label,row):
            d = row["decode"]
            cmp = row is not mb
            return ("ref" if not cmp else "",[label,
                pretty(row["ratio"],mb["ratio"],3,True,cmp),
                pretty(row["zip_s"]/60,mb["zip_s"]/60,2,False,cmp),
                pretty(row["unzip_s"]/60,mb["unzip_s"]/60,2,False,cmp),
                f'{row["zip_stats"]["zip_gpu_s"]/60:.2f}',f'{d["unzip_gpu_s"]/60:.2f}',
                f'{d["unzip_steps"]:,}',f'{d["steady_tokens"]/d["steady_s"]/1000:.1f}',"Yes"])
        gb_table = table(16,"Measured complete 1,000,000,000-byte training archive on one H100. Both arms used "
            "the released gain-fitting policy, 4K segments and the default speculator. Each zipped and unzipped "
            "once in the same job in fresh processes, native first. Stable model assets were present. Times in minutes exclude "
            "initial model construction. Parentheses compare with the stock row. Blue is better. "
            f"Allocation {seconds_by_job[str(mixed['job'])]/3600:.2f} H100-hours. MFU was uninstrumented.",
            ["Model","Ratio ×","Zip min","Unzip min","GPU zip min","GPU unzip loop min","Graph calls","Steady k/s","Exact"],
            [gb_cells("v18.5",mb),gb_cells("Four long heads + short locals",ma)],"codesign-gb")
        headline=(f'On a measured 1 GB training archive, giving full history to four of eight KV heads selected on training text in each long layer '
                  f'and fitting local attention into one tile changed v18.5 unzip from {mb["unzip_s"]/60:.2f} to '
                  f'{ma["unzip_s"]/60:.2f} min, zip from {mb["zip_s"]/60:.2f} to {ma["zip_s"]/60:.2f} min, and '
                  f'compression ratio from {mb["ratio"]:.3f}× to {ma["ratio"]:.3f}×. That is {1-ma["unzip_s"]/mb["unzip_s"]:.1%} less unzip time for {1-ma["ratio"]/mb["ratio"]:.2%} lower ratio. Both recovered all input bytes.')
        gb_text=f"""<p><b>How many forward passes did this save?</b> The reference issued {mb["decode"]["unzip_steps"]:,} batched graph calls and the candidate issued {ma["decode"]["unzip_steps"]:,}. Average GPU-loop time per call moved from {1000*mb["decode"]["unzip_gpu_s"]/mb["decode"]["unzip_steps"]:.2f} to {1000*ma["decode"]["unzip_gpu_s"]/ma["decode"]["unzip_steps"]:.2f} ms over the complete decode, including drain. The same n-gram drafts remain available. The learned mask changes the cost of attending to the accepted prefix, without adding a hint stream. Both arms coded {mb["zip_stats"]["events"]:,} residual events. Scaling the 96 MB event count linearly would predict {tiles["arms"]["native"]["events"]*1e9/tiles["input"]["bytes"]/1e6:.1f} million, one reason to measure an actual GB. <a href="#codesign-gb">Table 16</a></p>
    <p><b>Where the zip time went.</b> The paired zip wall-time difference was {mb["zip_s"]-ma["zip_s"]:.1f} s. GPU scoring accounted for {mb["zip_stats"]["zip_gpu_s"]-ma["zip_stats"]["zip_gpu_s"]:.1f} s of it. Input preparation took {mb["zip_stats"]["prep_s"]:.1f} s in the reference and {ma["zip_stats"]["prep_s"]:.1f} s in the candidate. Preparation overlaps gain fitting. The two 96 MB zip repetitions per arm differed by only {abs(az["zip_s"]-rz["zip_s"]):.2f} s in their means. The evidence for shorter unzip time is stronger than for a repeatable full-size zip gain. <a href="#codesign-archive">Table 13</a> · <a href="#codesign-gb">Table 16</a></p>
<p>The head rule was frozen on CCBench and Agent Waste. This larger run used 250 MB apiece from the four training sources in the screen, 57,823 documents in total. It includes the earlier 96 MB and measures scaling on those sources. Each arm fit its own ordinary archive gains through the native v18.5 tuner and charged that time and payload. The fitter uses its stock visibility model for both arms. The encoder used the frozen head-specific windows to code the candidate. The head-split gain record occupied {ma["zip_stats"]["gains_bytes"]:,} bytes against {mb["zip_stats"]["gains_bytes"]:,} bytes in the reference. Looking only at the coded bodies, the implied ratio changes were {", ".join(f'{label} {mb["body"][src]/ma["body"][src]-1:+.2%}' for src,label in zip(sources,("Hermes","BCP Search","SWE Chat","FineWeb-Edu")))}. These source figures exclude the shared header and cross-document copy metadata. Neither the learned IDs nor their selection used enwik9. The candidate’s first full run on a separate allocation took {first_gb["zip_s"]/60:.2f} min to zip and {first_gb["unzip_s"]/60:.2f} min to unzip, at {first_gb["ratio"]:.5f}×, also exact. Its independent gain fit produced a slightly different archive. The paired job supplies the timing differences above. The enwik9 number is the released model’s measurement. <a href="../data/benchmarks/results/fk/codesign_gb_2676767.json">First candidate run</a>. <a href="../data/benchmarks/codesign_gb.py">Full-size comparison</a> · <a href="../data/benchmarks/results/fk/codesign_gb.json">Measured GB</a> · <a href="../data/benchmarks/codesign_head_zip.py">Single-launch zip</a></p>
    """
        gap_label=f'{100*(1-ma["ratio"]/mb["ratio"]):.2f}% GB ratio gap'
    else:
        ma = first_gb
        headline=(f'The head split reduced mean unzip from {h0[2]:.1f} to {h4[2]:.1f} s on a 96 MB training '
                  f'archive, at {h4[0]:.3f}× versus {h0[0]:.3f}×. One full GB round-tripped at {ma["ratio"]:.3f}× '
                  f'in {ma["zip_s"]/60:.2f} min zip and {ma["unzip_s"]/60:.2f} min unzip. The paired GB timing is in progress.')
        gb_table=table(16,"First measured 1 GB training archive on one H100 with default speculation and ordinary gains. "
                       "One zip and one unzip after model load. The reference comparison is running in fresh processes.",
                       ["Model","Ratio ×","Zip min","Unzip min","Exact"],[("",["Four long heads + short locals",
                       f'{ma["ratio"]:.3f}',f'{ma["zip_s"]/60:.2f}',f'{ma["unzip_s"]/60:.2f}',"Yes"])],"codesign-gb")
        gb_text=('<p>The 1 GB comprises 250 MB from each of the four training sources used in the screen. '
                 'The candidate reproduced all 57,823 documents. The first job exhausted GPU memory while constructing '
                 'the stock engine. The paired repeat runs the models in separate processes on the same H100. '
                 '<a href="../data/benchmarks/results/fk/codesign_gb_2676767.json">First candidate run</a></p>')
        gap_label=f'{100*(1-h4[0]/h0[0]):.2f}% ratio gap on 96 MB'
    section=f"""
<h2 id="codesign">8. Fine-tune the part of the model the H100 can skip</h2>
<p>Stock v18.5 already fits the 20-minute budget on the project’s weighted estimate. The revised estimator gives <b>12.8 min zip, 16.2 min unzip, 11.85×</b> at 4K. It prices CPU work per byte from 64 MB runs. The earlier 15.5/17.2 estimate used a different CPU extrapolation. An actual decimal GB of enwik9 took <b>{gb['zip_s']/60:.2f} min zip, {gb['unzip_s']/60:.2f} min unzip at {gb['ratio']:.3f}×</b>, exact. A further {target_wall:.0f} seconds would put that archive under 20 minutes. The training-mix GB in <a href="#dp-gb">Table 10</a> used v18.2 and different data. <a href="01_runs.html#fig-2a">01, Fig. 2a</a> · <a href="01b_plan.html#sec-0-2">01b, Sec. 0.2</a></p>
<p>There is a precedent for training to a hardware constraint. Shortening layers 3 and 10 to 512 and 1,024 positions and healing the weights increased steady throughput 13.8% on PairLogs and 11.1% on enwik8, with 2.6% and 0.2% lower archive ratios. Fitting the local windows to better kernel tiles then added 7.5% and 7.6% steady throughput with identical archive bytes. Further v28q training reduced weighted teacher bits versus v27g by 0.77% at 5K steps and 1.67% at 10K steps. The 10K checkpoint also improved enwik8 by 0.26% and came within 0.08% of the older, longer-window model on weighted bits. Those are checkpoint likelihoods. The head-split archive measurements below use v27g. <a href="01b_plan.html#tab-0-ft">01b, Table 0c</a> · <a href="../ilogs/versions.py">Engine configurations</a></p>
<h3 id="codesign-results">8.1 What changed the actual archive</h3>
{archives}
<p><b>Keep long memory where it earns its cost.</b> The two long layers each have eight KV heads. On fitting documents we restored each head’s full history individually and measured the reduction in coding bits. In each layer we kept the best four long and shortened the others to 117 or 181 positions. These head IDs travel with the model. Zip and unzip use the same fixed mask. The decoder reads contiguous slices of the head axis into the existing long and local kernels, with a single output buffer in original head order. The first implementation launched each run of adjacent heads separately in both directions. Mean unzip improved from {h0[2]:.1f} to {h4[2]:.1f} s, while zip took {h4[1]:.1f} s against {h0[1]:.1f} s. We changed the zip kernel to read its window from a model bitmask indexed by the program’s own KV head. All eight heads now share one launch per long layer. It reproduced the prior candidate archive’s SHA-256. Its two zip times were {", ".join(f"{v:.1f}" for v in az["zip_runs"])} s against {", ".join(f"{v:.1f}" for v in rz["zip_runs"])} s in the same job. The head split adds no per-event flags. The candidate also uses the smaller local windows. Its timing includes the extra launches. <a href="#codesign-archive">Table 13</a> · <a href="../data/benchmarks/codesign_heads.py">Integer implementation</a></p>
<p><b>Small local cuts are cheap in ratio.</b> Nine local layers use 64 positions and three use 128. Reserve seven columns for other speculative queries and four for the shared sink tokens, giving 53 and 117 model positions in a single 64- or 128-column tile. The stock kernel already handles overflow with a small side tile. Removing that tile saved {1-tl[2]/t0[2]:.1%} wall time with {1-tl[0]/t0[0]:.2%} lower ratio. The exact same narrowed archive also decoded in {custom['s']:.1f} s using the ordinary local kernel, a single observation. The original, shortened local windows and uniform long-layer cutoffs all needed 6,960 graph calls in the geometry study. The savings came from cheaper calls. <a href="#codesign-archive">Table 13</a> · <a href="../data/benchmarks/results/fk/codesign_tiles.json">Archive traces</a></p>
<p>Training only the normalization gains on {gain['train_bytes']/1e6:.0f} MB did little for the narrow model. The ratio difference from an equally trained native model was {100*(gl[0]/g0[0]-1):+.3f}%, versus {100*(tl[0]/t0[0]-1):+.3f}% before fitting. This one-epoch update also lowered each model’s ratio on the four sources outside its fitting set. Cutting <em>every</em> head in the long layers brought unzip down to {ts[2]:.1f} s but cost {1-ts[0]/t0[0]:.1%} of the archive ratio. Keeping some full-range heads gives training a path to recover retrieval behavior. <a href="../data/benchmarks/results/fk/codesign_gain.json">Matched fine-tuning</a> · <a href="#codesign-bits">Table 15</a></p>
<details><summary>Input, repetitions, warm-up and model assets</summary><p>Each archive contains 24,000,000 bytes each from Hermes Traces, BCP Search, SWE Chat and FineWeb-Edu, all in training split 0. Source counts are {', '.join(f'{n:,}' for n in tiles['input']['sources'].values())} documents in that order. The 96 MB archive deliberately retains cross-document copies. The head ranking and gain fit used CCBench and Agent Waste. This is a research workload from the training corpus. A production evaluation still needs untouched sources. All arms retain the ordinary 4K parse, pair vocabulary and gated speculator (seven drafts allowed, gate 0.5, eight CPU draft workers, 2,449 slots). Archive-specific gain fitting was off for both arms. The gain-fit job used separate shared model assets, {gain['arms']['native']['gains_bytes']:,} and {gain['arms']['locals']['gains_bytes']:,} bytes with fingerprints in the model identity. Each arm got the same seed, LR 0.003, 297 fitting segments and one epoch. The ZIP and UNZIP timings cover the complete archive calls, including CPU work and CUDA graph setup, after model loading and a small warm-up. Each archive arm used 16 requested CPU cores with one H100. The timing screen reused the same bytes across jobs and compares elapsed times only within a job. The geometry job decoded the three arms in forward and reverse order. The split-launch head and precision jobs used reference, candidate, candidate, reference. The one-launch zip job timed candidate, reference, reference, candidate. Gain-fit timing has one observation per arm. The pilot did not implement a Metal decoder. <a href="../data/benchmarks/results/passdp/gb_input.json">Input lineage</a> · <a href="../data/benchmarks/results/fk/codesign_heads.json">Head split</a> · <a href="../data/benchmarks/results/fk/codesign_p7.json">Precision</a></p></details>
<h3 id="codesign-budget">8.2 What can save a minute at 1 GB?</h3>
{kernels_table}
<p>On enwik9, {gb_gpu:,.0f} of {gb['unzip_s']:,.0f} seconds were in the GPU decode loop. If its composition matched the training profile, and all other costs stayed fixed, reaching 20 minutes would require removing {target_wall/gb_gpu:.2%} of that loop, or about {target_wall/(gb_gpu*long_share):.0%} of the two long attention kernels alone. Saving 10% of total wall time from just those kernels would require cutting {0.1*gb['unzip_s']/(gb_gpu*long_share):.0%} of their time. Using both local and long attention would require a {0.1*gb['unzip_s']/(gb_gpu*(long_share+loc_share)):.0%} cut in their combined time. These are workload-transfer assumptions. The profiles record a steady training batch and include neither end-of-archive drain nor file processing. <a href="#codesign-profile">Table 14</a> · <a href="../data/benchmarks/results/fk/step_codesign_train96.json">Full v18.5 profile</a></p>
<p><b>Change the precision of the operation that repeats in every layer.</b> Stock attention forms a 12-bit nonnegative integer weight, splits it into two pieces, and makes two integer tensor-core products with V. We tried rounding each weight to <code>min(127, (P + 16) &gt;&gt; 5)</code> and using the same rounded values in the normalizer. That lets one signed-int8 product handle each key tile. Both directions use the new rule, preserve all windows and serialize a distinct model fingerprint. On the 96 MB archive, unzip moved from {p0[2]:.1f} to {p7[2]:.1f} s, zip from {p0[1]:.1f} to {p7[1]:.1f} s, and the ratio from {p0[0]:.3f}× to {p7[0]:.3f}×. The actual cost includes memory traffic, Q·K, the normalization divide and both local tiles. <a href="#codesign-archive">Table 13</a> · <a href="../data/benchmarks/codesign_p7.patch">Kernel change</a></p>
<h3 id="codesign-memory">8.3 Choose what stays in long memory</h3>
{rate_table}
<p>The discrete head search used ten 2,047-event clips from each of two fitting sources. Each of the 16 ablations restored one KV group with its two query heads. The top four were 5, 7, 3, 6 in layer 3 and 4, 6, 7, 5 in layer 10 (zero-based). Keeping the best two was sensitive to source. BCP Search still paid 5.00% extra coding bits. Keeping four brought every source below 1% extra bits on these clips. The full integer archive also charges the header and uses the actual rounded probabilities over complete 4K segments. <a href="#codesign-bits">Table 15</a> · <a href="../data/benchmarks/results/fk/codesign_routes.json">Clips and learned head order</a></p>
<details class="more fail"><summary>Learning one representative for every eight distant events lost more bits than a simple cutoff</summary><p>Train a per-KV-head linear selector of K and V plus eight position offsets on future teacher attention mass. During decoding, it only needs the completed block and a learned multiplicity correction. The last six complete blocks plus the current block stay raw. This fits a compact working set, but discarded keys can matter to different future queries. Relative to matched dense attention, the learned representative increased pooled teacher bits by 12.68%. Keeping only the last event cost 16.28%, and simple truncation cost 9.46%. Stop this design as tested. The diagnostic used 20 clips from each fitting source and 12 clips per evaluation source. The second panel uses the next 12 documents from each evaluation source. Both panels score the QAT checkpoint with dense FP32 attention in the two modified layers. They are likelihood tests. The GPU time and archive ratio for the representative model remain unmeasured. <a href="../data/benchmarks/codesign_memory.py">Training procedure</a> · <a href="../data/benchmarks/results/fk/codesign_memory.json">Results</a></p></details>
<p><b>Whole distant blocks have a much better ceiling.</b> Keep the current and previous two 16-event blocks, plus the four sinks. In layer 3 add four distant blocks of 16 real K/V entries, in layer 10 add twelve. This bounds a single aligned query group at 116 or 244 visible columns. Given the full teacher attention of the sixteen queries, choosing blocks by mass scored 0.20% fewer bits than dense attention. This hindsight choice sees future events. A causal rule using the first query and each completed block’s mean key instead paid 4.43% extra bits. The difference measures how much a cheap predictor might recover. It is especially large on BCP Search. <a href="#codesign-bits">Table 15</a> · <a href="../data/benchmarks/codesign_routes.py">Causal and hindsight implementations</a></p>
<p><b>Can zip send those block choices?</b> At full context, listing the selections separately for eight KV heads in each layer costs about {list_cost:.0f} bits per 16-event group under a uniform enumerative code, from 4 of 30 and 12 of 62 eligible blocks. On these clips the entire observed difference between causal and hindsight coding was only {route_budget:.2f} bits per group, averaged over all groups. Against the native dense model, the hindsight advantage leaves only {dense_credit:.2f} bits per group for all side information on these clips. The gross credit must cover the location, mode and any additional change in downstream coding cost. Learn a causal routing default, then consider a sparse rank or substitution only when it unlocks long-lived reuse and its complete archive price wins. The head mask already conveys its choices once in the shared model. <a href="#codesign-bits">Table 15</a> · <a href="#dp-rate">Sec. 7.2</a></p>
<p><b>Refit the output projections without adding a decoder operation.</b> The four long heads see information the short heads have lost. The existing output projection can learn to mix that information back into the residual stream. We captured the actual signed-int8 inputs to this projection in native and shortened models on the same 8 MB of fitting documents. At each long layer we fitted a regularized correction to its existing integer weights. The decoder runs the same matrix multiply and reuses the original per-row scales. On the 96 MB archive the unadjusted split gave {unfitted[0]:.4f}× and the adjusted one gave {fitted[0]:.4f}×. That recovered {100*(fitted[0]-unfitted[0])/(t0[0]-unfitted[0]):.1f}% of the ratio gap to v18.5. The full GB uses the pre-fit split. <a href="#codesign-archive">Table 13</a> · <a href="../data/benchmarks/codesign_refit.py">Integer fitting code</a> · <a href="../data/benchmarks/results/fk/codesign_refit.json">Measurements</a></p>
<details><summary>Integer output-projection fit</summary><p>Let X be the student’s activation rows, T the teacher’s rows, and W the stock int8 output matrix. Solve for D minimizing ‖X Dᵀ − (T − X) Wᵀ‖² + λ‖D‖², with λ equal to 10% of the mean diagonal of XᵀX. Fit layer 3, round and clamp W + D to the existing int8 weight grid, then collect layer 10 with the new layer 3 active. Each fit used {refit["fit"]["3"]["rows"]:,} sampled rows on verified matching token, slot, position and tile schedules. The procedure took {refit["fit_s"]:.1f} s after model setup. The two replacement matrices use {refit["asset_bytes"]/2**20:.2f} MiB as a separate research asset and replace the same number of weight entries in a consolidated model. The fingerprint distinguishes the fitted decoder. One zip and one exact unzip were timed for each refit arm. <a href="../data/benchmarks/results/fk/codesign_refit.json">Asset hash and timings</a></p></details>
<h3 id="codesign-gb-run">8.4 A full GB with ordinary archive gains</h3>
{gb_table}
{gb_text}
<h3 id="codesign-next">8.5 Which changes to pursue</h3>
<ol class=route>
<li><b>First, heal the fixed head split.</b> It keeps both query heads sharing a KV head on the same physical kernel path. The tested short heads in layer 10 use 181 positions inside a 256-column physical tile. A window of 245 also fits after reserving seven lookahead positions and four sinks. Test those extra 64 positions first. They add key/value reads but keep the tensor-core tile shape fixed. The 1,024-position layer used 1.74 ms per step and the 512-position layer used 1.17 ms. Price an extra long head separately in each layer. Search a few asymmetric head counts against exact integer coding bits on the fitting sources, then freeze the layouts. To protect difficult archives, score two fixed layouts on the sample v18.5 already takes for gain fitting. A model ID can select the layout once for the whole archive. Charge the extra zip scoring time and measure the complete ratio on fresh sources. Start from v27g and train Q/K/V and output projections with quantization-aware next-event loss plus a dense teacher on the actual 4K residual pair stream. Upweight examples where the dense and shortened models disagree, preserving an unweighted share of every source. Compare to an equally trained native model. Measure both zip and unzip with the integer kernels. The gain-only fit left the local rate gap nearly intact. The output-projection fit also left most of the measured gap. A broader heal earns its cost if it can recover the measured {gap_label} and preserve the time difference. <a href="#codesign-archive">Table 13</a> · <a href="#codesign-gb">Table 16</a></li>
<li><b>For a larger unzip gain, teach a router to fetch whole blocks.</b> Train on teacher attention aggregated over the next sixteen queries, but give the student only the first causal query and sketches of already-completed key blocks. Give the router a second candidate source the n-gram matcher already suggests. A previous occurrence of the decoded suffix can identify a distant block in the same segment, and the block immediately after it. Define ties and valid cache positions from the committed event prefix so zip and unzip reproduce the feature at different batch shapes. Learn whether those candidates beat the mean-key score. Distill output vectors as well as block mass, then fine-tune under event loss. Keep the full-range exception heads as a fallback. Before a longer training run, time the entire H100 path for scoring, deterministic top-k, gathering and attention. A speculative tile can straddle two aligned query groups and need both block lists. Charge those distinct reads, store speculative lists provisionally, and commit only accepted prefixes. Zip must reproduce the same first-query decisions at its larger tile size. Compare a fitted router against the +4.43% causal baseline and the hindsight result, then run the complete archive. A proposed target is at least 10% less unzip time at no more than 0.5% lower ratio, with zip no slower. <a href="#codesign-bits">Table 15</a> · <a href="#codesign-profile">Table 14</a></li>
<li><b>For speed in both directions, test the MLP as well as attention.</b> Gated up-projection, SiLU and down-projection take {(up["kernels"]["_igemm_gu_silu_b"]["ms"]+up["kernels"]["_igemm_down_b"]["ms"])/ub:.1%} of unzip and {(zp["kernels"]["_igemm_gu_silu_b"]["ms"]+zp["kernels"]["_igemm_down_b"]["ms"])/zb:.1%} of zip GPU busy time. Try a 2:4 weight mask learned during QAT along each projection’s reduction dimension, with the same nonzero weights and integer rounding on both platforms. Prepack the metadata once. Benchmark the complete sparse GEMM with the existing fused activation, block scales and requantization at the observed zip and unzip shapes before training. Halving both kernels would remove about 10% of unzip and 14% of zip <em>busy time</em> before overhead. These are sensitivity bounds for that assumed halving. Check integer equality against a dense matrix with identical zeros, then run a short matched teacher distillation. The single-dot attention result already shows that halving a count of tensor-core products gives a smaller wall-time gain when the memory reads and normalization remain. <a href="#codesign-profile">Table 14</a> · <a href="#codesign-archive">Table 13</a></li></ol>
<details><summary>Reproducibility and source data for the kernel study</summary><p>The immutable input hash, per-arm archive digests, exactness checks, head order, trainable gain sizes and Slurm allocation times are recorded with each run. The diagnostic uses the v27g QAT checkpoint. All archive checks use its exported int-v3 model. <a href="../data/benchmarks/codesign_tiles.py">Windows</a> · <a href="../data/benchmarks/codesign_gain.py">Gain fit</a> · <a href="../data/benchmarks/codesign_p7.py">Precision</a> · <a href="../data/benchmarks/results/fk/codesign_allocations.json">Allocated GPU time</a></p></details>"""
    return headline, section, cost_html


def frontier_budget():
    """Use the Fig. 2a long-segment fallback on the promoted 8K jobs."""
    jobs = {"2677832": {}, "2677833": {}}
    for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r.get("job") in jobs and r.get("version") == "ilogs-gpu-v18.11b-short-window-model"
                and r.get("arm") == "gb48/128/marker/gains"):
            jobs[r["job"]][r["set"]] = r
    totals = [0.0] * 4
    values = {}
    for name, weight in (("pairlogs", .75), ("enwik8", .25)):
        small = jobs["2677833"]["t1_" + name]
        large = jobs["2677833"]["rate_" + name]
        rate4 = jobs["2677832"]["rate_" + name]
        assert all(r["roundtrip"] for r in (small, large, rate4))
        assert large["unzip_stats"]["steady_tokens"] == 0 and large["segment"] == 8192
        rate = dict(rate4, stats=large["stats"], unzip_stats=dict(
            rate4["unzip_stats"], drain_s=large["unzip_stats"]["drain_s"]))
        z, u, parts = historical_estimate(small, rate)
        values[name] = [z, u, parts["zip_gpu"], parts["unzip_steady"]]
        totals = [a + weight * b for a, b in zip(totals, values[name])]
    return totals, values["pairlogs"]


def frontier_plan(timestamp):
    (zip_wall, unzip_wall, zip_gpu, unzip_steady), logs = frontier_budget()
    return f"""
<h3>Previous plan for v18.11 with gains</h3>
<p><b>Earlier summary.</b> At 8K, v18.11 estimates 10.6 min to zip and 14.7 min to unzip a decimal GB at 12.39×. I would first test whether its shorter trained windows can buy faster decoding with identical archives. The larger opportunity on logs is to encode a repeated passage with several changing fields as one reference plus its edits. For a gain that also transfers to prose, I would test an integer replacement for selected local attention layers. The proposed target is 20% less wall time in both directions at ≤0.5% relative ratio loss. Generated {timestamp} ET.</p>
<ul class=lead>
<li><b>First engineering test.</b> Size the KV and logits buffers for the work unzip actually submits. The allocation is calculable and the speed claim is easy to falsify. <a href="#frontier-cache">Sec. 2</a></li>
<li><b>Largest conditional gain.</b> Search the residual text for repeated passages with holes. Training on the edit stream would let the model advance once per reference and coded edit. <a href="#frontier-edits">Sec. 3</a></li>
<li><b>Broader model bet.</b> Replace whole local attention layers only where an integer sliding sum retains enough coding information and removes enough measured GPU time. <a href="#frontier-mixer">Sec. 4</a></li>
</ul>

<h2 id="frontier-budget">1. What counts as a significant gain over v18.11?</h2>
<p>Use the promoted <code>kvw2_B</code> model, the 8K archive settings and the ordinary depth-seven n-gram decoder with a 0.25 draft-row budget. The 4K point is slightly faster to unzip at 13.9 min, but its 12.00× ratio misses the proposed 8K rate budget. On the published scale the new target is <b>8.48 min zip, 11.76 min unzip and at least 12.33×</b>, using the rounded 8K reference. On each real archive, compare against its own same-job v18.11 ratio. <a href="01_runs.html#fig-2a">01, Fig. 2a</a> · <a href="../ilogs/versions.py">Version definitions</a></p>
<p>Of the estimated {zip_wall/60:.1f} zip minutes, {zip_gpu/60:.1f} are GPU coding. Of the {unzip_wall/60:.1f} unzip minutes, {unzip_steady/60:.1f} are steady decoding. With the other costs fixed, the target requires removing <b>{20*zip_wall/zip_gpu:.0f}% of zip GPU time and {20*unzip_wall/unzip_steady:.0f}% of steady unzip time</b>. A better speculator can save decoder rounds. Zip already teacher-forces the known input, so a similar zip gain needs fewer rows, cheaper layers or less preparation.</p>
<details class=more><summary>How much of the 8K point was actually measured?</summary>
<p>Job 2677833 decoded 10,450,963 events in 1,431 PairLogs segments and 16,032,309 in 1,990 enwik8 segments on the roughly 64 MiB cuts. Both had capacity for 2,449 slots. Both report zero steady tokens because the entire queue fit at admission. The figure takes the same model’s measured 4K steady rates from job 2677832, uses the 8K drain once, and applies the repository’s per-GB estimator to the small archives. The normalized ratio weights prose one quarter and the three PairLogs agents one quarter each. These are estimates. The cited ledger has no timed full-GB v18.11 row.</p>
<p>The zip GPU and steady unzip estimates in seconds per GB are {logs[2]:.0f} and {logs[3]:.0f} for PairLogs. The corresponding enwik8 components contribute the remaining quarter of the weighted time budget. Gain fitting, CPU preparation, load, capture and drain have different scaling rules. Time every stage again if the method changes the representation. The full enwik9 run in the earlier study used v18.5. <a href="../data/benchmarks/long_bench_table.py">Estimator</a> · <a href="../data/benchmarks/results/v15_gb/bench.jsonl">Run ledger</a> · <a href="#codesign-gb">Historical Table 16</a></p>
</details>

<h2 id="frontier-cache">2. Give zip and unzip different cache layouts</h2>
<p>Zip can write 256 positions from one stream in a call. Unzip can write at most eight, including drafts. Today both reserve enough history for zip. The trained model also asks four of the eight KV heads in layers 3 and 10 to see only 245 recent positions, yet each short head occupies the longer layer ring. Keep every attention mask and integer operation. Allocate the extra history only to the direction and heads that can use it. <a href="../ilogs/engine.py">Ring sizing</a> · <a href="../ilogs/engine_coder.py">Coder</a> · <a href="../ilogs/engine_intv3.py">Integer engine</a></p>
<p><b>What the arithmetic buys.</b> Stock KV payload is 13.625 MiB per stream. A decode ring sized for eight rows uses 6.875 MiB. Splitting the two mixed layers as well gives <b>5.750 MiB</b>. A 35 GB KV budget then holds 5,804 streams on paper, up from 2,449. Even before the slot limit, scratch space and GPU saturation, a second allocation intervenes. At the two observed vocabulary widths the old logits index guard allows only 4,001 and 3,476 streams. The ordinary gated graph actually projects about 1.25 rows per stream and reserves space for eight. At 2,449 slots, sizing that buffer to the largest eligible gated graph would reduce its int32 payload from 4.90 to 0.77 GiB on PairLogs and from 5.64 to 0.88 GiB on enwik8. These are allocation sizes. Kernel traffic and elapsed time need their own measurements.</p>
<details class=more><summary>Layout, graph capture and exactness tests</summary>
<p>Per KV head the current allocation counts 64 sink-block positions plus 64 × ceil((window + maximum writes − 1) / 64) ring positions. Each position uses 128 int8 K values and 128 int8 V values. Nine layers have window 53, three have 117, and the other two have parent windows 512 and 1,024. Give each contiguous physical head group its own stride and ring modulus. Preserve logical head IDs at projection and output. Keep the 256-row zip layout, or reuse a memory arena between directions after retiring graph pointers. Include any reallocation and capture cost in wall time.</p>
<p>For each allowed graph shape compute the actual maximum row count and every int32 offset bound, including optional drain rows, markers, padding and the ungated path. Keep graph buffers at stable addresses. Check integer CDFs and archive hashes across prefill widths, ring wraps, rejected seven-token drafts, sink boundaries, marker deferrals and interleaved slot reuse. Also decode an existing v18.11 archive. <a href="../ilogs/engine_coder.py">Graph allocation and admission</a></p>
</details>
<p><b>Decision.</b> Compare old and short layouts at the same active-slot and graph shapes, then sweep admission limits separately on a stream long enough to refill the queue. Record events/s, peak allocated memory, graph rows used versus padded, cache traffic and drain time. More in-flight streams help only if they shorten elapsed time. Stop at the simplest layout if the same-job full-GB gain is below 5% unzip with identical bytes and zip within timing noise. The historical slot sweeps make this a low-cost diagnostic, a poor basis for forecasting 20%.</p>

<h2 id="frontier-edits">3. Encode a repeated passage once and model its edits</h2>
<p>The best opportunity for a joint ratio and speed gain is a recurring body passage with several short changes. Ordinary archive copies need a long contiguous match. Pair packing handles two adjacent tokens. After both, a tool response may still contain the same sentences separated by a changing path, status and error message. If those gaps split the match into short pieces, one backward reference with three literal fields can replace several addresses, intervening common text and their transformer updates. Search the body after hoisting, typed fields, exact copies and pair packing. Count only the incremental work saved over v18.11, including any good copy displaced by the new parse. A segment that has no profitable command keeps its native representation, with its mode signaling charged.</p>
<p><b>A decodable command.</b> Start with ordered literal spans and bounded variable-length holes. Put reusable skeletons in a length-delimited archive dictionary, paid once, before the independent segment streams. An entry expands to a fixed sequence of byte-exact literal spans and numbered holes. Code its ID, hole boundaries or lengths, and the hole values. Allow a literal mode for every segment. For example, a tool result might repeat “opened [path] after [count] retries” inside a longer diagnostic. One dictionary entry specifies both boundaries and their order. At a command the decoder already knows the skeleton and which field comes next. Train one summary embedding from the fixed spans and a field-position embedding, then feed one command event followed by the actual hole events. The model sees their relationship and all downstream literals are priced in this new context. Expand to original text outside the transformer. A dictionary chosen from later input is legal because it is transmitted first. Cross-segment references to undecoded text would serialize the decoder.</p>
<p><b>Why the three parts need one another.</b> A parser alone can save symbols and ruin the probabilities of the fields that remain. A model trained on ordinary text expects the missing prefix. Distill from the full-context teacher on aligned hole and following-literal targets, using true coded length on the complete command stream as the objective. Precompute the integer summary representation of each transmitted skeleton once per archive. Zip teacher-forces the compact event sequence in dense tiles. Unzip feeds the same summaries and field events to the existing gate and batches ready segments by shape when the queue is deep enough. Copied words need no deep KV updates. Charge dictionary construction, embeddings, expansion and any lost parallelism. An identical syntax with a generic splice marker isolates the value of training.</p>
<p><b>A second saving unlocked by the same command.</b> Some holes are closed sets such as status codes. Once the skeleton has identified the field, both sides know its small alphabet before decoding the value. Train a field-conditioned integer head with an escape to the ordinary literal code. Batch ready holes of the same alphabet and score only those columns. One command can then remove the fixed words <em>and</em> the full vocabulary projection for common field values. Time gather, scatter, escapes and small queues. Enable this head only where those costs are below a dense batch on the same transformed stream. Field types, alphabets and escape payloads must be shared model constants or included in the dictionary.</p>
<p><b>When a hint earns its place.</b> A default draft that succeeds still decodes its arithmetic intervals. Removing those intervals can improve ratio only if they cost more than the complete replacement code. For each candidate count <i>saved bits = old intervals + displaced old metadata − command and field bits − dictionary share − downstream bit increase</i>. A very predictable phrase can cost less than its address. A runner-up command is interesting when one paid branch identifies several subsequent events and removes their model rows. Selection by zip’s knowledge of the answer must itself be decodable, including where commands occur. Reserve an explicit command/literal alphabet or charge a separate position stream, including all zero-use blocks and terminations.</p>
<details class=more><summary>Training-only search and an illustrative break-even case</summary>
<p>As an illustration, replacing 24 old intervals worth 30 bits with a 12-bit address and command, 9 field bits, 3 amortized dictionary bits and a 2-bit downstream penalty saves 4 bits. If those intervals cost 10 bits the same command loses 16. Measure actual packed integer intervals, header and follower losses. Count rows after running the baseline’s gate on the same streams. A long repeat the gate already takes in one graph has a smaller timing value than multiple short failed continuations.</p>
<p>Mine variable gaps between two or more exact anchors in training-only residual bodies. Give the DP edges for native literals, native copies and each candidate command. Price edges in coded bits plus separate zip and unzip seconds weighted by the two target budgets. Estimate seconds from measured costs for graph shapes and full-queue replay, including the last jobs to finish. For dictionary selection, pool benefits across uses and pay each dictionary entry once. Freeze the dictionary, rerun the segment DP and reprice only changed segments under the new model. Because context and queue interactions cross an edge, this is an approximate search. Verify the chosen parse by encoding it. Bound zip search by one indexed pass and a capped shortlist. A development-only two-pass oracle gives an upper bound on selectable benefit within this candidate set before paying for a student.</p>
</details>
<p><b>Stop rule.</b> If prose gets no benefit, a logs-only method must remove at least {20*zip_wall/(.75*logs[2]):.0f}% of PairLogs GPU coding time on zip and {20*unzip_wall/(.75*logs[3]):.0f}% of PairLogs steady time on unzip to move the weighted point by 20%, with other costs fixed. First measure that optimistic coverage after ordinary copies, and measure complete bit cost separately. If the miner cannot expose that much work, report the smaller attainable gain. If the representation can improve ratio but search makes zip slower, retain it only as a separate ratio/speed trade-off. <a href="#archive-copy">Previous copy results</a></p>

<h2 id="frontier-mixer">4. Train local layers that support an exact parallel scan</h2>
<p>The highest-upside model change for <em>both</em> prose and logs is to make some local layers cheaper on every event, including misses. Keep both long-context layers. In selected 53- or 117-position layers, test a small bank of content-weighted sliding sums in place of softmax attention. Start with one complete layer and two or four nonnegative integer key features per head. The query mixes those features so the layer can still retrieve different values for different tokens. A few learned recent-position taps can preserve word order. Select additional layers by held-out coding cost per microsecond saved.</p>
<details class=more><summary>The arithmetic contract between training, prefill and speculative decode</summary>
<p>For each feature, maintain <i>S = Σ k(x) v(x)</i> and <i>Z = Σ k(x)</i> over the visible window. Form the output as the query-weighted sum of S divided by the query-weighted sum of Z, with one specified final integer rounding and a defined zero-denominator case. Include sinks separately and count each position once. Quantize features and values before summation. With keys in [0,15] and |v| ≤ 127, even a full 8,192-position prefix component has magnitude at most 15,605,760. Use checked int32 sums for that bound and widened arithmetic for query weighting. Reset per segment, give each new tensor its own overflow proof and avoid saturation inside a scan. Integer addition now gives the same result for a tile scan on zip and a running update on unzip.</p>
<p>Zip can form local prefix differences in tiles and carry boundary totals. Unzip adds the new contribution and subtracts the evicted one from compact per-slot state. Evaluate speculative rows against a temporary prefix of at most eight updates. Commit the accepted prefix only, keep evicted keys and values available until then, and test that the last committed state represents exactly the consumed input rows at ordinary steps, markers and segment ends. Prototype a packed projection, update and output requantization. Record the cost of scratch and rollback. Materializing every feature-by-value outer product into HBM could erase the saving.</p>
</details>
<p><b>What would make it significant.</b> Replacing just the softmax reduction leaves projections, KV stores and launches on the critical path. Replacing a complete trained local layer’s attention path can remove the old Q/K transforms, window scan and softmax together. Keep the residual and MLP in the first pilot. Use the packed v18.11 teacher, integer forward arithmetic in training and true-symbol loss on post-parse events. Compare a layer trained with the original attention at the same token budget. Test ordering-sensitive code, prose and agent text separately. A low-dimensional sum may lose exactly the rare retrievals that pay for attention.</p>
<p><b>Stop rule.</b> First measure the whole replaceable path’s share <i>f</i> of each direction’s actual wall time, then time the proposed path at zip tiles and real gated unzip shapes. A replacement costing fraction <i>r</i> can save at most <i>f(1−r)</i> before added overhead. If the layers account for 30% of wall and the replacement costs a third, 20% is possible. At a 15% share even a free replacement falls short. Reject a large heal if the cost ceiling or held-out integer bit loss already misses the budget. The proof of scan exactness solves one implementation objection to recurrent layers. Retaining the teacher’s coding power is the open question. <a href="01b_plan.html#h-sec-10-2">01b, Sec. H10.2</a></p>

<h2 id="frontier-test">5. How to decide which change earned the time</h2>
<ol>
<li><b>Establish the 1 GB reference.</b> Time stock v18.11 at 8K with default speculation on one H100. Record original bytes recovered, complete archive ratio, zip and unzip wall time, GPU and CPU stages, capture, drain, committed events, verification rows, graph calls and active slots. Include the newly registered v18.11 no-gains ablation as a zip control. Freeze the gain payload for bit-identity checks, then include production gain fitting and all CPU overlap in end-to-end timings. Store per-source results. Report cold load and capture exactly once. The 8K estimates above set priorities until this measurement exists.</li>
<li><b>Spend training data first.</b> Use split-0 <code>ccbench</code> and <code>agent_waste</code> for development, holding out whole sessions and checking content hashes. Fit on a disjoint training partition, including disjoint training prose for the layer study. Freeze the miner, dictionary selection rule, gates, model and kernels before the 1 GB mixture of <code>hermes_traces</code>, <code>bcp_search</code>, <code>swe_chat</code> and <code>fineweb_edu</code>. That mixture has been used in earlier experiments. Add a fresh source-disjoint confirmation archive and check frozen enwik9 for prose transfer. Keep the published evaluation sets out of model and threshold selection. <a href="../data/benchmarks/passdp_data.py">Training manifest builder</a></li>
<li><b>Measure the interaction.</b> Time four arms on identical bytes in alternating same-job order. Use stock, the new model/format with a reference executor, stock with the applicable scheduling/allocation changes, then the full combination. Also run the same command stream with and without trained summaries, and identical mixer arithmetic with reference and fused kernels. Compare elapsed seconds separately for zip and unzip. If times are T00, T10, T01 and T11, the extra saving beyond adding the individual time reductions is <i>T10 + T01 − T00 − T11</i>. Report the independent fractional prediction <i>T10 × T01 / T00</i> as well. An unchanged stock path under a specialized kernel is an identity control. For example, removing easy events may concentrate misses, shrink the ready queue and reduce the value of extra slots. Recalibrate the gate on development and rerun fixed-capacity and full-capacity timings on the transformed stream before combining gains. Repeated pairs and different inputs must resolve any claimed interaction above run-to-run spread.</li>
<li><b>Promote on complete archives.</b> Publish ratio and separate times for every workload, including quiet prose where the parser should bypass itself cheaply. Charge all signaling, dictionary and model-specific header bytes, zip search, fitting and expansion. Verify identical archive bytes for the cache change and byte-exact source recovery for every new format, with a versioned integer reference decoder. Quote the 20% target on the weighted published scale and the per-archive changes side by side. Keep ratios within 0.5% of each matched reference for the speed candidate. Credit any ratio improvement only after the whole archive shrinks.</li>
</ol>
"""


def weighted_baselines():
    """Use the same small/rate pairs and long-segment fallback as Fig. 2a."""
    # Ratios are the published, normalized Fig. 2a values, in GB / 10 MB order.
    pins = [
        ("18.11-no-gains", 8, "2677925", 12.14, 11.98),
        ("18.11-no-gains", 4, "2677924", 11.76, 11.61),
        ("18.11-no-gains", 2, "2677923", 11.50, 11.35),
        ("19.4", 8, "2678282", 12.26, 12.09),
        ("19.4", 16, "2678281", 12.31, 12.14),
    ]
    ref4 = {"18.11-no-gains": "2677924", "19.4": "2678283"}
    jobs = {job: {} for job in {x[2] for x in pins} | set(ref4.values())}
    for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("job") in jobs and row.get("arm") == "gb48/128/marker":
            jobs[row["job"]][row["set"]] = row
    out = []
    for version, segment, job, ratio, ratio10 in pins:
        totals = dict.fromkeys(("z", "u", "z10", "u10", "zip_gpu", "unzip_steady", "zip_cpu"), 0.)
        for part, weight in (("pairlogs", .75), ("enwik8", .25)):
            a, rate = (jobs[job][prefix + part] for prefix in ("t1_", "rate_"))
            assert all(r["version"] == "ilogs-gpu-v" + version and r["segment"] == segment * 1024
                       and r["roundtrip"] for r in (a, rate))
            source = rate
            if not gb_steady(rate):
                r4 = jobs[ref4[version]]["rate_" + part]
                assert gb_steady(r4) and r4["roundtrip"]
                source = dict(r4, stats=rate["stats"], unzip_stats=dict(
                    r4["unzip_stats"], drain_s=rate["unzip_stats"]["drain_s"]))
            z, u, parts = gb_estimate(a, source)
            # mb10_estimate's time interpolation is independent of its ratio inputs.
            _, z10, u10 = mb10_estimate(a, rate, a["ratio"], a["stats"]["mask_bytes"])
            for key, value in (("z", z / 60), ("u", u / 60), ("z10", z10), ("u10", u10),
                               ("zip_gpu", parts["zip_cal"] * parts["zip_gpu"] / 60),
                               ("zip_cpu", parts["zip_cal"] * parts["zip_cpu"] / 60),
                               ("unzip_steady", parts["unzip_cal"] * parts["unzip_steady"] / 60)):
                totals[key] += weight * value
        totals.update(label=f"v{version} · {segment}K", ratio=ratio, ratio10=ratio10,
                      score=1.2 * totals["z"] + totals["u"])
        out.append(totals)
    return out


def weighted_plan(timestamp):
    points = weighted_baselines()
    base, newer = points[0], points[3]
    score = base["score"]
    rows = []
    for i, p in enumerate(points):
        delta = p["score"] - score
        diff = "" if i == 0 else f' <span class="dd {"pos" if delta < 0 else "neg"}">({delta:+.2f})</span>'
        rows.append(("ref" if i == 0 else "", [p["label"], f'{p["ratio"]:.2f}×',
                     f'{p["z"]:.2f}', f'{p["u"]:.2f}', f'{p["score"]:.2f}{diff}',
                     f'{p["ratio10"]:.2f}×', f'{p["z10"]:.1f}', f'{p["u10"]:.1f}']))
    baseline_table = table(0, "One-H100 estimates on Fig. 2a’s mixture. GB times are minutes per decimal GB. "
                           "Score is 1.2 × zip + unzip, from unrounded times. Parentheses give score change from "
                           "v18.11-no-gains at 8K, blue for faster. Small-archive times are seconds for one decimal "
                           "10 MB archive. Ratios are input bytes divided by compressed bytes on the figure’s normalized scale.",
                           ["Version · events/segment", "GB ratio", "GB zip", "GB unzip", "GB score",
                            "10 MB ratio", "10 MB zip", "10 MB unzip"], rows, "weighted-baseline")
    return f"""
<h3>The earlier v18.11-no-gains comparison</h3>
<p><b>Historical summary.</b> At 8K, <code>ilogs-gpu-v18.11-no-gains</code> scores <b>{score:.2f}</b> on 1.2 × zip time + unzip time per GB, at {base['ratio']:.2f}× compression. v19.4 at 8K scores {newer['score']:.2f} at {newer['ratio']:.2f}×. Start with the faster zip path and bring over the byte-identical kernel and CPU improvements. My first new format experiment would keep a single archive-wide copy dictionary but let groups of segments use smaller output vocabularies. That could shorten the vocabulary projection and let GPU coding start while the CPU prepares later groups. Generated {timestamp} ET.</p>
<ul class=lead>
<li><b>First measurement.</b> Pin the engine as well as the model. Recent code enables several faster kernels even when the older version name is selected. <a href="#weighted-backport">Sec. 2</a></li>
<li><b>Largest plausible joint gain.</b> Test group vocabularies and CPU/GPU overlap together. In parallel, screen fixed 2:4 sparse weights on the existing integer projections before spending training time. <a href="#weighted-support">Sec. 3</a> · <a href="#weighted-sparse">Sec. 4</a></li>
<li><b>Transfer and small archives.</b> Freeze choices before seeing the incoming data. For proposals tied at 1 GB, use paired cold-start timings on actual 10 MB archives. <a href="#weighted-restart">Sec. 5</a> · <a href="#weighted-transfer">Sec. 6</a></li>
</ul>

<h2 id="weighted-objective">1. The score and the compression budget</h2>
<p>Minimize <b>S = 1.2Z + U</b>, with both wall times measured on the same 1 GB archive. An extra minute of zip must save more than 72 seconds of unzip. I use 8K as the high-ratio reference. At 4K the score falls, but so does the ratio, from 12.14× to 11.76×. I would show the full trade-off and use a proposed 0.5% relative ratio-loss budget on each matched input for speed candidates. A 10% score reduction means {0.9*score:.2f} or lower at comparable ratio. The 10 MB result breaks a 1 GB tie. <a href="#weighted-baseline">Table 0</a> · <a href="01_runs.html#fig-2a">01, Fig. 2a</a></p>
{baseline_table}
<details class=more><summary>What was measured, what was estimated, and the actual enwik9 check</summary>
<p>Times use the published three-quarters PairLogs, one-quarter enwik8 mixture. The GB estimator calibrates zip by 1.09 and unzip by 0.93 using real enwik9 runs. PairLogs inherits the prose calibration. The 8K ablation rate cuts both recorded zero steady tokens. The figure borrows the 4K steady rate and charges the 8K drain once. The 10 MB panels interpolate between complete 5.9–8.0 MB and roughly 64 MiB archives, adding model load once. They are useful estimates until the direct timings arrive. <a href="../data/benchmarks/long_bench_table.py">Estimator</a> · <a href="../data/benchmarks/results/v15_gb/bench.jsonl">Raw timings</a></p>
<p>Job 2677975 includes a real 1 GB enwik9 <code>nogains [gb1]</code> arm on the v18.11 model. It round-tripped at 8.892× and took 13.31 min zip and 17.62 min unzip in the recorded archive calls. The tuned arm took 14.32 and 17.55 min at 9.257×. Model load was reported separately. On this prose file the ratio cost of removing tuning is visible. For new comparisons include identical load conventions and count the original bytes, every header and every stream. <a href="../data/benchmarks/results/v15_gb/bench.jsonl">Job ledger</a></p>
</details>

<h2 id="weighted-backport">2. Keep the fast zip recipe and isolate what v19 improved</h2>
<p>The reference uses <code>kvw2_B</code>, shared token pairs, archive-wide copies at 48/128 and the depth-seven speculative decoder with a 0.25 extra-row budget. Per-archive gain fitting and optional copy DP are off. Against this recipe the v19.4 8K point buys about {base['u']-newer['u']:.2f} min of unzip at an extra {newer['z']-base['z']:.2f} min of zip. That comparison mixes model, parser, kernels and job conditions. The experiment worth running is the historical ablation, fused QKV/norm/RoPE/KV-store alone, faster CPU preparation alone, then both, with the same model, fields, copy decisions and archive format. Pin the old source revision or verify each feature switch by trace. Require identical archives in all four arms. <a href="../ilogs/versions.py">Version definitions</a> · <a href="01b_plan.html#tab-0-now">01b, Table 0d</a></p>
<p>On the published estimate, GPU zip accounts for {base['zip_gpu']:.2f} min, CPU zip for {base['zip_cpu']:.2f}, and steady unzip for {base['unzip_steady']:.2f}. Hiding half the entire CPU zip component could save at most {0.6*base['zip_cpu']:.2f} score minutes, before synchronization overhead. Later same-job runs found 5.1% lower GPU zip time for the fused kernel on 256 MB prose and 19% less preparation time for a different CPU change. Each applied to a different portion of the workload. Retime the combined control before assigning any benefit to a new model. Keep the tiktoken/native-tokenizer studies in the existing work queue. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>

<h2 id="weighted-support">3. Keep long-distance copies and make the output vocabulary local</h2>
<p><b>First new experiment.</b> v18.11 builds a single bitmap of packed output IDs after processing the whole archive. On its 8K cuts the small PairLogs archive had 29,138 active IDs versus 67,088 on the larger cut. Prose had 51,142 versus 77,218. These cuts contain different documents. The numbers motivate measuring vocabulary growth inside a single GB. They do not predict what any particular grouping will save. <a href="../ilogs/gb_archive.py">Archive preparation</a> · <a href="../data/benchmarks/results/v15_gb/bench.jsonl">Job 2677925</a></p>
<p>Group complete 8K segments into contiguous bands. Keep one global copy address space, the frozen model and the shared pair IDs. Give each band the exact sorted set of residual event IDs that appear there. Send a count and a compressed bitmap or delta list before its range streams. The decoder can then build the same packed integer head. The transformer still sees the original event IDs. A draft outside the band’s output set cannot consume an interval. The splice marker remains an input-only event. Price the new integer normalization and CDF floor, bitmap, framing and all range-coder endings. Compute each support before encoding the band so every rare ID in it has a valid interval. This uses no learned domain classifier.</p>
<p><b>Where the interaction comes from.</b> Smaller support saves projection and CDF work and can reduce bits by removing mass from impossible IDs. Sealing a band also removes the need to wait for the <em>final</em> archive-wide vocabulary. Once its field decisions, backward copies, pair boundaries and marker positions are final, zip can teacher-force that band while CPU workers prepare the next. Keep the backward source index across bands so earlier files still provide long copies. Emit a directory of band offsets at final assembly. For unzip, use a small number of width buckets and stable head buffers, grouping ready segments that share a mask. Measure gather, mask upload, padding, capture and end-of-queue time. On 10 MB a single band is the natural control.</p>
<details class=more><summary>What must be true for the pipeline to pay</summary>
<p>Begin on already-prepared streams. On the same training GB, measure actual support, overlapping IDs, bytes per mask, changes in coded bits and the distribution of live rows for band sizes such as 16 and 64 MB. Then prototype CPU/GPU overlap. The existing field side tables and global copy parse are additional barriers. A proof of stable prefixes must account for thresholds, a match extending over a cut, and pair carry at the boundary. If a transform needs the full input, run that decision in a costed preliminary pass or keep it as an explicit barrier. Charge any shortened match or changed field choice to the resulting archive. Changing the bitmap alone cannot hide all of preparation.</p>
<p>Separate four arms on identical inputs: one global support with serial prep, band supports with serial prep, one known global support with overlapped prep, and band supports with overlapped prep. Charge the pass needed to know global support in the third arm. For decode, test one band at a time against batching compatible bands. Count the times the decoder falls below its efficient batch sizes. A staged tensor-core projection and a CPU parse may contend for memory bandwidth. Measure end-to-end elapsed seconds.</p>
</details>
<p><b>Go or stop.</b> At a hypothetical raw 12.14× ratio, a 0.5% relative loss allows about 414 kB net overhead per GB. At 11.98× on 10 MB it allows only 4.2 kB. Recover mask bytes through shorter payloads or use the one-mask mode and charge its flag. Before changing the engine, require a measured mask/coding budget and a timeline that can plausibly recover {0.10*score:.2f} weighted minutes. If the head is a small share and preparation remains serialized, prioritize the simpler backport.</p>

<h2 id="weighted-sparse">4. Train weights in the exact sparsity pattern the integer kernels can skip</h2>
<p>For a speedup that transfers across text types, test fixed 2:4 weight sparsity on the large gate/up and output projections. Keep two weights per aligned group of four along the GPU instruction’s reduction axis. All streams then execute the same tile program, including n-gram misses. A trained mask plus a sparse integer tensor-core kernel can save multiplies and weight traffic without sorting tokens into experts. The main uncertainty is how much of v18.11’s already-fused wall time remains removable at a tolerable bit cost. <a href="../ilogs/engine_intv3.py">Integer projections and epilogues</a> · <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a></p>
<p>Test one eligible shape first. Feed <em>identical pruned weights</em> through the dense and sparse paths and compare integer outputs. Keep the existing SiLU, scale and requantization epilogue in the timing. For the down projection each 128-column block has its own exponent. A sparse implementation must retain the block partials and exact shift order. Include metadata loads, layout packing once per model load, register spills and a dense fallback for small batches. A dense kernel running the same zeros is an exact CPU/Mac reference. Retraining cannot rescue an operator whose measured wall-time share is too small.</p>
<p>Only if the kernel clears that screen, prune gradually on training-only post-parse events and distill the frozen ablation’s CDFs alongside true-symbol loss. Use an equally trained dense control. Try a consistent channel permutation inside each quantization block before fitting the mask, with the paired gate/up outputs and corresponding down inputs permuted together. This permutation can change which down-projection weights share a group of four. A permutation of gate/up output rows alone cannot change their input-axis sparsity. Verify the dense permutation’s integer outputs first. Time the original dense model, pruned weights on the dense kernel, the same weights on a sparse kernel, and the sparse kernel with its fused epilogue. The last three arms share weights. Measure scored bits by source and time both full zip tiles and the much smaller drain shapes.</p>
<p><b>Cost screen.</b> If the eligible projections account for fractions <i>fZ</i> and <i>fU</i> of total zip and unzip wall, and the measured path costs fractions <i>rZ</i> and <i>rU</i> of its old time, the optimistic score saving is <i>1.2Z·fZ(1−rZ) + U·fU(1−rU)</i>. For example, if the eligible share is 25% in both directions, a 1.7× kernel saves about 10.3% of the score before overhead. At a 10% share it saves only 4.1%. Verify the H100 supports the needed sparse int8 layout and useful epilogue at the observed shapes before scheduling a heal. A published peak throughput cannot settle this.</p>

<h2 id="weighted-restart">5. Use 10 MB to choose among competitive GB formats</h2>
<p>A higher-risk route is to make short segments compress like long ones. The 4K no-gains point saves about 3.3 s of estimated unzip per 10 MB relative to 8K. It would need about 3.1% fewer total coded bits to regain the 8K ratio at a uniform relative improvement on the same mixture. Train a frozen encoder that maps the <em>immediate preceding</em> packed context at each 4K cut to one small codebook ID. Send the IDs in the segment directory. A lookup initializes a few trained attention sink vectors for each segment. All segments can start together. The earlier fixed primer decoded one shared prefix in a separate batch and doubled small-file unzip latency. A local ID costs bits at every boundary but requires no initial autoregressive batch. <a href="#weighted-baseline">Table 0</a> · <a href="01b_plan.html#tab-1">01b, Table 1</a></p>
<p>Measure the cut penalty before training. Run the same events with a cold 4K reset versus an 8K parent, split the excess bits by distance from the cut and give the seed a paid budget, for example 8 or 16 bits per boundary. For a cheap oracle, predefine a small codebook on training data and measure the best per-cut ID on disjoint development sessions. If even that choice, fully charged, misses the ratio budget, stop. Otherwise distill the 8K continuation into a 4K student conditioned on those IDs. Zip should select them from a small causal feature encoder in one pass. Charge model load, header, lookup kernels, virtual KV writes and the residual loss on later positions. Compare with no ID, a constant ID, and dense per-cut oracle selection. Credit a 10 MB benefit only after the GB score and ratio are competitive.</p>
<p><b>Tie rule.</b> As a proposed operating tolerance, call candidates tied when the paired 95% interval for the relative GB score difference lies inside ±1% and both clear the agreed ratio budget. A wide interval calls for more repeats. Among ties, compare <i>1.2Z + U</i> in seconds on matched, cold, exactly 10,000,000-byte archives, showing zip, unzip and ratio separately. Use new processes, identical cache policy, and charge startup, model load, graph capture, header work and drain once. Also show warm times separately. Mixing many small archives into one busy GPU batch answers a different deployment question.</p>

<h2 id="weighted-transfer">6. Which changes are most exposed to overfitting?</h2>
<p><b>There is direct historical evidence.</b> The round-three pilot used 6.2% fewer bits than the base on PairLogsLong, which was in its training data, but 1.8% more on the strict 0.1%-overlap agent set. The same pilot went from +1.8% bits at the strict cutoff to −0.6% at the 5% cutoff. For the dropped archive tuner, in-sample PairLogs gains were about 1.8% in ratio and nearly vanished on withheld files in the estimator’s ablation. The v19 head-cluster scorer cost +0.37% bits in sample, +1.55% on held-out healing rows, and roughly +4–7% on the evaluation sets. These are three different comparisons. None measures the transfer gap of the current <code>kvw2_B</code> ablation on the incoming data. <a href="02_finetune_qwen_log_compression.html#tab-27">02, Table 27</a> · <a href="01b_plan.html#tab-0-ft">01b, Table 0c</a></p>
<p><b>Where I would look now.</b> The model’s 50/20/30 agent/log/general healing mix, selected KV heads, shared pair dictionary, and copy or typed-field thresholds favor patterns in the development mixture. Repeated selection on six PairLogs sessions and eight prose slices can favor the winning setting even without literal training overlap. A fresh tool version or renamed field can change pair coverage, copy density and n-gram acceptance at the same semantic content. Exact fusion and byte-identical CPU changes have no path to changing coding loss on identical input. Their speed can still reverse with different batch sizes, masks or CPU load. A supervised sparse mask or restart code also needs independent transfer evidence.</p>
<ol>
<li><b>Freeze before opening the new corpus.</b> Record model and code hashes, kernels, band widths, sparsity masks, seed codebook, segment rules, score weights, ratio guardrail and tie rule now. Use training-only corpora for iteration, reserving entire sessions and source families for development. Group by upstream repository/project or conversation and serializer family. Audit exact hashes plus near-duplicate token windows on raw and normalized text against fitting data and previously used benchmark documents. Keep the strict-overlap subset and report how much data it retains.</li>
<li><b>Separate drift from memorization.</b> On the incoming similar data compare frozen stock, byte-exact backports and each changed model/format on the same archives. Split by source/tool version and low/high overlap. Record component changes in body, vocabulary maps, copies and headers, plus event density, draft acceptance and live rows. Compare the ratio differences with a source-balanced weighting as well as the published weighting. A falling hit rate with stable per-event bits points to a different problem from rising bit loss on low-overlap continuations.</li>
<li><b>Make the timing decision on real archives.</b> Time separate 1 GB log and prose archives and matched 10 MB cuts with fixed original bytes and byte-for-byte round trips. Alternate arm order on the same H100 and CPU allocation, pairing repeats. Resample independent source archives or session groups for content uncertainty and paired repeats for timing noise. Treat one GB archive as one composition, with no claim of a population interval from its dependent segments. Report per-source ratios and scores, worst-source regression, and tail latency. Keep the incoming set as a one-shot confirmation. If it changes a design choice, evaluate that revision on another untouched cohort.</li>
</ol>
<h3 id="pairlogs-holdout">6.1 A blind test on long PairLogs sessions</h3>
<p><b>Use new shards.</b> PairLogsLong already supplied the two longest converted OpenCode, Claude Code and Codex sessions per agent. Although the headline benchmark cuts them to about 1 MB each, other experiments used whole sessions. The current local conversion contains 591 sessions totaling 104.5 MB raw. Only 16 reach a decimal MB, and a previous rate benchmark consumed 591 inputs (103.6 MB minified, job 2670756). Reserve that collection for development and historical comparison. The incoming material can provide an independent same-source test if its sessions, projects and re-exports were kept out of training and selection. <a href="../data/benchmarks/results/v15_gb/bench.jsonl">Rate-run ledger</a> · <a href="02_finetune_qwen_log_compression.html#tab-27">02, Table 27</a></p>
<ol>
<li><b>Choose the sessions without their compression results.</b> Define long as at least 1 MB raw, then sample whole sessions within agent and length bands. Match tool versions and length mix to the familiar workload in the primary cohort. Keep a later tool version, serializer or independent log source as a separate shift test. Assign all sessions from a repository, fork family or resumed conversation to one cohort. Where identifiers are absent, group near-duplicates by content. Record counts, raw and minified bytes, provenance and a hash of the frozen ordered manifest.</li>
<li><b>Check overlap before scoring.</b> Compare session IDs, exact hashes and sampled 32-token windows against the actual training/healing inputs, dictionary-fitting data and all earlier evaluation and rate inputs. Check normalized content as well as the stored form so another export of the same transcript is caught. Apply the existing strict 0.1% overlap screen as a primary analysis and record the rule for common schema boilerplate. Keep counts and a separate overlap sensitivity analysis. Preserve legitimate repetition within each archive because the production copy engine can use it.</li>
<li><b>Run a paired comparison.</b> Use the old data to debug the harness. Freeze one candidate and the 8K no-gains reference, then score both on the same fresh sessions and on the familiar comparison set. If diagnosing a shipped model change, also compare the nearest compatible parent checkpoint at fixed tokenizer, archive options and engine. For a kernel-only change use identical weights and require identical archive bytes. Check whole-session results by agent and normalized position, including the tail. As data allow, assemble several disjoint roughly 1 GB archives from whole sessions using the same predeclared order for both arms. Publish measured byte counts. Never repeat sessions to fill a GB. A smaller clean cohort can already test ratio transfer.</li>
<li><b>Decide on the change relative to the reference.</b> For each archive compute ratio from total input and total output, and compute S = 1.2 × zip minutes + unzip minutes. Report candidate/reference changes on familiar and clean cohorts. A large familiar gain that disappears on clean, matched sessions is evidence of benchmark selection or memorization. If the loss tracks overlap after matching agent and length, investigate training leakage. If both methods worsen by a similar amount, harder new sessions can explain the absolute change. Use independent repositories or archive compositions for uncertainty, and paired timing repeats on one H100 for machine noise. Apply the ratio guardrail and 10 MB tie rule from <a href="#weighted-restart">Sec. 5</a> only after the primary GB comparison.</li>
</ol>
"""


def v199_work():
    """Reconstruct Fig. 2a's removable GPU work from the pinned 4K and 8K jobs."""
    records = {}
    for line in (RESULTS / "v15_gb/bench.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("job") in {"2679029", "2679030"} and row["arm"] == "gb48/128/marker":
            assert row["version"] == "ilogs-gpu-v19.9" and row["roundtrip"]
            records[row["job"], row["set"]] = row
    zip_gpu = unzip_steady = 0.
    for part, weight in (("pairlogs", .75), ("enwik8", .25)):
        archive = records["2679030", "t1_" + part]
        rate = records["2679030", "rate_" + part]
        if not gb_estimate(archive, rate):
            steady = records["2679029", "rate_" + part]
            u = rate["unzip_stats"]
            rate = dict(steady, stats=rate["stats"], unzip_stats=dict(
                steady["unzip_stats"], drain_s=u.get("drain_s") or u["unzip_gpu_s"]))
        _, _, parts = gb_estimate(archive, rate)
        zip_gpu += weight * parts["zip_cal"] * parts["zip_gpu"] / 60
        unzip_steady += weight * parts["unzip_cal"] * parts["unzip_steady"] / 60
    return zip_gpu, unzip_steady


def v199_plan(timestamp):
    import long_bench_table as bench

    points = bench.gb_points(bench.load_v15())
    rows = []
    for k in (2, 4, 8, 16):
        key = "v199sgb", f"v19.9 {k}K"
        for point in (points[key], bench.MB10[key]):
            assert set(point) == set(PARTS) and all(p[3] for p in point.values())
        r, z_s, u_s = bench.wmean(points[key])
        small_r, small_z, small_u = bench.wmean(bench.MB10[key])
        z, u = z_s / 60, u_s / 60
        j = 1.2 * z + u
        if k == 8:
            ratio, score = r, j
        rows.append(("ref" if k == 8 else "", [f"{k}K", f"{r:.2f}×", f"{z:.2f}", f"{u:.2f}", f"{j:.2f}",
                     f"{small_r:.2f}×", f"{small_z:.1f}", f"{small_u:.1f}"]))
    timing = table("A", "v19.9 estimates for one H100. GB zip, unzip and J are minutes per decimal GB. "
                   "Small zip and unzip are seconds per 10 MB archive. Shading marks the 8K control.",
                   ["Events/segment", "GB ratio", "Zip", "Unzip", "J", "10 MB ratio", "Zip", "Unzip"],
                   rows, "v199-baseline")
    zg, ug = v199_work()
    variable_score = 1.2 * zg + ug
    target = score * .10
    return f"""
<h1>01c. Where speed can still come from after v19.9</h1>
<p class=box><b>Summary.</b> At 8K, v19.9 scores <b>{score:.2f} weighted minutes/GB</b> at {ratio:.2f}× compression.
My first experiment would let a cheap coder handle whole segments where the language model earns too few bits for its cost.
The larger architectural bet is to decode alternate events first, then fill the gaps in parallel using context from both sides.
To improve the score by 10%, either idea must save <b>{target:.2f} weighted minutes/GB</b> after overhead.
These are proposals. The measurements below describe the control. Generated {timestamp} ET.</p>
<ul class=lead><li><a href="#v199-route">First test</a> · Measure a ceiling on skipping segments before training a router.</li>
<li><a href="#v199-order">Largest upside</a> · Change which events depend on a full model invocation.</li>
<li><a href="#v199-exponents">Exact kernel option</a> · Preserve dynamic integer scales and correct only exceptions if they are rare enough.</li></ul>

<h2 id="v199-control">1. The comparison to beat</h2>
<p>Use <code>ilogs-gpu-v19.9</code>, its short-window <code>kvw16_B</code> model, the shipped copy and pair parse, and default speculation.
Zip now overlaps call preparation and computes CDF bounds on the GPU. Unzip uses the short-window T8 kernel, pinned draft staging
and finer batch buckets. The earlier v18.11-no-gains ablation tied v19.5 in a same-engine comparison. Repeating its historical
timing would credit a new idea for improvements already shipped.
<a href="01b_plan.html#tab-0-now">01b, Table 0d</a> · <a href="01_runs.html#sec-3">01, Sec. 3</a></p>
{timing}
<p>J = 1.2 × zip + unzip. The comparison weights Wikipedia and each of the three agents equally. Ratios in
Table <a href="#v199-baseline">A</a> use the figure’s normalized scale. Times extrapolate smaller runs with enwik9 calibration.
The estimator can borrow the 4K steady rate when the 8K run never fills the GPU, retaining the 8K drain. A fresh log GB
matters because it can have different copy density and occupancy. Shortening every segment to 2K already buys speed at a visible ratio cost.
<a href="01_runs.html#fig-2a">01, Fig. 2a</a></p>
<p>The 8K estimator assigns {zg:.1f} min/GB to GPU zip and {ug:.1f} to steady GPU unzip.
Together these account for {variable_score:.1f} weighted minutes. A change that cuts both buckets by 10% saves
{variable_score*.1:.1f} minutes before overhead. A 10% end-to-end gain requires removing at least
{100*target/variable_score:.0f}% of these buckets if all other costs stay fixed. One extra minute of zip must save 1.2 minutes of unzip just to break even.</p>

<h2 id="v199-route">2. Spend the model only where it buys a smaller archive</h2>
<p><b>First test this.</b> The archive already has independent model segments. The running small-file tier sweep picks a setting for an entire archive; here both coders can coexist inside one GB. Two segments with the same number of events
can cost comparable GPU time even if a cheap coder matches the LLM on one and loses badly on the other. Make the segment,
rather than the token, the unit of this decision. Removing a segment removes its transformer, output head, KV allocation and
range-decoder steps together. This is distinct from predicting another token correctly in an already allocated speculative row.</p>
<p>Branch after <code>gb_archive._residual_events</code>. Preserve the global copy parse, pair vocabulary, mask and segment cuts.
As the first alternative, encode packed event IDs as a canonical byte stream with a fast conventional coder. Try a byte-plane layout
for packed vocabulary ranks and compare it with varints on training data. A one-bit mode per segment plus a length identifies the stream.
Unzip scatters cheap and neural results back to the original offsets before pair expansion and backward-copy restoration.
Keep marker positions implicit under the existing rule. Send every mode flag, stream end, padding byte and directory entry even in the oracle accounting.</p>
<p><b>Cheapest decisive measurement.</b> On training-only archives, save the incumbent’s actual range payload per segment and the actual
alternative payload. Trace rows, final drain and time buckets. Build a rate/time frontier by selecting segments whose saved time
is largest for the extra bytes. Sweep the price of a byte and check the constrained optimum on a smaller sample.
This hindsight selector bounds the compression trade; replay the surviving queues to estimate time. Similar per-event costs are
only a first approximation. Removing the last work from a bucket can save a whole call, while removing rows from a still-full
bucket can save almost nothing.</p>
<p>Production zip must choose <em>before</em> the expensive forward. Use cheap payload length per event, repeat counts and a histogram
of residual ranks. Fit a small predictor on out-of-fold payload differences, then freeze it. No source names or tool-specific rules.
Route uncertain cases through the baseline. Benchmark baseline, cheap-only, the paid single-pass selector, and the two-pass oracle
as a diagnostic. Charge CPU probing of rejected blocks, contention with the tokenizer, transfers, smaller GPU batches and fixed costs.
A second teacher pass on all inputs would sacrifice most of the zip opportunity.</p>
<p><b>Scale of the opportunity.</b> If segments accounting for 20% of each GPU time bucket can move to a path costing one fifth as much,
and scheduling costs 0.4 weighted minutes, the saving is {variable_score*.2*.8-.4:.1f} min/GB
({100*(variable_score*.2*.8-.4)/score:.0f}% of J). Those fractions are a break-even scenario, not observed coverage.
A 0.5% relative loss of ratio allows only about {1e9/ratio*(1/.995-1)/1000:.0f} kB of net growth
on a hypothetical GB with the reference ratio. Compute the budget from each real archive’s compressed size.
Stop if even the charged oracle cannot reach 10% J at that budget. If the oracle passes but the one-pass selector fails, measure the
gap by source before adding any classifier complexity.</p>

<h2 id="v199-order">3. Decode alternate events first, then fill the gaps</h2>
<p><b>Highest upside, highest ratio risk.</b> Today’s speculator must guess an unknown continuation. In the recent study
64% of PairLogs slot-steps and 76% of enwik8 slot-steps had no correct draft. An alternative is to change what is known when a
prediction is made. Split each packed segment by position. Encode the even positions as anchors, then encode the odd positions
given the recovered anchors. Every interior gap now has real neighbors on both sides. Fixed parity costs no position map.
This differs from the older 16-token patch proposal: the right neighbor is decoded before the gap, and gaps can be decoded concurrently.</p>
<p>Train a causal integer anchor model on the decimated sequences and a small integer gap predictor on
left/right anchor features and position. Optimize their <em>sum</em> of coded bits per original byte. The anchor model
must learn without seeing any missing odd token. The gap predictor may use every decoded anchor but no still-unknown gap.
Give the final gap an explicit end context. Zip can teacher-force both stages. Unzip runs the speculative decoder on the anchor
stream, then scores all gaps in tiled GPU batches. Give independent gap stripes separate range states or interleaved ANS lanes:
parallel logits alone do not make a serial arithmetic stream parallel. Charge headers, stored anchor features, memory traffic and the
barrier between stages. Version the format and retain an integer CPU decoder for golden archives.</p>
<p><b>First falsifier.</b> On independent training documents, compare the native 8K teacher to matched-data controls: anchors alone plus
independent gaps, and the same anchors with a small causal gap predictor that can see earlier gaps. The second control measures how
many bits parallel independence costs. Score actual quantized CDFs and reconstruct bytes. Lost information at the anchors can outweigh
all savings on the gaps. Report both terms, the native packed-head cost and the new acceptance rate on anchors. Full teachers that have seen
odd tokens cannot provide valid anchor coding probabilities. Direct true-event loss remains the primary objective.</p>
<p>Before a full heal, replay the anchor step shapes and the gap kernel on real training lengths. If the two stages together take
70% of the old GPU time in both directions and add 0.5 weighted minutes for synchronization and framing, J falls by
{variable_score*.3-.5:.1f} min/GB ({100*(variable_score*.3-.5)/score:.0f}%). This is a target to test.
A cost-matched shallow causal model is the control for spending less compute. Continue only if the two-stage model approaches the
per-source ratio budget and beats that control on the measured time/ratio frontier. A constant parity split makes the hypothesis testable on prose
and logs without learning delimiters from benchmark examples.</p>

<h2 id="v199-exponents">4. An exact shortcut for the integer down projection</h2>
<p><code>_igemm_down_b</code> computes a sum of 128-channel dot products, each shifted by a row/block exponent before the final
requantization. A single static scale would allow a plain int8 GEMM. The timing screen priced the whole static-d change at about
one J minute. A fixed scale per layer raised unhealed weighted bits by about 21%, exceeding the 3% gate. Even a scale per 128-channel block cost 5.6% at 8K and still needs a shifted dot per block.
Instead, test whether the <em>existing</em> dynamic exponents happen to cluster enough to factor the sum exactly.
<a href="../data/benchmarks/results/static_d/summary.json">Static-d measurements</a></p>
<p>For block products <i>pⱼ</i>, exponents <i>eⱼ</i>, and a row’s common exponent <i>c</i>, compute
<code>2ᶜ Σ pⱼ + Σ (2ᵉʲ − 2ᶜ) pⱼ</code>, with the second sum restricted to exceptions. The first term uses one plain
int8 GEMM and a row scale. Only exceptional blocks need another dot. Use widened integer shifts, bound the unsaturated
accumulators and retain the original rounding and saturation after the final sum. Keep the current gate/up quantizer.
Measure a whole tile’s exception pattern before choosing this schedule. A high per-row match rate can still leave almost
every tile mixed. Dense correction work, scatter and classification can erase the gain.</p>
<p>Collect exponent histograms and tile masks at teacher-forced zip shapes, accepted and rejected draft rows, steady unzip and drain.
Start with layers that show repeatable patterns across unrelated sources. A synthetic all-common tile gives the best attainable timing.
If that does not save 0.5 weighted minutes after accounting for eligible layers, park it. Compare against the existing dynamic kernel
including the pending F64 optimization. Require exact accumulators, CDF bounds and archive hashes on extreme inputs and cross-device
goldens. This is a smaller complement to the format experiments; even the wider static-d timing target amounts to only ~4% of J.</p>

<h2 id="v199-transfer">5. Decide on unseen archives</h2>
<p>Freeze the v19.9 model hash, engine revision, compile flags, archive ordering, parser and timing harness. Start with training-only
projects split by repository and conversation family. Use distinct pools for fitting and selecting a threshold. Remove near-duplicate
raw and normalized windows against healing, dictionary and prior benchmark data. The familiar six long PairLogs sessions and eight
Wikipedia slices have already influenced design choices. Use them for continuity. Reserve fresh long PairLogs sessions by project and
tool version for a single confirmation; include a new log family and unrelated prose. The published Loghub systems are a useful transfer
diagnostic, already public to the design process. <a href="02_finetune_qwen_log_compression.html#tab-27">02, Table 27</a> ·
<a href="01_runs.html#fig-2d">01, Fig. 2d</a></p>
<p>For each candidate run interleaved, same-job A/Bs on one H100 and the same CPU allocation. Time separate zip and unzip from the raw
input through restored bytes. Include model load, CPU stages, coder, headers, graph capture and drain. Verify byte-for-byte recovery
and charge all archive bytes. First screen on modest disjoint archives. Confirm on real decimal GB archives of unique complete sessions
and prose, with multiple independent compositions if available. Do not duplicate sessions to reach a GB. Publish per-source and aggregate
ratio and J, with paired uncertainty across archives. As a proposed promotion rule, seek ≥10% lower J for a format change with ≤0.5%
relative ratio loss per primary source; also show the full frontier. Compare with any promoted 12L/13L model at matched ratio once it lands.
For candidates within 1% of one another on GB J, use cold, single-archive 10 MB zip and unzip with identical startup policy to break the tie.</p>
"""


def render():
    c_headline, c_section, c_cost = model_kernel_study()
    dp_headline, dp_section = pass_search()
    train_body, train_summary = training_pivots()
    times, probes = current_data()
    banks, ranks = screen_tables(probes)
    old = december_10()
    historic_body = old.split("</h1>",1)[1].split("<script>",1)[0].replace("<p class=box>", "<p>", 1)
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    direction = {}
    for s in PARTS:
        p = probes["rate_"+s]
        b, alt = p["arms"]["shipped"],p["alternate_parse"]
        direction[s] = (alt["events_changed"]/b["events"], 1-alt["best_rounds"]/b["sim_rounds"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>01c. Where speed can still come from after v19.9</title><link rel="stylesheet" href="theme.css">
<style>.scroll{{overflow-x:auto;margin:.7rem 0 1rem}} .scroll table{{margin:0}} .scroll caption{{padding-bottom:.4rem}} .scroll th{{white-space:normal}} p.box{{max-width:none}} p,li{{text-wrap:pretty}} @media(max-width:650px){{.scroll caption{{box-sizing:border-box;width:min(100%,calc(100vw - 2.7rem));position:sticky;left:0}}}} .lead li{{margin:.3rem 0}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}} pre{{white-space:pre-wrap;overflow-wrap:anywhere}} code{{overflow-wrap:anywhere}} summary{{cursor:pointer}} details.history{{border-left:3px solid var(--border);padding-left:1rem}} </style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
{v199_plan(timestamp)}
<h2 id="archive-studies">6. Earlier experiments and superseded plans</h2>
<details class="more" id="archive-v1811"><summary>v18.11 plan and what its tests found</summary>
<p>The same-engine control tied on speed. Band vocabularies offered about one J minute before cross-band batching,
chunk pipelining lost some cross-chunk copies, and 2:4 integer kernels missed their speed gate. The charged cold-start primer
oracle failed even with hindsight. Copy-hint DP remains off because its second zip pass costs more than it returns under J.
The separate prep pipeline and 12L/13L training runs are already tracked by the main team.
<a href="01b_plan.html#tab-0-now">01b, Table 0d</a></p>
{weighted_plan("2026-12-12 10:04")}
</details>
<details class="more fail" id="archive-frontier"><summary>Previous 01c proposals · cache capacity, edit commands and sliding-sum attention</summary>
<p><b>Cache.</b> On 256 MB of enwik9, increasing slots from 2,449 to 3,149 gained 1.6% steady throughput and increased time per step by 14%. The 64-row ring failed on unzip, and the smallest working layout held about 3,870 slots. The 5,804-slot calculation below was an unvalidated capacity bound.</p>
<p><b>Edits.</b> Even the optimistic frozen skeleton miner removed at most 35.4% of PairLogs zip events against the earlier plan’s 38% hurdle, before paying for commands and fields. Estimated ratio changed sign as commands grew from 18 to 24 bits. <b>Sliding sums.</b> The trained one-layer replacement cost 0.40% more bits at 8K and 16K versus the matched student. It missed its per-layer threshold before kernel work. The historical plan below records the original rationale and estimator. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a> · <a href="01b_plan.html#tab-0-ft">01b, Table 0c</a></p>
{frontier_plan("2026-12-12 00:05")}
</details>
<p>The narrower head windows, fusion and smaller speculation budget are part of the reference for this plan. Copy search and branch hints have different outcomes on logs and prose. The records below retain the original versions, tables and links.</p>
<details class=more id="archive-kernel"><summary>Promoted work · shorter attention windows, integer kernels and the speculation budget</summary>
<p>v18.6 overlapped CPU preparation and pipelined unzip. v18.7 moved Q/K normalization and RoPE to integer kernels and fused output requantization. v18.10 added the int32 gate-up epilogue and a 0.25 draft-row budget. v18.11 uses a 5,000-step heal with the v28q teacher on packed rows. Short heads at 245 cost 0.04% more teacher-comparison bits at 4K and 0.07% at 8K. The 16K heal is a separate study. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a> · <a href="01_runs.html#fig-2a">01, Fig. 2a</a></p>
<p>In the matched v18.5 training-GB experiment the first head split moved zip/unzip from 9.30/9.82 to 8.73/8.82 minutes, changed ratio from 16.736× to 16.657× and left all 39,552 decoder graph calls in place. A cheaper graph was enough. The profile and timings below belong to that generation. <a href="#codesign-gb">Table 16</a></p>
{c_section}
</details>
<details class=more id="archive-copy"><summary>Copy search · a better ratio on logs, little change to unzip on 1 GB of enwik9</summary>
<p>The later opt-in v18.8 same-job comparison on the 64 MiB PairLogs cut improved ratio from 14.51× to 14.81× and took unzip from 54.8 to 53.4 seconds. Zip rose from 132.0 to 146.3 seconds. On a real 1 GB enwik9 archive in job 2677672, the native and DP arms gave 9.2109× and 9.2130×, zip 844.0 and 872.6 seconds, and unzip 1,212.7 and 1,212.1 seconds. Both recovered the input exactly. The results below are the earlier 01c development studies. <a href="../data/benchmarks/results/copydp/summary_2677671.json">Paired short runs</a> · <a href="../data/benchmarks/results/copydp/gb_enwik9_2677672.jsonl">Full archive</a></p>
{dp_section}
</details>
<details class="more fail" id="archive-hints"><summary>Speculation experiments · branch selectors, arithmetic intervals and train-only pivot tests</summary>
{encoder_hints()}
{live_hint_test()}
{cdf_results()}
{train_body}
</details>
<details class=more id="archive-packing"><summary>Earlier budgets and proposals · packed phrases, alternatives to the n-gram code, and preprocessing</summary>
<p>These pages combine measured screens with the proposals they motivated. Generic field skeletons, per-word dictionaries, group models and segment routing were also tested in 01b. The earlier aligned patch search found few affordable near-matches after archive deduplication. The new edit proposal must find anchored, variable-gap passages that survived those transforms. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a> · <a href="#tab-3">December 10, Table A3</a></p>
<h2 id=state-176>1. The 4K budget before the epilogue remeasurement</h2>
<p>The last plan’s two main preprocessing proposals are now in the engine. v17.6 combines typed fields, 48/128-token far/near copies, 4,096 shared pairs, the healed v26s10 windows and 4K-event segments. Against v17.5f in the same 64 MiB job, pairs cut unzip by 13% on PairLogs and 7% on enwik8, with 1.8% and 1.9% relative ratio loss. Rebuilding the 480 MB corpus index on pair events added only 0.6–1.0% steady throughput and gave equal wall time. <a href="01b_plan.html#tab-0-plan">01b, Table 0b</a> · <a href="01b_plan.html#tab-0b-hdr-lev">01b, field results</a></p>
{cost_budget(times)}
<p>These earlier estimates use the jobs pinned in the reproducibility notes. The epilogue remeasurement in <a href="#encoder-hints">Sec. 6</a> supersedes their times. The figure’s weighted ratio is 11.77. The separate per-agent calculation gives 11.37, 19.8 min zip and 30.7 min unzip. Estimated unzip is 39.4 min on enwik8, 25.0 on OpenCode, 29.1 on Claude Code and 29.2 on Codex. There is room to spend time on zip for the weighted mix, but enwik8 already takes 21.1 min to zip. <a href="01_runs.html#fig-2a">01, Fig. 2a</a> · <a href="01_runs.html#tab-1d">01, Table 1d</a></p>
<details><summary>Controls to carry forward</summary><p>The epilogue result above is job 2674952 on PairLogs. Both baseline runs and both fused runs reported the same hash prefix. Fused zip took 159 and 328 seconds. Repeat it under matched load. Job 2674902 found about 6% lower PairLogs unzip at 24/64 copies with a 0.4% ratio loss, then was preempted. The handoff requested a rerun. Pair thinning was dropped in job 2674907. The v18 2K point saved 4.6% unzip for a 3.5% ratio loss relative to 4K. The larger-segment estimates can borrow the 4K steady rate when the rate cut cannot fill the machine. Use the strongest completed same-job control for each new test. <a href="01b_plan.html#sec-0-2">01b, Sec. 0.2</a></p></details>

<h2 id=bank-design>2. Let the archive choose among trained phrase rows</h2>
<p>A single training dictionary leaves many useful prose pairs uncovered. Learning an arbitrary output row from a pair’s two constituent embeddings proved expensive: the earlier hybrid cost 8–23% more bits. There is a third option. Give each of 65,536 training-corpus pairs a permanent ID and train its input and output rows. Zip can choose 4,096 of these IDs for the current archive while the packed head evaluates only the IDs actually present. This lets a Wikipedia archive and a coding log use different phrases while sharing weights. <a href="01b_plan.html#tab-0-plan">01b, Table 0b, rows 14 and 17–18</a></p>
{banks}
<p>Enabling the entire pool increases active head columns by roughly half. Selecting 4,096 raises the count by only 2.6% on prose and 1.4% on PairLogs. The mask costs approximately 2 KiB more on either rate cut. Every arm recovered the original residual IDs. The shipped-event counts also matched the saved H100 runs exactly. The chosen arm’s 4.4–4.5% reduction in simulated rounds is the more relevant unzip signal. Its real ratio, H100 step time and zip selection overhead remain open. <a href="../data/benchmarks/event_bank_probe.py">CPU probe</a> · <a href="../data/benchmarks/results/event_bank/rate_enwik8.json">enwik8 counts</a> · <a href="../data/benchmarks/results/event_bank/rate_pairlogs.json">PairLogs counts</a></p>
<p><b>How to test it.</b> Warm-start from v17.6. Keep the common rows and initialize the added rows from their constituents, then train the rows and trunk together on ordinary source-token loss expressed as event bits per original byte. Sample whole training documents into miniature archives. Choose and mask the active rows exactly as zip will. Distill on unchanged literal contexts and track the NLL of the literal following a pair, where the earlier composer failed. Use the same training tokens, steps and held-out archives for a fixed-4K control. Charge shared weight storage and model load separately, plus mask bytes, packing and gain fitting inside zip.</p>
<p><b>Implementation choice.</b> The probe counts usage under a full-pool parse and packs again using the 4,096 most used IDs. Try estimating the subset from a deterministic 1–4% sample, then do one full parse. Decoder expansion needs the shared pool fingerprint, active ID mask and existing marker offsets. Stable IDs eliminate the need to transmit pair spellings. Promote only if an interleaved H100 A/B saves ≥3% wall time in one direction, keeps the other within budget and loses ≤1% ratio on each primary type.</p>
<details><summary>Can zip choose a spelling the current speculator already likes?</summary>
<p>For source tokens <code>a b c</code>, both <code>[ab, c]</code> and <code>[a, bc]</code> may be legal. Zip can choose the spelling with lower estimated verification cost, and the decoded events already specify how to expand it. A cheap test compared left- and right-greedy parses with the shipped rows. They produced the same event count and changed {direction['enwik8'][0]:.1%}/{direction['pairlogs'][0]:.1%} of event IDs on enwik8/PairLogs. Choosing the better direction per eligible 4K segment saved just {direction['enwik8'][1]:.2%}/{direction['pairlogs'][1]:.2%} of simulated rounds. Only segments whose endpoints mapped to identical original-token offsets could switch. Defer this rule. A richer search would need to beat it after charging zip search time and the coding loss from unfamiliar spellings.</p></details>

<h2 id=escape-176>3. Make the n-gram prediction part of the code</h2>
<p>For fixed source events, a draft succeeds when its ID equals the event recovered by the range decoder. Fine-tuning the verifier’s probability for the same ID changes the bits spent. To change speed, give the cheap predictor some decoding work it can finish by itself. At each prefix build a short, deterministic list of candidate IDs. Code one label for a candidate’s rank or an escape. A hit determines the original event immediately. On an escape, the heavy model codes the true event over the complement of the list.</p>
{ranks}
<p>The construction has a precise ratio test. For history <i>h</i>, let <i>p</i> be the reference model’s distribution and <i>C</i> the rank-or-escape class. If the cheap model uses the same class masses as <i>p</i> and the escape model renormalizes <i>p</i> over the remaining IDs, the two code lengths add to the original length, up to integer rounding and framing. With learned class masses <i>q</i> and the same conditional tail, the extra cost on an observed event is <code>log₂(p(C|h)/q(C|h))</code>. This credits probability removed from the escape alphabet. The label-only costs in <a href="#hits-176">Table 3</a> cannot establish an archive ratio.</p>
<p><b>Run the rate test before training a new trunk.</b> On teacher-forced v17.6 event rows, sum integer CDF weights for the candidates. Train a tiny classifier on the true rank/escape and those teacher masses. Features can include suffix order, counts, recency, marker distance, and the last committed state available to both sides. Compare a counts-only classifier, classifier plus distillation, and the original coder. Measure full integer bits including both streams on held-out sessions. Weight each loss by original bytes; inspect misses after pairs and rare events separately. Never train on test summaries or use the hidden state of the as-yet-unknown event. <a href="02_finetune_qwen_log_compression.html#sec-6-5-3">02, Sec. 6.5.3</a></p>
<p><b>Then earn the speed.</b> A first implementation can accumulate known hits and prefill their exact KV state in a batch before scoring an escape. That preserves the teacher’s full context and still pays for the hit rows. For a larger gain, keep a cheap running summary of hits and update the deep KV cache only on escapes. Feed each escape its original position, skipped-run length and summary. Train this sparse-update model jointly with the cheap class model on the exact shipped event pipeline, with distillation on escapes. Decode labels from independent per-segment streams. Within a segment, predicting the next label may need the previous escape value. Bucket active escape rows across segments and charge that queue’s drain. Use a segment-local candidate update with fixed tie-breaking and integer CDF rules in the format. The existing cross-slot GPU drafter can still supply optional guesses outside it.</p>
<p>The current CPU shortlist is already close to top-one coverage. The other three choices add only about 3–4 percentage points. The classifier can still be valuable because it can settle a hit without a deep verification. Measure <em>GPU milliseconds currently spent</em> on the covered events: easy hits already share verification rounds. If the deep path costs almost as much to maintain on a hit as on an escape, stop after the frozen-teacher rate test. Earlier fixed-stride bridging and per-event advice paid large rate penalties. <a href="02_finetune_qwen_log_compression.html#sec-6-5-2">02, Sec. 6.5.2–3</a></p>

<h2 id=prose-176>4. A higher-risk route for prose</h2>
<p><b>Encode the sentence structure first.</b> After the existing field, copy and pair transforms, choose anchors from a fixed training-defined list of frequent punctuation or function-word events. Insert a forced anchor after eight unanchored events to bound the longest gap. Send the anchor IDs and exact gap lengths with a small causal coder. Once the scaffold is decoded, both sides know the left and right anchors of <em>every</em> gap. Run a larger bidirectional model on the scaffold once in parallel. Short local decoders then recover the gaps concurrently, conditioned on those representations and each gap’s true prefix. Preserve segment ends, markers, empty gaps and file order. Reconstruction interleaves anchors and recovered gaps, then uses the existing pair and copy inverses.</p>
<p>This moves the expensive model off the per-event serial path even when n-gram guesses fail. The rate risk is measurable: total bits equal scaffold IDs + gap lengths + conditional gap bits + stream framing. Parallel independent gaps discard dependencies between neighboring missing words. First compare punctuation-only, frequency-selected and a matched-density fixed-stride control on training and validation. Keep a causal v17.6 teacher and a cheap gap model with no right anchor as controls. Measure the bits saved by future anchors against their transmission cost. Count forced-anchor frequency and p95 gap length on prose and logs. Then benchmark one real scaffold prefill and all local steps at the observed lengths. Thousands of existing segments already run concurrently, so increasing the count of independent gaps matters only if GPU work per recovered byte falls. Give the prose pilot a quantitative cost limit. Its reference has 36.2 steady GPU minutes and 3.2 other minutes per GB, leaving 16.8 GPU minutes. If scaffold coding and context scoring take 6 minutes, the local decoders and all stream handling must fit in 10.8. These are design budgets. Stop if the measured costs exceed them or the complete archive loses more than 3% ratio on prose.</p>
<details><summary>Why a dictionary of cached transformer states is a lower priority</summary>
<p>Frequent event contexts are predictable candidates for caching the output of an early model block. A 65,536-entry table of training bigrams covered only the shares in <a href="#hits-176">Table 3</a>; a trigram table covered still less. In the current transformer, equal suffixes need not yield equal hidden states. An exact lookup would first require a position-compatible block with explicitly bounded context, or a new distilled model. Even if a cached block accounted for one quarter of steady cost, these bigram hit rates buy only about 3–4% before lookup and fallback overhead. Defer training this design.</p></details>

<h2 id=decision-176>5. Which combinations could reach 20 minutes?</h2>
{frontier(times,probes)}
<p>Under these assumptions the chosen pairs give a weighted 17.6 min zip and 29.2 min unzip. Adding fusion gives 27.1 min unzip. Prose alone would still take 35.0 min. The last column measures the share of GPU milliseconds a candidate must cover at the stated efficiency. Reaching it depends on how expensive the covered events are. On logs the escape design deserves a timed pilot; on prose the shortlist alone offers little evidence it can cover enough expensive work. The scaffold has the largest prose upside and the weakest ratio evidence. Test its rate and compute separately before combining it with any other change. <a href="#frontier-176">Table 4</a></p>
<p><b>Protect zip and the ratio.</b> enwik8 needs about 64 seconds less zip time. The reference estimate charges 73 seconds once for gain fitting. A separate low-cost arm could store a few shared integer gain profiles trained on prior archives, score the identity and those profiles on one small sample, then select a profile or fall back to the current fit. Measure scoring, cold load, any extra header bytes and misses on rare domains. Simply disabling gains has an unknown ratio cost. <a href="#budget-176">Table 1</a></p>
<p><b>Release gate.</b> Freeze dictionaries, teachers and indices on training documents. Time baseline and candidate in alternating order on the same single H100, matched CPU allocation and exact same input manifest. Publish per-type archive ratio (original bytes / all stored bytes), zip and unzip wall times, original-byte hashes, active rows, step time, events/step, load, CPU preparation, peak memory and drain. Show 0%, 1% and 3% relative ratio-loss frontiers per type. Check CPU/CUDA integer vectors across batch shapes and Mac decode for promoted formats. Finally time actual, nonrepeated 10⁹-byte corpora separately for prose and the agent types where available. enwik8 is 100 MB, so use disjoint Wikipedia text for the real-GB prose run. Claim the weighted and worst-type targets separately.</p>
<details><summary>Earlier executive summary and priorities</summary>
<p><b>Earlier summary on v18.5.</b> {c_headline} Stock v18.5 already runs below 20 minutes each way on the weighted estimate. The measured 1 GB enwik9 archive took 16.22 minutes to zip and 20.68 minutes to unzip. <a href="#codesign">Sec. 8</a> · <a href="#codesign-gb">Table 16</a>.</p>
<ul class=lead>
<li><b>Model and kernel co-design.</b> Select the heads that retain long history by the coding bits they save. The other heads fit a single GPU tile. Compare the actual archive results with a change in attention precision. <a href="#codesign-archive">Table 13</a> · <a href="#codesign-next">Sec. 8.5</a></li>
<li><b>Where the time goes.</b> Local and long attention together account for about 41% of unzip kernel time, versus 16% on zip. The two directions reward different changes. <a href="#codesign-profile">Table 14</a></li>
<li><b>Earlier zip-time search.</b> {dp_headline} <a href="#dp-gb">Table 10</a> · <a href="#dp-next">Sec. 7.3</a></li>
<li><b>Branch information.</b> Four known events can replace four arithmetic intervals. The archive pays once to identify where to do it. The train-only test measures those two quantities separately and times the ordinary speculative decoder against the new one. <a href="#pivot-train-cost">Table 8</a> · <a href="#pivot-train-time">Table 9</a></li>
<li><b>Earlier kernel comparison.</b> v17.6 included cheaper integer epilogues. Two v17.6 PairLogs repetitions averaged 102.0 → 94.8 s unzip with identical archive hashes. Zip was noisy in that job. <a href="#state-176">Sec. 1</a></li>
<li><b>Best new preprocessing pilot.</b> Train stable rows for a large stock of phrases, then choose a small subset for each archive. The decoder can expand every phrase by its permanent ID. <a href="#bank-176">Table 2</a></li>
<li><b>Earlier proposal for n-grams.</b> Change the event the model codes. A local shortlist contained the true event 35.7% of the time on PairLogs and 24.8% on enwik8. Measure the cost of an escape before funding a model that skips layers on a hit. <a href="#escape-176">Sec. 3</a></li>
</ul>
</details>
</details>
<details class=more id=history-176><summary>December 10 drafts · earlier budgets, proposals and feasibility probes</summary><p>These drafts use earlier engine versions. Their original anchors remain available for incoming references.</p>{historic_body}</details>
<details id="codesign-cost"><summary>Computational cost</summary><p>The v19.9 update recomputes baseline and opportunity budgets from existing results on CPU. No new GPU runs or training were performed. Candidate timings are conditional scenarios.</p><p>The weighted-score update reanalyzed archived timings on CPU and used zero new H100-hours. Its proposed speedups have no measured MFU or throughput.</p><p>The v18.11 planning update used source inspection, the existing benchmark ledger and CPU arithmetic. It used zero additional H100-hours. No new throughput or MFU measurement was taken. The costs below belong to the archived experiments.</p><p>{c_cost}</p><p>The three DP studies used 58 min 32 s of single-H100 allocations, comprising 6 min 2 s for proxy prices (2676031), 4 min 56 s for measured-price development (2676038), and 47 min 34 s for the complete GB (2676047). The single-pass development test used 3 min 45 s (2676171). Combined, these four jobs used 1.04 H100-hours, or 0.13 of an eight-H100 node-hour. The superseded GB submission 2676032 was cancelled before allocation. The final whole-gap CPU check took 14.8 s, including JIT and tokenization. MFU was uninstrumented.</p><p>The selector replay used two CPU processes and zero H100 node-hours. The closed-loop H100 comparison is reported in <a href="#hint-live">Table 6</a>. The final full replays took about 47 and 45 seconds, including rebuilding the input. The two full live jobs (2675708 and 2675710) plus the successful CDF probe (2675755) used 43 min 26 s of one-H100 allocations. Including the initial compilation and finite-boundary retries and the short smoke run (2675684, 2675686, 2675739), total allocated time was 49 min 34 s on single H100 GPUs, about 0.83 GPU-hours or 0.10 of an eight-H100 node-hour. The new training experiment used an additional 20 min 18 s of single-H100 allocations including preparation and retries (0.338 GPU-hours, or 0.042 of an eight-H100 node-hour). Job 2675790 stopped at a Triton scalar-type mismatch after 2 min 3 s. Job 2675818 completed development and found the six empty OpenResearcher training shards during confirmation, using 7 min 27 s. Job 2675844 completed confirmation in 10 min 48 s with the identical frozen rule. The fork-ordinal CPU pass took 21 s. Steady events/s are in <a href="#pivot-train">Sec. 6.6</a>. The per-dataset live results record steady events and seconds. MFU was uninstrumented. Earlier work used CPU preprocessing and simulations on two small Table 1 inputs and two rate cuts. The four final probe bodies took {sum(p['cpu_wall_s'] for p in probes.values()):.0f} seconds combined, excluding interpreter startup and shared context-table construction. All CPU transforms recovered the tested IDs. The earlier CPU-only phrase probes measured event counts and simulated steps. Their baseline and epilogue timings came from separate existing jobs.</p></details>
<details><summary>Reproducibility</summary><pre>SSH with ssh voyage-gpu-1 and cd ~/misc/ilogs. Rebuild with .venv/bin/python ilogs/report_01c.py.
For the v19.9 plan, read reports/01b_plan.html Sec. 0.1 and Table 0d, 01_runs.html Fig. 2a / 2d and Sec. 3, data/benchmarks/version_steps.py and 02_finetune_qwen_log_compression.html Table 27. Rebuild Table A from long_bench_table.gb_points and MB10 for v199sgb. Check jobs 2679028–31; use 2679029/30 for the variable cost decomposition. Recompute J, the 10% target, and each explicitly conditional saving. Check static_d/summary.json (blk_mse, 8192) and ilogs/engine_intv3.py _igemm_down_b for the exponent proposal. No new measurements are needed for this planning report.
For the weighted plan, use Fig. 2a at 4a1bb61, 01b at 2fd4793, report 04 and report 02 Table 27. Read the untagged gb48/128/marker rows for 2677923–25 (v18.11-no-gains) and 2678281–84 (v19.4) in data/benchmarks/results/v15_gb/bench.jsonl. Reproduce Table 0 using weighted_baselines(), gb_estimate and mb10_estimate. The published normalized ratios are pinned at their displayed precision. For the direct prose timings inspect the untuned gb1 arm of 2677975. To verify the decision, use the same-archive score and blocked holdout protocol in sections 5 and 6. All new comparisons are planning calculations.
For the PairLogs inventory in Sec. 6.1, count the .jsonl file sizes in /data20/chandan.singh/data/pairlogs/sessions and those at least 1000000 bytes. Inspect pairlogs_long in data/benchmarks/datasets.py, docs(rate_pairlogs) in data/benchmarks/gb_header_probe.py, and the inputs and bytes of job 2670756 in the benchmark ledger. For the planned screen consult data/agent_logs/eval_overlap.py and report 02 Table 27. The inventory reads metadata only. No fresh cohort was selected, opened or scored for this addition.
For the historical plan use the v18.11 release at f346d70 and the 01b update df67daf. Inspect the v18.11b rate and t1 rows for jobs 2677832 and 2677833 in data/benchmarks/results/v15_gb/bench.jsonl. Reproduce the 8K fallback in gb_points and gb_estimate in data/benchmarks/long_bench_table.py, as implemented in frontier_budget() here. Weight wall times 3:1 for PairLogs:enwik8 and use the published normalized ratio in 01 Fig. 2a. Apply the proposed targets to the rounded published baseline.
For the memory calculation use ilogs/engine.py ring_sizes, ilogs/engine_coder.py _decode_spec, _graph_gate and _spec_logits, and ilogs/engine_intv3.py set_head_windows and set_pack. Read config.json under /data20/chandan.singh/runs/lp03_ft/kvw2_B/merged and the ilogs metadata in /data20/chandan.singh/models/ilogs-int-v3-kvw2_B/model.safetensors. Reproduce each ring total using the formula in Sec. 2 with 256 or 8 rows, and 8 int8 KV heads of dimension 128. For the logits payload use present_ids 67088 and 77218 from the same 8K rate rows and R=2449. Compare 8R with R+round(0.25R), using 4 bytes per int32. Check the rank, time and rate hypotheses against the stop rules in sections 2–5. Do not report the scenarios as benchmark results.
Archived experiments follow. To reproduce the model/kernel study, use one H100 per command from ~/misc/ilogs. Set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=8. Allocate 16 CPU cores for archive runs. The first two lines build the training-only inputs if the cache is empty. The remaining scripts record their Slurm job ID in the output. Run these inside Slurm allocations.
.venv/bin/python -P data/benchmarks/passdp_data.py dev
.venv/bin/python -P data/benchmarks/passdp_data.py gb
.venv/bin/python -P data/benchmarks/codesign_tiles.py compare
ILOGS_ENGINE_PROF=1 ILOGS_ENGINE_PROF_EVERY=8 .venv/bin/python -P data/benchmarks/codesign_tiles.py profile
.venv/bin/python -P data/benchmarks/codesign_gain.py
.venv/bin/python -P data/benchmarks/codesign_memory.py
.venv/bin/python -P data/benchmarks/codesign_routes.py
.venv/bin/python -P data/benchmarks/codesign_heads.py
.venv/bin/python -P data/benchmarks/codesign_p7.py
.venv/bin/python -P data/benchmarks/codesign_head_zip.py
.venv/bin/python -P data/benchmarks/codesign_gb.py
.venv/bin/python -P data/benchmarks/codesign_refit.py
The shared integer refit weights are in /data20/chandan.singh/cache/ilogs-passdp-20261211/codesign-refit.pt. The two shared gain files are codesign-native.gains and codesign-locals.gains in the same cache.
Compare complete FK JSONs and source-disjoint fitting manifests. For the 96 MB zip schedule change require the identical candidate archive hash. At 1 GB each arm fits its own gains. Validate the reconstructed source strings and report each actual archive ratio and hash. Compare times within a job. A scratch copy of the attention kernel is created by the precision and zip-dispatch scripts. Review the estimator check in report 01 and the actual enwik9 row for job 2676595. Rebuild using .venv/bin/python ilogs/report_01c.py.

To reproduce Sec. 7, use one H100 and 16 CPU cores per GPU run. Set OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and RAYON_NUM_THREADS=8. Read the exact trial definitions in data/benchmarks/passdp_parse.py and passdp_priced.py. Run:
.venv/bin/python -P data/benchmarks/passdp_data.py dev gb
.venv/bin/python -P data/benchmarks/passdp_bench.py dev
.venv/bin/python -P data/benchmarks/passdp_source_dev.py
.venv/bin/python -P data/benchmarks/passdp_priced.py dev
.venv/bin/python -P data/benchmarks/passdp_priced.py gb --source-ranks
.venv/bin/python -P data/benchmarks/passdp_gap_probe.py
.venv/bin/python -P data/benchmarks/passdp_fastprice.py dev
If fastprice_dev.json has proceed_gb=true, run .venv/bin/python -P data/benchmarks/passdp_fastprice.py gb
.venv/bin/python ilogs/report_01c.py
Data come from the sessions/ and tokens/ subdirectories of /data20/chandan.singh/data/agent_logs/. The framed benchmark texts and disjointness hashes are built in /data20/chandan.singh/cache/ilogs-passdp-20261211. Use the same manifest hash and the arm in priced_frozen.json. The GB run measures a complete archive, all sources in one global copy dictionary. Compare priced_gb.json with the native same-job v18.2 row. Record all paid zip stages and exact decodes.
For the train-only pivot experiment, use one H100 and 16 CPU cores, OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4. Use the ilogs-gpu-v18 version settings. Execute:
.venv/bin/python -P data/benchmarks/pivot_train_bench.py dev
.venv/bin/python -P data/benchmarks/pivot_train_bench.py check
To reproduce the CPU-only fork ordinal comparison on development, run:
.venv/bin/python -P data/benchmarks/pivot_fork_address.py
.venv/bin/python -P data/benchmarks/pivot_sparse_code.py
Keep data/benchmarks/results/train_pivots/frozen.json and dev_manifest.json from the first invocation. The data builder reads split 0 in /data20/chandan.singh/data/agent_logs/tokens and the corresponding sessions/ parquet shards. Verify the frozen-file hash in both result JSON files. Check the original bytes, command cost, complete archive ratio, decoded strings and all six confirmation timings. Rebuild with .venv/bin/python ilogs/report_01c.py.
For earlier selector experiments use the 64 MiB full rate inputs and job 2675077 logs in /data20/chandan.singh/runs/selector/. Run each dataset separately:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 .venv/bin/python -P data/benchmarks/selector_hint_probe.py rate_pairlogs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 .venv/bin/python -P data/benchmarks/selector_hint_probe.py rate_enwik8
.venv/bin/python -P data/benchmarks/hint_interval_check.py
Count reached incumbent misses and correct alternate continuations on the stored traces with .venv/bin/python data/benchmarks/hint_pivots.py.
For the CDF screen run .venv/bin/python -P data/benchmarks/hint_cdf_probe.py DATASET --segments 160 on one H100 per invocation, for rate_pairlogs and rate_enwik8. It scores three integer bounds per event, trains its width estimator by document parity, recompresses the selected segment payloads, and uses the native decoder windows at the matching production starts.
For the live archive test use one H100 and the default ilogs-gpu-v18 configuration. Run the following separately for rate_pairlogs and rate_enwik8, each in its own single-GPU job with 16 CPU cores and one comparison per job:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 .venv/bin/python -P data/benchmarks/v18_hint_bench.py DATASET --mb 64
It loads the benchmark patch into this process from a temporary file and checks exact recovery after every timed decode.
The per-dataset outputs in data/benchmarks/results/selector_hints/ give archive-wide map costs and projected decisions at the original round starts. Compare the selector ceilings from jobs 2675077/78. Use the current Fig. 2a for the epilogue remeasurement. For the earlier sections, read reports/01b_plan.html Sec. 0 and Table 0b (10:00 ET handoff with d222ebc update), reports/01_runs.html Fig. 2a and Table 1d, and report 02 Sec. 6.5. Rebuild the CPU results with:
RAYON_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -P data/benchmarks/event_bank_probe.py t1_enwik8 t1_pairlogs rate_pairlogs rate_enwik8
.venv/bin/python ilogs/report_01c.py
Use the existing v17.6 tokenizer and p4096_a1bg / p65536_a1bg pair tables. The probe reads gb_header_probe.docs, applies hoist=64, auto fields, 48/128 copies and 4K-event segments. Select pairs by descending full-pool usage, then use the permanent training-corpus rank to break ties. Compare full-stream rounds with the same longest-suffix (3,2,1), depth-7 local simulator. For the rank test take the two most recent distinct followers of suffixes of length 4,2,1, deduplicate, cap at four; reset at a segment or marker. Check every sampled rank/escape inverse. For context caching use the most frequent exact tuples in 64 evenly spaced 65,536-event blocks of the filtered training corpus corpus_a1bgp4096.npy.
Inputs to the budget are gb48/128/marker/gains rows for t1_* in job 2673936 and rate_* below 80 MB in 2673937, v17.6-s4k, data/benchmarks/results/v15_gb/bench.jsonl. Use long_bench_table.gb_estimate and count events. Match the CPU probe's input, residual and shipped-event counts to those rows before reporting. Probe outputs are in data/benchmarks/results/event_bank/. Inspect job 2674952 separately for the kernel comparison.</pre></details>
<script>function reveal(){{const e=document.getElementById(location.hash.slice(1));if(e){{for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}}}}addEventListener('hashchange',reveal);if(location.hash)reveal()</script>
</body></html>"""


if __name__ == "__main__":
    os.chdir(ROOT)
    path = ROOT / "reports/01c_codex_plan.html"
    path.write_text(render(), encoding="utf-8")
    subprocess.run([sys.executable, "reports/make_index.py"], check=True)
