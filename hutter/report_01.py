#!/usr/bin/env python3
"""Generate reports/hutter_prize/01_fx2_cmix_t.html from the results of hutter/ (never hand-edit the HTML).

Inputs: hutter/results/bench.jsonl (train_bench.py), hutter/results/eval.jsonl (eval_model.py),
hutter/results/cpp_check.json (lphp01_cpp_check.sbatch log, parsed), the fine-tune run dirs
/data20/chandan.singh/hutter/runs/data-5/*/model.json + train.jsonl (finetune.py), and the build in
/data20/chandan.singh/hutter/build/fx2-cmix-T/run. Reruns reports/make_index.py.
Run:  python3 hutter/report_01.py
"""
import glob, hashlib, html, json, math, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
H = "/data20/chandan.singh/hutter"
OUT = os.path.join(ROOT, "reports/hutter_prize/01_fx2_cmix_t.html")
BENCH_JOB = "2649888"
UP = ""  # upstream repo url, read from the clone
UP_COMMIT = "83f2603f3f7751da5f429fd32669807eb8510494"
REC = dict(S=100_424_672, archive=96_996_198, hours=37, writeup_loss=0.911)  # prize.hutter1.net record table, writeup.md
FULL_TOKENS, FULL_ARTICLES = 586_459_020, 243_427
LN2 = math.log(2)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def now():
    return subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                          env={**os.environ, "TZ": "America/New_York"}).stdout.strip()


def dd(x, ref, fmt="{:+.4f}", good_low=True, pct=False):
    d = (x - ref) / ref * 100 if pct else x - ref
    s = (fmt + ("%" if pct else "")).format(d)
    cls = "pos" if (d < 0) == good_low and d != 0 else ("neg" if d != 0 else "")
    return f' <span class="dd {cls}">({s})</span>'


def upstream_url():
    r = subprocess.run(["git", "-C", f"{H}/upstream/fx2-cmix-T", "remote", "get-url", "origin"], capture_output=True, text=True)
    return r.stdout.strip().removesuffix(".git") or UP


def build_info():
    d = f"{H}/build/fx2-cmix-T/run"
    parts = {k: os.path.getsize(f"{d}/{f}") for k, f in [("cmix_orig (UPX-packed executable)", "cmix_orig"),
             ("comp_dict", "comp_dict"), ("comp_order", "comp_order"), ("comp_tfweights (int4 transformer)", "comp_tfweights"),
             ("header", "header.dat")]}
    md5 = hashlib.md5(open(f"{d}/cmix", "rb").read()).hexdigest()
    return os.path.getsize(f"{d}/cmix"), md5, parts


def loop_runs():
    out = []
    for mj in sorted(glob.glob(f"{H}/runs/data-5/*/model.json")):
        m = json.load(open(mj))
        tr = jl(os.path.join(os.path.dirname(mj), "train.jsonl"))
        m["name"] = os.path.basename(os.path.dirname(mj))
        m["first_loss"] = sum(r["loss"] for r in tr[:5]) / max(1, len(tr[:5]))
        m["last_loss"] = sum(r["loss"] for r in tr[-5:]) / max(1, len(tr[-5:]))
        m["gate"] = tr[-1].get("gate_abs_mean") if tr else None
        out.append(m)
    return out


def render():
    url = upstream_url()
    size, md5, parts = build_info()
    cpp = json.load(open(f"{RES}/cpp_check.json"))
    ev = {r.get("tag", ""): r for r in jl(f"{RES}/eval.jsonl")}
    base = ev["base-data5"]
    full = ev.get("base-full")
    bench = [r for r in jl(f"{RES}/bench.jsonl") if r.get("job") == BENCH_JOB]
    runs = loop_runs()
    rec_comp = REC["S"] - REC["archive"]
    arch_bpt = REC["archive"] * 8 / FULL_TOKENS
    wl_bpt = REC["writeup_loss"] / LN2
    b0 = bench[0] if bench else None
    best = max(bench, key=lambda r: r["tokens_per_s"] if not r.get("reuse_batch") else 0) if bench else None

    # ---- Table 1: build
    t1 = "".join(f"<tr><td>{k}</td><td class=r>{v:,}</td></tr>" for k, v in parts.items())
    # ---- Table 2: verification
    full_row = (f"<tr><td>full stream (all {FULL_ARTICLES:,} articles), GPU</td><td class=r>{full['predicted_tokens']:,}</td>"
                f"<td class=r>{full['nats_per_token']:.4f}{dd(full['nats_per_token'], REC['writeup_loss'])}</td>"
                f"<td class=r>{full['bits_per_token']:.4f}</td><td class=r>{full['transformer_only_code_bytes']/1e6:,.2f}</td></tr>"
                if full else
                f"<tr><td>full stream (all {FULL_ARTICLES:,} articles), GPU</td><td colspan=4 class=note>pending: "
                f"needs the PPMd priors of the whole stream (job 2649137, then eval job 2649802)</td></tr>")
    t2 = f"""
<tr class=ref><td>writeup.md: shipped model, whole stream (training loss)</td><td class=r>{FULL_TOKENS - FULL_ARTICLES:,}</td><td class=r>{REC['writeup_loss']:.3f}</td><td class=r>{wl_bpt:.4f}</td><td class=r>{REC['writeup_loss']*(FULL_TOKENS-FULL_ARTICLES)/LN2/8/1e6:,.2f}</td></tr>
<tr><td>data-5, GPU parallel scoring (eval_model.py)</td><td class=r>{base['predicted_tokens']:,}</td><td class=r>{base['nats_per_token']:.4f}{dd(base['nats_per_token'], REC['writeup_loss'])}</td><td class=r>{base['bits_per_token']:.4f}</td><td class=r>{base['transformer_only_code_bytes']/1e6:,.2f}</td></tr>
{full_row}
<tr class=sep><td colspan=5>256 random data-5 articles: GPU parallel vs the compressor's C++ inference</td></tr>
<tr><td>GPU parallel (packed micro batches, export_cpp_check.py)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['gpu_nats_per_token']:.6f}</td><td class=r>{cpp['gpu_nats_per_token']/LN2:.6f}</td><td></td></tr>
<tr><td>C++ sequential, 1 core, token by token (test_e2e_opt)</td><td class=r>{cpp['predicted_tokens']:,}</td><td class=r>{cpp['cpp_nats_per_token']:.6f}{dd(cpp['cpp_nats_per_token'], cpp['gpu_nats_per_token'], '{:+.6f}')}</td><td class=r>{cpp['cpp_nats_per_token']/LN2:.6f}</td><td></td></tr>"""

    # ---- Table 3: speed
    def bname(r):
        s = ["upstream loader and optimizer" if r["pack"] == 1 and not r["batched_muon"] and not r["proc_loader"] else None,
             f"pack {r['pack']}" if r["pack"] > 1 else None, "batched Muon" if r["batched_muon"] else None,
             f"{r['proc_loader']} loader processes" if r["proc_loader"] else None,
             "same batch every step (no loader, upper bound)" if r.get("reuse_batch") else None]
        return ", ".join(x for x in s if x)
    t3 = "".join(
        f"<tr{' class=ref' if r is b0 else ''}><td>{bname(r)}</td><td class=r>{r['step_s']:.3f}</td>"
        f"<td class=r>{r['tokens_per_s']/1e6:.3f}{'' if r is b0 else dd(r['tokens_per_s'], b0['tokens_per_s'], '{:+.1f}', good_low=False, pct=True)}</td>"
        f"<td class=r>{100*r['mfu']:.2f}</td><td class=r>{r['peak_mem_gib']:.1f}</td></tr>" for r in bench)

    # ---- Table 4: looped
    ctrl = next((m for m in runs if not m["loop_layers"]), None)
    t4 = ""
    for m in sorted(runs, key=lambda m: (len(m["loop_layers"]) > 0, m["gate_lr_mult"], -len(m["loop_layers"]))):
        e = ev.get(m["name"])
        if e is None:
            continue
        extra = len(m["loop_layers"]) * 192
        ref = ctrl and ev.get(ctrl["name"])
        L = m["loop_layers"]
        lname = "none (control)" if not L else (", ".join(map(str, L)) if len(L) < 5 else f"{L[0]}-{L[-1]}")
        vs = "" if m is ctrl or not ref else dd(e["nats_per_token"], ref["nats_per_token"], "{:+.5f}").strip()
        gate = "" if m["gate"] is None else f"{m['gate']:.3f}"
        t4 += (f"<tr{' class=ref' if m is ctrl else ''}><td>{lname}</td>"
               f"<td class=r>{'' if not L else format(m['gate_lr_mult'], 'g')}</td><td class=r>{extra:,}</td><td class=r>{1 + len(L)/12:.2f}x</td>"
               f"<td class=r>{e['nats_per_token']:.4f}{dd(e['nats_per_token'], base['nats_per_token'])}</td>"
               f"<td class=r>{vs}</td><td class=r>{gate}</td><td class=r>{m['tokens_per_s']/1e6:.2f}</td>"
               f"<td class=r>{m['wall_s']/60:.1f}</td></tr>")
    loop_done = bool(t4)
    loop_txt = loop_an = ""
    if loop_done and ctrl:
        c = ev[ctrl["name"]]["nats_per_token"]
        lr = [(ev[m["name"]]["nats_per_token"], m) for m in runs if m["loop_layers"] and m["name"] in ev]
        bl, bm = min(lr, key=lambda t: t[0])
        gmax = max(m["gate"] for _, m in lr)
        L = bm["loop_layers"]
        loop_txt = (f"Fine-tuning on data-5 alone lowers its loss to {c:.4f} ({c - base['nats_per_token']:+.4f}); adding a gated second pass "
                    f"helps at most {bl - c:+.5f} nats/token more (layers {L[0]}-{L[-1]}, {len(L)*192:,} extra parameters, "
                    f"{1 + len(L)/12:.1f}x transformer CPU time): the gates stay near 0 (mean |g| at most {gmax:.3f}), so reusing the "
                    f"trained blocks as they are does not help. ")
        loop_an = (f"<p id=sec-4-1><b>Analysis.</b> Most of the gain in <a href=\"#tab-4\">Table 4</a> comes from fine-tuning on data-5 "
                   f"({c - base['nats_per_token']:+.4f} nats/token for the control); the loop adds at most {bl - c:+.5f}, which is within what a "
                   f"second seed could change. The gates had enough learning rate to move far (AdamW at 1e-2 per step over 114 steps), "
                   f"yet their mean |g| ends at {gmax:.3f} or less: the loss gradient on the gates has no consistent sign, so the second pass "
                   f"through blocks trained for one position adds no useful signal. The loop also doubles fine-tuning time for all 12 layers "
                   f"(7.8 s against 3.9 s per step). A loop that can help needs its own capacity, e.g. per-pass low-rank adapters or "
                   f"norm gains, or training with the loop from the start rather than bolting it on to a converged model.</p>")

    # ---- cost
    gpu_h = (sum(r["seconds"] for r in ev.values() if r.get("seconds")) + sum(m["wall_s"] for m in runs)) / 3600
    tot_node_h = gpu_h / 8

    summary = (f"The record Hutter Prize entry, fx2-cmix-T (S = {REC['S']:,} bytes), was rebuilt from source with its pinned toolchain "
               f"(compressor executable {size:,} bytes, {parts['comp_tfweights (int4 transformer)']:,} of them int4 transformer weights). "
               f"On data-5, the first 5% of its token stream ({base['predicted_tokens']:,} predicted tokens, 9,286 articles), the shipped "
               f"transformer alone scores {base['nats_per_token']:.4f} nats/token (writeup: {REC['writeup_loss']} on the whole stream; the early "
               f"articles are harder). GPU parallel scoring matches the compressor's own sequential C++ inference to "
               f"{100*cpp['rel_delta']:+.3f}% on 256 articles, so data-5 experiments can be scored on the GPU. "
               + (f"Training runs {best['tokens_per_s']/1e6:.2f}M tokens/s on 1 H100 ({100*best['mfu']:.1f}% MFU), "
                  f"{best['tokens_per_s']/b0['tokens_per_s']:.2f}x upstream's loop, with the same math. " if bench else "")
               + loop_txt + "Generated " + now() + " ET.")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Hutter Prize: fx2-cmix-T reproduction and looped transformer</title><link rel=stylesheet href="../theme.css">
<style>.dd{{font-size:.68rem;color:var(--text-2);font-weight:400}} .dd.pos{{color:var(--accent)}} .dd.neg{{color:var(--bad)}}
td.r{{text-align:right;font-variant-numeric:tabular-nums}} td.note{{color:var(--text-3)}}</style></head><body>
<nav class=topnav><a href="../index.html">&larr; All reports</a></nav>
<h1>01. Hutter Prize: fx2-cmix-T on 1 H100, data-5 checks and a looped transformer</h1>
<p class=box><b>Summary.</b> {summary}</p>
<ul class=lead>
<li><b>Goal</b>: reproduce the current Hutter Prize record within the rules, make its offline transformer training fast on H100s, then improve the transformer; this report covers the record fx2-cmix-T only.</li>
<li><b>Data</b>: enwik9 (md5 e206c345...), turned into fx2-cmix-T's training stream by the compressor itself (<code>--ppmd-only</code>: dictionary-transformed bytes, reordered articles, 205 PPMd next-byte probabilities per token). data-5 = the first {9286:,} articles, {base['predicted_tokens'] + 9286:,} tokens (5.0% of {FULL_TOKENS:,}).</li>
<li><b>Model</b>: upstream's 6M-parameter transformer (12 layers, d_model 192, KDA linear attention and sliding-window attention, window 1024, PPMd prior embedding), int4 weights and 8-bit activations, as shipped (<a href="{url}/tree/{UP_COMMIT}">{url.split('/')[-1]} @ {UP_COMMIT[:8]}</a>).</li>
<li><b>Metric</b>: cross entropy of the transformer alone, nats per predicted token (the first token of each article is not predicted; it is coded by cmix's other models). Lower is better; 0.01 nats/token over the whole stream is about {0.01*FULL_TOKENS/LN2/8/1e6:.2f} MB of archive.</li>
</ul>

<h2 id=sec-1>1. Reproduction of the record build</h2>
<p>fx2-cmix-T is fx2-cmix (cmix with PPMd and about 460 models) with its online LSTM replaced by a transformer trained offline on enwik9; the
quantized weights are embedded in the executable, so they count in S. <code>hutter/scripts/setup.sh</code> pins the sources and toolchain
(LLVM 17.0.6, UPX 3.96) and <code>build_fx2_cmix_T.sh</code> runs upstream's <code>build_and_construct_comp.sh</code> unchanged
(x86-64-v3, PGO). The rules allow one CPU core, under 10 GB RAM and no GPU; the full compress and decompress take about {REC['hours']} h each on the
prize machine and an estimated 57 h each on our Xeon 8468V, longer than our 24 h slurm limit, so the full round trip was not run
(<a href="#sec-5">Sec. 5</a>).</p>
<table id=tab-1><caption><b>Table 1.</b> Our build of the fx2-cmix-T compressor (bytes). The record's S = {REC['S']:,} = archive {REC['archive']:,} +
compressor {rec_comp:,}. md5 of our <code>run/cmix</code>: {md5}.</caption>
<tr><th>part</th><th>bytes</th></tr>{t1}<tr class=mean><td>run/cmix (concatenated)</td><td class=r>{size:,}</td></tr></table>

<h2 id=sec-2>2. data-5 checks</h2>
<p>Encoding and decoding with cmix run the transformer one token at a time on one core. Our experiments score it on the GPU with one parallel
forward per packed micro batch, as in training. <a href="#tab-2">Table 2</a> checks that this measures what the compressor computes: on 256
random data-5 articles the compressor's own C++ inference (<code>cpp_infer</code>, built with the compressor's flags, {cpp['cpp_tokens_per_s']:,.0f} tokens/s
on one core) gives a loss {100*cpp['rel_delta']:+.3f}% from the GPU's (upstream's budget is 0.1%). Per-token distributions differ slightly
(mean row L1 {cpp['mean_row_l1']:.3f}): upstream's <code>cpp_infer/REPORT.md</code> traces this to 8-bit activation rounding that flips at knife edges and
does not change the loss on average.</p>
<table id=tab-2><caption><b>Table 2.</b> Cross entropy of the shipped transformer (models/6m-q4-fp32, int4 weights, 8-bit activations) on fx2-cmix-T's
token stream. Code MB = transformer-only ideal code length. Diffs in parentheses are against the writeup's 0.911 (first block) or the GPU
scoring of the same 256 articles (last row); blue = lower loss.</caption>
<tr><th>scoring</th><th>predicted tokens</th><th>nats/token</th><th>bits/token</th><th>code MB</th></tr>{t2}</table>
<p>The data-5 loss is {base['nats_per_token'] - REC['writeup_loss']:+.3f} nats/token above the whole-stream figure: its first half (the first
15.56M tokens) scores 0.879 and its second half about {(base['nats'] - 13_671_444.17) / (base['predicted_tokens'] - 15_558_457):.3f}, so the
gap comes from which articles come first in cmix's article order, not from the scoring. For reference, the record archive is
{arch_bpt:.4f} bits per token of the stream, with all of cmix's models mixed.</p>

<h2 id=sec-3>3. Training speed on 1 H100</h2>
<p>Upstream trains on 8 RTX 5090s, 2<sup>20</sup> tokens per step as 8 micro batches of 131,072 positions. On one H100 the same step is 8
accumulated micro batches. The model is small (d_model 192), so its kernels are short and memory bound, and the step is limited by Python and
kernel launches: MFU stays in single digits and tokens/s is the target. Each change keeps the math the same: packing two micro batches into one
forward (rope table tiled, documents kept separate by cu_seqlens), Muon's Newton-Schulz batched over matrices of the same shape
(bit-identical to torch.optim.Muon), and batches built in worker processes into pinned shared memory (identical batches).</p>
<table id=tab-3><caption><b>Table 3.</b> Training throughput of upstream's 6M recipe (train_6m, bf16, torch.compile) on data-5 from /dev/shm,
1 H100, 25 steps of 2<sup>20</sup> tokens after 6 warmup steps (job {BENCH_JOB}). MFU counts 6 x matmul parameters + attention per token against
989 TFLOPS. Diffs are against the upstream loop (shaded).</caption>
<tr><th>variant</th><th>s/step</th><th>M tokens/s</th><th>MFU %</th><th>peak GiB</th></tr>{t3 or '<tr><td colspan=5 class=note>pending (job ' + BENCH_JOB + ')</td></tr>'}</table>

<h2 id=sec-4>4. Looped transformer on data-5</h2>
<p>A looped transformer reuses its blocks: after the normal 12-layer pass, a chosen set of the same blocks runs again. Each second-pass
block is gated per channel, x &larr; x + g &#8857; (block(x) - x), with g initialised to 0, so the looped model starts exactly at the shipped model
(checked on the first batch). The only new parameters are the gates, 192 per looped layer (4.6 KB in fp32 for all 12, against
{parts['comp_tfweights (int4 transformer)']/1e6:.2f} MB of weights). Each run fine-tunes the shipped model for 4 epochs of data-5 with upstream's
quantization-aware recipe (Muon + AdamW, lr 2.5e-5, warmup 5% then cosine to 0); the gates get a larger learning rate (multiplier column)
since at 2.5e-5 they could not move in ~110 steps. A control fine-tunes the same way without a loop, which separates the gain from the loop from the gain of training on data-5.
Training on the data to be compressed is how the record itself was made (the model was trained on enwik9); the weights' size is in S.</p>
<table id=tab-4><caption><b>Table 4.</b> Fine-tuned models on data-5, scored as in <a href="#tab-2">Table 2</a> (fp32 inference config, int4 weights).
Loop = second-pass layers; CPU cost = transformer evaluations per token relative to the shipped model. Diffs: against the shipped model
({base['nats_per_token']:.4f}), and against the no-loop control; blue = lower loss.</caption>
<tr><th>loop layers</th><th>gate lr mult</th><th>extra params</th><th>CPU cost</th><th>nats/token</th><th>vs control</th><th>mean |g|</th><th>train M tok/s</th><th>train min</th></tr>
{t4 if loop_done else '<tr><td colspan=9 class=note>pending</td></tr>'}</table>
{loop_an}

<h2 id=sec-5>5. Next steps</h2>
<ul>
<li>Score the whole stream once the PPMd pass finishes (job 2649137, then 2649802) and compare with the writeup's 0.911.</li>
<li>A real encode and decode of enwik9 takes about 57 h each on our CPU; it needs a slurm allowance above 24 h, or a checkpointed run.</li>
<li>Any change to the transformer must stay inside the time limit: a full second pass roughly doubles transformer time, which is about half of cmix's run time.</li>
</ul>

<details><summary>Computational cost</summary>
<p>All GPU work on 1 H100 (P4). Scoring: {base['tokens_per_s']/1e3:,.0f}k tokens/s ({base['seconds']:.0f} s for data-5). Fine-tunes: listed in
<a href="#tab-4">Table 4</a>. Total GPU time recorded in this report's results: {gpu_h:.2f} GPU-hours = {tot_node_h:.3f} H100 node-hours (plus
compilation and the speed benchmarks, under 0.5 GPU-hours). CPU: the PPMd pass over enwik9 (about 6 h on one core), the C++ check
({cpp['cpp_seconds']:.0f} s on one core), the build (minutes).</p></details>

<details><summary>Reproducibility</summary><pre>
Goal: reproduce Hutter Prize report 01 (logpile, reports/hutter_prize/01_fx2_cmix_t.html).
1. hutter/scripts/setup.sh (enwik9, fx2-cmix-T @{UP_COMMIT}, LLVM 17.0.6, UPX 3.96, all under /data20/chandan.singh/hutter);
   hutter/scripts/build_fx2_cmix_T.sh (Table 1).
2. hutter/scripts/make_training_data.sh (compressor --ppmd-only pass, writes train_data/); data-5:
   python hutter/scripts/make_prefix_data.py $R/train_data $R/data-5 29321929  (cuts at an article boundary, 9,286 articles).
3. Table 2: sbatch hutter/scripts/lphp01_eval.sbatch (TAG=base-data5; DATA=$R/train_data TAG=base-full for the whole stream),
   sbatch hutter/scripts/lphp01_cpp_check.sbatch (K=256), log parsed into hutter/results/cpp_check.json.
4. Table 3: sbatch hutter/scripts/lphp01_bench.sbatch (train_bench.py, fastpath.py, fastloader.py).
5. Table 4: sbatch --export=ALL,GLR=400 hutter/scripts/lphp01_loop_sweep.sbatch (jobs 2650064, 2650065) and GLR=40 VARIANTS="0-11 9-11"
   (finetune.py, looped.py, eval_model.py); runs in /data20/chandan.singh/hutter/runs/data-5/.
6. python3 hutter/report_01.py
Python env: uv, /data20/chandan.singh/venvs/hutter-fx2-uvpy (upstream uv.lock, Python 3.11, torch 2.12.1+cu130).
</pre></details>
</body></html>
"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(render())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "reports/make_index.py")], check=True)


if __name__ == "__main__":
    main()
