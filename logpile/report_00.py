"""Render reports/00_algorithm.html: a compact overview of the algorithm (the original gptzip coder and what logpile
changes). No results: measurements live in report 01. Then rebuilds reports/index.html.
  .venv/bin/python -m logpile.report_00
"""
import html, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "00_algorithm.html")
E = html.escape
R01 = "01_basic_benchmarking.html"
sys.path.insert(0, os.path.join(ROOT, "data", "benchmarks"))
from vllm_models_list import table_html  # noqa: E402  (Table 1: models tested on CPU and GPU)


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
     f'(<a href="#tab-1">Table 1</a>); the base model compresses 16% to 21% better (<a href="{R01}#sec-1-1">report 01, Sec. 1.1</a>).', "benchmarks: SmolLM2-135M (CPU), Qwen3-0.6B-Base (GPU)"),
    ("Token match model (<code>match=True</code>)", "<code>_batch.py: MatchModel</code>",
     "Adds probability to the token that followed the last earlier repeat. Helps short-context models only.", "off"),
    ("Attention sinks (<code>sink=S</code>)", "<code>_batch.py: Context</code>",
     "Keep the first S tokens in every rebuilt window (StreamingLLM). Alone it leaves the ratio unchanged; it matters with the "
     f'cache shift (<a href="{R01}#sec-1-4">report 01, Sec. 1.4</a>).', "off"),
    ("sep", "Speed"),
    ("Induction lookup coding (<code>induction_lookup=K</code>)", "<code>induction_lookup.py</code>",
     "Guess up to K&minus;1 tokens from earlier repeats and check them in one forward (<a href=\"#sec-2-1\">Sec. 2.1</a>).",
     "off"),
    ("Chunked zip (<code>chunk=C</code>)", "<code>parallel.py</code>",
     "Zip C tokens per forward; unzip re-runs each forward with guessed inputs. Replaced by the parallel-forward zip "
     f'(<a href="{R01}#sec-1-3">report 01, Sec. 1.3</a>).', "off"),
    ("Preallocated KV cache", "<code>_cache.py</code>", "In-place writes instead of <code>torch.cat</code> per forward; same bits.",
     "default"),
    ("Parallel-forward zip, CPU (<code>parallel_zip=True</code>)", "<code>prefill.py</code>, <code>invariant/</code>",
     "Zip scores each context window in one forward, unzip decodes token by token; fixed-order kernels make the two bitwise "
     "equal (<a href=\"#sec-2-2\">Sec. 2.2</a>).", "off; on in every benchmark"),
    ("Parallel-forward zip, GPU", "<code>vllm_coder.py: VllmCoder</code>",
     "The same on one GPU with vLLM&rsquo;s batch-invariant mode: independent segments of up to 8,192 tokens, all zipped in one "
     "batch and unzipped in one batch (<a href=\"#sec-2-2\">Sec. 2.2</a>).", "separate coder"),
    ("KV cache shift (<code>shift=True</code>)", "<code>_cache.py: PreallocLayer.shift</code>",
     "When the window fills, drop the oldest cache entries and rotate the kept keys back to their new positions instead of "
     "re-prefilling the kept tokens; rotary-position models only (not GPT-2). With 4 sink tokens kept, zip is 43% to 49% faster "
     "on 100 KB inputs for a ratio at most 0.3% lower; with no sink the ratio drops by about 30% "
     f'(<a href="{R01}#sec-1-7">report 01, Sec. 1.7</a>).', "off"),
    ("Multi-stream batching (<code>streams=N</code>)", "<code>codec.py</code>",
     "Code N segments in lockstep batches; each starts with no context, so logs get larger.", "off"),
]


def tab_changes():
    o = ['<div class=wide><table id=tab-3 class=text><caption><b>Table 3.</b> What logpile changes in gptzip. <i>Where</i>: file '
         'under <code>logpile/</code>. <i>Status</i>: <b>default</b> = on by default, <b>off</b> = an option of <code>ArithmeticCoder</code>, '
         'off by default. Nothing else aids compression by default: no dictionary, no text transform, no second compressor. '
         f'Sizes and zip / unzip times for each are in <a href="{R01}">report 01</a>.</caption>'
         '<tr><th>change</th><th>where</th><th>what it does</th><th>status</th></tr>']
    for r in CHANGES:
        o.append(f'<tr class=sep><td colspan=4>{r[1]}</td></tr>' if r[0] == "sep" else
                 f'<tr><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>')
    return "".join(o) + "</table></div>"


CPU_GPU = [  # (aspect, CPU: ArithmeticCoder(parallel_zip=True), GPU: VllmCoder)
    ("Code", "<code>codec.py</code>, <code>prefill.py</code>, <code>invariant/</code>", "<code>vllm_coder.py</code>"),
    ("Weights and kernels", "fp32; fixed-order kernels make one forward over N tokens equal N one-token steps bitwise",
     "bf16; vLLM 0.31 with <code>VLLM_BATCH_INVARIANT=1</code>, so prefill and decode logits are bitwise equal"),
    ("Context on long inputs", "One window as long as the model allows (SmolLM2-135M: 8,192 tokens); when full it is rebuilt "
     "from the last 3/4 and coding goes on", "Independent segments of at most 8,192 tokens, each coded with only its own earlier "
     "tokens as context: context is lost at every boundary"),
    ("Probabilities to integers", "float32 softmax, float64 cumulative sum; at least 2 counts per token, total 2<sup>30</sup>",
     "Integer counts <code>floor(exp(logit &minus; max) &times; 2<sup>24</sup>)</code>, summed exactly on the GPU; at least 2 "
     "counts per token, total 2<sup>30</sup>; only the coded token&rsquo;s two bounds go to the host"),
    ("Unzip token search", "Binary search over the full CDF on the host (<code>native/range.c</code>)", "On the GPU, two levels: every 512th cumulative count, then the "
     "512 entries of that block"),
    ("Container", "<code>LC\\x03</code>, a flags byte, window, keep and stream lengths (about 10 bytes)",
     "<code>LPV1</code>, an 8-byte hash of the engine config (unzip refuses another model, vLLM version, GPU type or segment "
     "length), then about 4 bytes per segment"),
    ("Batching in the benchmarks", "One input at a time", "Every segment of every input of a dataset in one batch"),
    ("Models that round-trip", "GPT-2, SmolLM2-135M, Qwen3-0.6B", "Qwen3-0.6B and Qwen3-0.6B-Base only (bf16 or FP8)"),
]


def tab_cpu_gpu():
    o = ['<div class=wide><table id=tab-2 class=text><caption><b>Table 2.</b> The two parallel-forward coders: CPU '
         '(<code>ArithmeticCoder(parallel_zip=True)</code>) and GPU (<code>VllmCoder</code>). Both zip in one forward per window '
         'or segment, unzip one token per step, and use the same 32-bit range coder. On inputs that fit one window or segment '
         f'(the 10 KB inputs of <a href="{R01}#tab-3">report 01, Table 3</a>) they differ only by precision and rounding: '
         'Qwen3-0.6B ratio 15.8 on CPU, 15.7 on GPU.</caption><tr><th>aspect</th><th>CPU</th><th>GPU</th></tr>']
    o += [f"<tr><td>{a}</td><td>{c}</td><td>{g}</td></tr>" for a, c, g in CPU_GPU]
    return "".join(o) + "</table></div>"


def page():
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], capture_output=True, text=True,
                         env={**os.environ, "TZ": "America/New_York"}).stdout.strip()
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>logpile algorithm</title><link rel=stylesheet href="theme.css"><style>
table.text td:nth-child(3){{min-width:30ch;max-width:62ch}} #tab-2 td:nth-child(2){{max-width:48ch}} ol.steps li{{margin:.15rem 0}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>00. The algorithm: an overview</h1>
<p class=box><b>Summary.</b> logpile compresses text losslessly by letting a language model predict each next token and coding
the actual token with an arithmetic coder, so likely text costs few bits. It starts from gptzip, whose coder is already within
1 bit of the model&rsquo;s cross-entropy, and changes what surrounds it: any input length, a self-contained file format, a
long-context model, and fewer model forwards per token (<a href="#tab-3">Table 3</a>). The main open problem is speed: coding needs
one forward per token, on both zip and unzip. Results are in <a href="{R01}">report 01</a>. Generated {now} ET.</p>
<ul class=lead>
<li><b>Code:</b> logpile in <code>logpile/</code>; upstream <a href="https://github.com/jxmorris12/gptzip">jxmorris12/gptzip</a>
(commit <code>1c3a8e7</code>, Apache-2.0), which logpile builds on.</li>
<li><b>Layout:</b> below, the models tested on CPU and GPU (<a href="#tab-1">Table 1</a>) and how the two coders differ
(<a href="#tab-2">Table 2</a>); the coding loop in <a href="#sec-1">Sec. 1</a>; logpile&rsquo;s changes in <a href="#sec-2">Sec. 2</a>
(<a href="#tab-3">Table 3</a>).</li>
</ul>
{table_html()}
{tab_cpu_gpu()}

<h2 id=sec-1>1. The coding loop (gptzip)</h2>
<figure id=fig-1><figcaption>Fig. 1. One iteration per token; encoder and decoder run the same loop.</figcaption>
<div class=sub>Shaded: the step that costs time (the model forward) and the step that fixes the bit format (the range coder). Hover a
box for its detail.</div>{fig_pipeline()}</figure>
<ol class=steps>
<li><b>Model forward</b> on the previous token (BOS first) with the KV cache, then a float32 softmax over the vocabulary.</li>
<li><b>Integer CDF</b> (<code>native/cdf.c</code>): scale the probabilities to a total of 2<sup>30</sup> counts, at least 2 per
token, so no token gets zero width.</li>
<li><b>Range coder</b> (<code>native/range.c</code>): 32-bit bounds with E1/E2/E3 renormalization. The encoder narrows the interval to
the token&rsquo;s slice; the decoder finds the slice that holds the code value, which gives the token.</li>
</ol>
<p><b>Determinism.</b> The decoder must compute the encoder&rsquo;s probabilities bit for bit, so both run the same calls on the same
software and hardware type. That is also why zip cannot simply score the known text in one forward with stock kernels: a
full-sequence forward and one-token steps use different kernels and differ by up to 3.7e-5 in probability
(<a href="#sec-2-2">Sec. 2.2</a> fixes this).</p>
<details class=more><summary>Numerical safety of the coder</summary>
<p>Every token keeps an interval of at least 2 integers and the bounds cannot overflow, so the coder is lossless; it emits 716 bits
for 716.8 bits of GPT-2 cross-entropy on 712 tokens and takes under 1% of run time. The 2-count floor costs under 0.001 bits per
token. One boundary is computed in float64 rather than as an exact integer product; both sides use the same function, so this is
deterministic, and the exact form would change the format.</p></details>

<h2 id=sec-2>2. What logpile changes</h2>
{tab_changes()}
<h3 id=sec-2-1>2.1 Induction lookup coding</h3>
<p>A forward over a few tokens costs little more than over one, because time goes to reading the weights. Both sides guess the next
K&minus;1 tokens by finding the latest earlier occurrence of the last few coded tokens and copying what followed; one forward checks
all guesses; tokens are coded while the guesses hold. The guesses depend only on tokens already coded, so both sides make identical
calls and the scheme is lossless under gptzip&rsquo;s own premise. Against the sequential coder it pays on repetitive logs, but
the parallel-forward zip is faster still (zip about 4.5x slower than it on 100 KB agent sessions;
<a href="{R01}#sec-1-2">report 01, Sec. 1.2</a>), so it is off.</p>
<h3 id=sec-2-2>2.2 Parallel-forward zip</h3>
<p>The encoder knows every token, so zip could score the whole input in one forward while unzip keeps decoding one token at a time.
This needs a model whose full-sequence forward and one-token steps give identical bits, which stock kernels do not. Two
implementations do it (<a href="#tab-2">Table 2</a>); a first version with fixed-shape chunks is an ablation (<a href="{R01}#sec-1-3">report 01, Sec. 1.3</a>).</p>

<h2 id=sec-3>3. Next steps</h2>
<ul>
<li>The GPU coder on more models: of seven models tried, only Qwen3-0.6B and Qwen3-0.6B-Base round-trip (<a href="#tab-1">Table 1</a>), also in FP8 but not with integer weight-only quantization; the bf16 base model is the GPU default.</li>
<li>Confidence-aware mixing for the match model; exact integer scaling in <code>range.c</code> (a format change).</li>
<li><b>Window rebuild cost.</b> Each rebuild re-prefills 3/4 of the window, about 3 rows per new token. That is 9% to 18% of
unzip time (a batched prefill row costs 20x to 40x less than a decode step) but 53% to 74% of one-forward zip time, by the
fitted costs of <a href="{R01}#tab-4">report 01, Table 4</a>. The cache shift (<a href="#tab-3">Table 3</a>; with 4 sink
tokens) removes most of that zip cost; two other options to measure:
<ul><li>keep less at each rebuild (<code>keep</code> = window / 2: about 1 rebuilt row per new token instead of 3, at the cost of
a shorter context right after each rebuild);</li>
<li>a longer window: fewer rebuilds, but every decode step attends over a longer cache (Qwen3-0.6B&rsquo;s 40,960 tokens is
part of why it is the slowest model on CPU).</li></ul></li>
<li><b>Cache shift on GPU.</b> The vLLM coder never slides a window (segments of at most 8,192 tokens fit Qwen3-0.6B&rsquo;s
context), so the shift does not speed it up; a GPU sliding-window mode with the shift and 4 sinks would let segments run longer
than the context, which raises the ratio rather than the speed.</li>
<li><b>GPU unzip throughput.</b> On the vLLM coder, unzip reaches at most 3.5% MFU (<a href="{R01}#tab-1">report 01, Table 1</a>):
each decode step waits for the range decoder on the host before the next token is known, so it costs about twice a plain vLLM
decode step of the same batch, and only about 60 segments of 8,192 tokens fit in KV memory at once. Options: run the range decoder
on the GPU (per-sequence integer state, no host round trip per step), and choose the segment length per use (2,048 tokens: unzip
3.7x to 3.9x faster than 8,192 for a ratio 4% to 12% lower).</li>
</ul>

<details><summary>Computational cost</summary><p>None: this report describes the algorithm and runs nothing; measurements and their
cost are in <a href="{R01}">report 01</a>.</p></details>
<details><summary>Reproducibility</summary>
<p>Regenerate: <code>.venv/bin/python -m logpile.report_00</code> (no inputs).</p>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/logpile, write reports/00_algorithm.html with a generator logpile/report_00.py: a compact overview, no results. At the top, after the lead bullets: Table 1, the LMs tested (GPT-2, gpt2-xl, SmolLM2-135M, Qwen3-0.6B, Qwen3-0.6B-Base, its FP8 by vLLM, Qwen3-0.6B-FP8, -GPTQ-Int8, RedHatAI w4a16, granite-4.0-350m, Qwen3.5-0.8B) with parameters, context, CPU and GPU status (works with the ratio of report 01 Table 3, or fails / not run) and a one-line reason for each failure, rendered by table_html() in data/benchmarks/vllm_models_list.py from data/benchmarks/results/vllm_models/ and data/benchmarks/sec1_data.py, models not yet run in collapsed notes; right below it Table 2, how the CPU coder (parallel_zip=True) and the GPU coder (logpile/vllm_coder.py) differ: weights and kernels, context on long inputs (sliding window vs independent 8,192-token segments), probabilities to integers, unzip token search, container, batching, models that round-trip. Then Describe the gptzip coding loop (jxmorris12/gptzip @ 1c3a8e7: one CPU forward per token with KV cache, float32 softmax, integer CDF with total 2^30 and at least 2 counts per token in native/cdf.c, 32-bit range coder with E1/E2/E3 in native/range.c, the determinism requirement, numerical safety in a collapsed note), then a table of logpile's changes (sliding window, container, int8 engine, model choice, match model, attention sinks = sink=S, induction lookup coding = induction_lookup=K in logpile/induction_lookup.py, chunked zip = chunk=C, preallocated KV cache, KV cache shift = shift=True, parallel-forward zip on CPU = parallel_zip=True and on GPU = logpile/vllm_coder.py, multi-stream batching; say nothing else aids compression by default) and two short subsections on induction lookup coding and parallel-forward zip (CPU invariant kernels; GPU segments, on-GPU integer CDF, two-level search, config fingerprint), linking to reports/01_basic_benchmarking.html for every measurement; end with next steps, including the window rebuild cost and the options keep = window / 2 and a longer window, and GPU unzip throughput (a range decoder on the GPU; segment length). Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
<script>function openTo(h){{const el=h&&document.getElementById(h.slice(1));if(!el)return;for(let d=el.closest("details");d;d=d.parentElement.closest("details"))d.open=true;el.scrollIntoView();}}
addEventListener("hashchange",()=>openTo(location.hash));openTo(location.hash);
document.addEventListener("click",e=>{{const a=e.target.closest('a[href^="#"]');if(a)setTimeout(()=>openTo(a.getAttribute("href")),0);}});</script>
</body></html>
"""


def main():
    open(OUT, "w").write(page())
    print("wrote", OUT)
    subprocess.run(["python3", os.path.join(ROOT, "reports", "make_index.py")], check=True)


if __name__ == "__main__":
    main()
