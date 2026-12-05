"""Render reports/01b_improvements.html: ideas for a much faster GPU unzip (speculative decoding and otherwise), ranked,
with an expandable description of each, a critique of the analysis in report 01 Sec. 3.3, and the next experiments.
No new runs: numbers come from report 01 (Tables 1, 9, 10 and Sec. 1.1), report 02 (the pilot fine-tune) and
data/benchmarks/results/{vllm_spec,vllm_spec_profile,spec_sim,vllm_long_1m}. The ideas were reviewed and extended by a
Claude Fable 5.2 agent given those numbers and the code (read-only). Then rebuilds reports/index.html.
  python -m ilogs.report_01b
"""
import json, os, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "01b_improvements.html")
RES = os.path.join(ROOT, "data", "benchmarks", "results")
R01, R02 = "01_runs.html", "02_agent_log_data.html"
QWEN = '<a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen3-0.6B-Base</a>'


def load(*p):
    with open(os.path.join(RES, *p)) as f:
        return json.load(f)


def numbers():
    """The measured numbers the estimates start from."""
    m = "Qwen3-0.6B-Base@fp8"
    sp = lambda k: load("vllm_spec", f"pairlogs_1m_first2__seg8192{f'_spec{k}batch' if k else ''}__{m}.json")["batch"]
    pr0 = load("vllm_spec_profile", f"pairlogs_1m_first2__seg8192__{m}.json")
    pr8 = load("vllm_spec_profile", "v2_batched", f"pairlogs_1m_first2__seg8192_spec8batch__{m}.json")
    sim = load("spec_sim", "pairlogs_long-1m_first2__batch.json")["by_k"]
    top1 = load("spec_sim", f"top1__pairlogs_long-1m_first2__{m}.json")
    ratio = {s: load("vllm_long_1m", f"pairlogs__seg{s}__{m}.json")["batch"] for s in (512, 1024, 2048, 4096, 8192)}
    gm = lambda b: b.get("ratio_gmean") or b.get("ratio")
    zr = load("vllm_spec_profile", f"pairlogs_1m_first2__seg8192__{m}.json")
    zp, zb = zr["profile"], zr["batch"]
    nbytes = sum(f["bytes"] for f in zr["files"].values())
    bpt = nbytes / zb["tokens"]
    zx = dict(zip_tps=zb["zip_tok_per_s"], bpt=bpt, tok_per_tb=1e12 / bpt, tok_per_gb=1e9 / bpt,
              nh_tb=1e12 / bpt / zb["zip_tok_per_s"] / 3600 / 8, zs=zb["zip_s"], zcdf=zp["zip_cdf"], zlog=zp["zip_logits"],
              zhost=zp["zip_host"], zbody=zb["zip_s"] - zp["zip_cdf"] - zp["zip_logits"] - zp["zip_host"])
    return dict(**zx, u0=sp(0)["unzip_s"], u8=sp(8)["unzip_s"], u16=sp(16)["unzip_s"],
                st0=pr0["profile"]["unzip_steps"], st8=pr8["profile"]["unzip_steps"],
                ms0=1000 * pr0["batch"]["unzip_s"] / pr0["profile"]["unzip_steps"],
                ms8=1000 * pr8["batch"]["unzip_s"] / pr8["profile"]["unzip_steps"],
                tpr8=sim["8"]["tokens_per_round"], tpr32=sim["32"]["tokens_per_round"], max8=sim["8"]["max_rounds"],
                top1=100 * top1["top1"], run=top1["mean_run"], ratio=ratio, gm=gm)


# (id, title, speedup, ratio cost, exactness risk, effort, rank, body html)
def ideas(n):
    r = n["ratio"]
    return [
("F1", "Fine-tune the model on agent logs, then spend the ratio gain on shorter segments",
 "2.9x at seg 2,048; 4.2x at seg 1,024", "none against today (the gain is spent)", "low: FP8 round trip of the merged weights",
 "low: the fine-tuning code exists", 1, f"""
<li><b>Mechanism:</b> shorter segments mean more segments decoded in parallel and fewer steps per segment, at a lower
ratio. A model fine-tuned on agent logs raises the ratio, and that gain can buy shorter segments at today&rsquo;s
ratio. The pilot LoRA fine-tune of <a href="{R02}">report 02</a> (2.94B tokens, 1.8 node-hours) raised the ratio of the
report 01 agent-log benchmarks by 3% to 26% (median +25%).</li>
<li><b>Estimate:</b> today on PairLogsLong (<a href="{R01}#tab-1">report 01 Table 1</a>), ratio by segment length is
7.86 / 9.12 / 10.46 / 11.82 / 13.12 at 512 / 1,024 / 2,048 / 4,096 / 8,192 tokens, and unzip at 2,048 is 2.9x faster than
at 8,192 (4.2x at 1,024). With +25%, segments of 2,048 give about 13.1, today&rsquo;s ratio at 8,192, and segments of
1,024 about 11.4. Speculative unzip multiplies on top, though less than at 8,192 (4x as many segments make the verify
rows cost more).</li>
<li><b>Ratio cost:</b> none against today; the fine-tune&rsquo;s gain is given up for speed.</li>
<li><b>Exactness:</b> the merged checkpoint is a plain Hugging Face model; only the FP8 round trip needs a re-test.</li>
<li><b>Measure first:</b> the gain on PairLogsLong itself and how it changes with segment length (fine-tuning may help
short segments, which have little context, more than long ones).</li>"""),
("N2", "Cut the fixed cost of each vLLM step",
 "1.5x to 2.3x inside vLLM; 4x to 5x with a custom decode loop", "none", "none inside vLLM; high for a custom loop",
 "medium (inside vLLM) to high (custom loop)", 3, f"""
<li><b>Mechanism:</b> a step costs about {n["ms0"] - 1.4:.1f} ms outside the coder, whether it has 81 rows (no drafts) or
729 (k = 8; <a href="{R01}#tab-9-notes">report 01 Table 9 notes</a>). A decode forward of a 0.6B model over these rows
should take 2 to 3 ms, so the step is bound by host work (presumably the vLLM scheduler and its per-request Python), not
by the GPU. Nobody has broken that time down yet.</li>
<li><b>Steps:</b> profile the engine core (py-spy); CUDA graphs on the speculative path (the plain draft-model speculator
has none); the n-gram drafter in C with an incremental hash index (1.4 ms to about 0.1 ms per step); skip padded verify
rows (below).</li>
<li><b>Estimate:</b> {n["ms8"]:.1f} ms to about 8 ms per step at k = 8 gives about 2.3x. A custom decode loop with the
range decoder on the GPU (no host sync per step, about 4 ms per step) would give 4x to 5x.</li>
<li><b>Exactness:</b> none inside vLLM. A custom loop must keep prefill and decode logits bit-identical
(<a href="{R01}#sec-3-2">report 01 Sec. 3.2</a>), which is the main risk.</li>"""),
("N1", "Quick fixes: KV headroom, skip padded rows, faster drafter",
 "1.2x to 1.4x", "none", "none (FP8 KV: zip must match)", "hours (FP8 KV: medium)", 2, f"""
<li><b>KV headroom:</b> the run without drafts took {n["st0"]:,.0f} steps although a segment needs at most 8,192. The 81
segments hold 651k tokens against 494k of KV memory, so memory likely filled at about step 6,100 and about 20 segments
were preempted and rerun. This is inferred from the step count, not measured. If right, a baseline that fits in memory
takes about 120 s, not {n["u0"]:.1f} s, and the gain of speculative unzip is closer to 1.2x than 1.5x. Fix:
<code>gpu_memory_utilization</code> 0.92 (about 650k tokens) now; FP8 KV cache later (it changes the logits, so zip must
use it too, and batch invariance needs re-checking).</li>
<li><b>Padded rows:</b> the drafter pads every segment to k rows even with no match, and the coder still computes CDF
bounds for those rows (about 5.4 ms per step per 648 rows at k = 8 to 16); they can be skipped.</li>
<li><b>Drafter in C:</b> see <a href="#idea-n2">N2</a>.</li>"""),
("N3", "Equal-rounds segmentation at zip time",
 "up to 1.67x for one file; about 1x at scale", "about neutral", "none", "low to medium", 4, f"""
<li><b>Mechanism:</b> the simulator predicts unzip rounds exactly (<a href="{R01}#tab-9">report 01 Table 9</a>), and zip
has the whole text, so zip can place segment boundaries so that every segment needs the same simulated rounds: easy
segments grow (ratio up), hard ones shrink (ratio down). Boundaries are already stored per segment.</li>
<li><b>Estimate:</b> at k = 8 the slowest segment needs {n["max8"]:,} rounds and the mean about 3,160, so at most 1.67x
while all segments fit in memory at once (one file). With many files the batch is memory-bound and wall time follows
total rounds, which balancing does not change.</li>
<li><b>Also free:</b> admit the hardest segments first, and admit by segment length.</li>
<li>An earlier version of this idea split only the hardest segments, for about 1.5x at about 4% lower ratio; equal rounds
should do as well at about no ratio cost.</li>"""),
("F2", "A draft head trained with the fine-tune (MTP or EAGLE), combined with the n-gram drafts",
 "1.2x to 1.5x", "none (a joint loss needs a ratio check)", "low: heads only propose drafts", "high (weeks)", 5, f"""
<li><b>Mechanism:</b> the n-gram drafter copies repeats; it cannot guess predictable text it has not seen. A small head
on the model&rsquo;s hidden states guesses the next few tokens. The best simulated draft is a hybrid: n-gram when its match
is long (8 or more tokens), the model draft otherwise (<a href="{R01}#tab-10">report 01 Table 10</a>).</li>
<li><b>Estimate:</b> the target&rsquo;s own top-1 is right {n["top1"]:.1f}% of the time (mean correct run {n["run"]:.2f}
tokens). With a head as good as that, the hybrid cuts the slowest segment&rsquo;s rounds 1.4x and the mean 1.52x at
k = 8 (1.96x mean at k = 32); with a head keeping 80% of the correct guesses, 1.20x and 1.24x, before the head&rsquo;s own
time per step. Fine-tuning might raise top-1 to about 82% to 84% (a guess, measurable from zip logits). Worth about
1.3x to 1.5x once <a href="#idea-n3">N3</a> or a memory-bound batch makes the mean matter more than the slowest segment.</li>
<li><b>Fine-tuning does not raise n-gram acceptance:</b> a copied draft is accepted only if it equals the true token,
whatever the model. Fine-tuning helps the ratio and model-based drafts only.</li>
<li><b>Hard segments:</b> the slowest segments advance 1.55 to 1.78 tokens per step, probably on new ids and hashes that no
training can predict. Measure top-1 in the slowest tenth of segments before investing.</li>
<li><b>Training cost:</b> about the pilot fine-tune&rsquo;s (1.8 node-hours per 2.94B tokens). vLLM 0.31&rsquo;s V2 runner
serves <code>eagle</code>, <code>mtp</code> and <code>dflash</code>; switching the method changes the target&rsquo;s code
path, so the round trip must be re-checked.</li>
<li><details><summary>Head styles: Medusa, MTP, EAGLE, DFlash</summary><ul>
<li><b>Medusa</b> (<a href="https://arxiv.org/abs/2401.10774">Cai et al., 2024</a>): K extra output heads on the last
hidden state at position t; head i predicts token t+1+i directly, all in parallel. Almost free to run, but head i does
not see the tokens before it, so accuracy falls fast with depth (runs of 2 to 3 tokens). It is weakest right after a
miss, when the just-decoded token is the surprising one.</li>
<li><b>MTP, multi-token prediction</b> (<a href="https://arxiv.org/abs/2404.19737">Gloeckle et al., 2024</a>;
<a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3</a>): the model is trained with extra losses for later tokens.
DeepSeek-V3 chains small transformer modules, each taking the previous hidden state and the embedding of the token at its
depth, so drafts are causal; it reports 85% to 90% acceptance for the second token. Usually trained with the model,
which fits a fine-tune here; the extra loss must not lower the main model&rsquo;s ratio.</li>
<li><b>EAGLE</b> (<a href="https://arxiv.org/abs/2401.15077">Li et al., 2024</a>; EAGLE-2; <a
href="https://arxiv.org/abs/2503.01840">EAGLE-3</a>): a one-layer autoregressive draft model on the target&rsquo;s
features and the drafted tokens; EAGLE-2 drafts a tree, EAGLE-3 fuses low, middle and high layer features and reports
runs of 4 to 6 tokens. Trained on the frozen target, so the ratio is unchanged; k sequential passes of one layer per
step.</li>
<li><b>DFlash</b> (listed by vLLM 0.31; details not checked here): drafts a block of tokens in one pass of a small
diffusion-style model conditioned on the target&rsquo;s hidden states, aiming at EAGLE-like accuracy without its
sequential passes.</li>
<li>No head needs bit-exact outputs: drafts only decide how many positions one forward verifies.</li></ul></details></li>"""),
("N4", "Tree or multi-candidate verification",
 "about 1.15x over F2", "none", "medium", "very high: no tree attention or KV forking in vLLM", 6, f"""
<li><b>Mechanism:</b> verify the top m candidates at the first draft position (a draft tree) instead of one chain.</li>
<li><b>Estimate:</b> in a geometric model of acceptance, 3.7 to 4.3 tokens per step with the draft head of <a href="#idea-f2">F2</a>.</li>
<li><b>Why not now:</b> vLLM 0.31 has neither tree attention masks nor KV forking for this path.</li>"""),
("N5", "Ideas that do not pay",
 "&ndash;", "&ndash;", "&ndash;", "&ndash;", 7, f"""
<li><b>Hints in the stream</b> (which occurrence to copy, where drafts fail): the stream is about 1.9 bits per token, so
1 bit per round (about 0.4 bit per token) costs about 20% of ratio; <a href="#idea-n3">N3</a> gets more speed for less.</li>
<li><b>Longer drafts or better copy rules:</b> k = 32 gives {n["tpr32"]:.2f} tokens per step against {n["tpr8"]:.2f} at
k = 8, and voting, chaining, infini-gram counts and held-out sessions change it by at most 2%: rounds are set by the number
of misses, not by copy length.</li>
<li><b>Overlapping drafting with the forward:</b> the next draft depends on the token this step decodes; only the
all-accepted continuation could be prepared early.</li>
<li><b>Jacobi or lookahead decoding:</b> the range decoder&rsquo;s state chains through every position, so an exact
version reduces to the current scheme; reusing argmaxes after a miss as the next drafts adds at most a few percent.</li>
<li><b>A fixed primer or two-wave anchor contexts:</b> already a dead end in report 01; anchors of length L with dependents
conditioned on them average the ratio of 2L at the latency of 2L.</li>
<li><b>A smaller model for hard segments:</b> pointless at 0.6% MFU. The reverse (a larger fine-tuned model at shorter
segments) may be worth a zip-only check.</li>"""),
    ]



# zip ideas: same tuple layout as ideas()
def zip_ideas(n):
    return [
("ZN1", "One coder process per GPU, files sharded across the 8 GPUs of a node",
 "8x per node", "none", "none (same GPU type, which the config fingerprint enforces)", "trivial", 1, f"""
<li><b>Mechanism:</b> every measurement so far uses one H100; zip has no cross-file state, so one process per GPU with the
files split between them scales linearly per node.</li>
<li><b>Scale:</b> today about {n["zip_tps"]:,.0f} tokens/s per GPU, so 1 TB of agent logs (about {n["tok_per_tb"] / 1e9:,.0f}B
tokens at {n["bpt"]:.1f} bytes per token) takes about {8 * n["nh_tb"]:,.0f} GPU-hours of zip: {8 * n["nh_tb"]:,.0f} node-hours
with one GPU per node, {n["nh_tb"]:,.0f} with all 8. GB/s throughput is out of reach
for this model: 1 GB/s is about {n["tok_per_gb"] / 1e6:,.0f}M tokens/s, and one H100 at 100% MFU does about 820,000.</li>"""),
("ZN2", "Exact CDF bounds from two reductions instead of a vocabulary-wide cumsum; one native encoder call per chunk",
 "about 1.35x", "none: the same bytes", "none: integer arithmetic, provably equal", "hours", 2, f"""
<li><b>Mechanism:</b> zip needs three numbers per row: the sum of the integer weights c below the coded token, c at the
token, and the total. <code>_cumulative</code> / <code>bounds_rows</code> build a full int64 prefix sum over 151,936
entries for that. Each c = floor(exp(&middot;) &times; 2<sup>24</sup>) is an integer of at most 2<sup>24</sup>, so a float64
sum of any subset is exact in any order (the total stays under 2<sup>41</sup>): one total and one masked sum give the same
bounds bit for bit; a fused kernel can do both in one pass.</li>
<li><b>Estimate:</b> CDF work {n["zcdf"]:.1f} s of the {n["zs"]:.1f} s zip of the 2 sessions to about 1.2 to 1.5 s (0.6 s
fused), and host encoding {n["zhost"]:.1f} s to about 0.05 s by encoding a chunk per native call instead of one Python call
per token: zip about 1.35x faster.</li>
<li><b>Also helps unzip:</b> the same reductions replace the verify-row bounds of speculative unzip (2.5 ms per step).</li>
<li><b>Check:</b> assert equality with the current bounds on every token (debug mode).</li>"""),
("ZN3", "Raise the throughput of the model body",
 "up to about 1.5x to 2x", "none", "the budget is part of the config fingerprint: re-test the round trip", "hours to measure, days to fix", 3, f"""
<li><b>Mechanism:</b> after the CDF ({n["zcdf"]:.1f} s), LM head ({n["zlog"]:.1f} s) and host ({n["zhost"]:.1f} s), about
{n["zbody"]:.1f} s of the zip is the model body and the engine, about 130,000 tokens/s or 16% MFU; the fine-tuning pipeline
of report 02 reaches 37% MFU forward and backward, so there is room.</li>
<li><b>Steps:</b> a larger prefill budget (<code>max_num_batched_tokens</code> 16,384 to 64k to 128k), higher memory
utilization, and speed-only zips with batch invariance off and in bf16 to price the batch-invariant kernels and FP8
quantization.</li>
<li><b>Exactness:</b> batch invariance cannot be dropped for zip alone (unzip decodes with other shapes); the timing only says
what a faster invariant kernel would be worth.</li>
<li><b>Check the profile first:</b> whether the timers synchronize the GPU (otherwise LM head time is counted under the CDF),
and whether tokenization (about 1 to 2 MB/s per core) is inside the zip time.</li>"""),
("ZN4", "Prune the vocabulary to the tokens agent logs use",
 "about 1.3x on top of ZN2", "zero or slightly positive", "a format change with today&rsquo;s requirements", "days", 4, f"""
<li><b>Mechanism:</b> keep only tokens seen in the agent-log corpus plus all byte tokens; tokenize pruned tokens into their BPE
parts; save a plain Hugging Face checkpoint with a smaller embedding and LM head, so vLLM needs no changes. The LM head is
about 26% of the FLOPs per token, and CDF work is linear in the vocabulary.</li>
<li><b>Estimate:</b> at 64k tokens both shrink 2.4x: about 1.3x on zip after ZN2, and less coder time per unzip row.</li>
<li><b>Ratio:</b> no probability mass is left on tokens that never occur, so zero or a small gain.</li>
<li><b>Measure first:</b> how many of the 151,936 tokens occur in the agent-log corpus (64k is a guess).</li>"""),
("ZN5", "Long-range deduplication before the model",
 "1.3x to 2x (a guess), zip and unzip", "probably a gain", "none: preprocessing", "about a week", 5, f"""
<li><b>Mechanism:</b> a CPU pass replaces long exact repeats (system prompts, files read again, replayed context) with
references across segments and files, so the model never codes them; today repeats beyond the 8,192-token context are coded at
full price.</li>
<li><b>Measure first (model-free):</b> the share of tokens in repeats of 64 or more tokens beyond the segment context.</li>"""),
("ZN6", "Zip ideas that do not pay",
 "&ndash;", "&ndash;", "&ndash;", "&ndash;", 6, """
<li><b>CUDA graphs:</b> launch overhead is negligible at 16,384 tokens per step.</li>
<li><b>FP8 attention or KV cache:</b> no gain for prefill at these lengths.</li>
<li><b>Shorter segments:</b> zip time is already nearly independent of segment length (-1% to -7% from 8,192 to 512).</li>"""),
("ZF1", "Distill a shallower student in-domain",
 "about 2x on the body; 2x to 2.5x with ZN2 and ZN4", "unknown: the fine-tune gain may offset the lost depth",
 "none beyond today&rsquo;s", "high; 12 to 30 node-hours of training", 1, f"""
<li><b>Mechanism:</b> for example 14 of the 28 layers, distilled on agent logs; the pilot fine-tune&rsquo;s median +25% ratio
should roughly offset the depth loss.</li>
<li><b>Unzip:</b> barely faster, since unzip is bound by host work per step, not by the forward.</li>
<li><b>Cost:</b> about 20B to 50B training tokens, 12 to 30 node-hours at the pilot&rsquo;s rate (above the 4 node-hour
threshold, so it needs approval).</li>"""),
("ZF2", "A factorized (two-level class) output head trained during the fine-tune",
 "about 1.8x", "a few percent lower, typically", "a new CDF definition, shared by zip and unzip", "high: a custom vLLM model class", 2, f"""
<li><b>Mechanism:</b> about 390 classes of about 390 tokens replace the 151,936-way softmax, removing the LM head GEMM and
nearly all CDF work (about 45% of zip) and most of unzip&rsquo;s coder work per row.</li>
<li>ZN4 gets about half of this for a tenth of the effort.</li>"""),
("ZF3", "A tokenizer fitted to logs",
 "about 1.2x, zip and unzip", "unknown", "a format change", "high: a full fine-tune to retrain embeddings", 3, f"""
<li><b>Mechanism:</b> about {n["bpt"]:.1f} bytes per token today on PairLogsLong; at about 3.8, 20% fewer tokens to code.</li>
<li>Lowest priority: it needs a full fine-tune, not LoRA.</li>"""),
    ]

def page():
    n = numbers()
    I = sorted(ideas(n), key=lambda x: x[6])  # by rank
    def table(ids, n_tab, title):
        rows = "".join(
            f'<tr><td><a href="#idea-{i[0].lower()}">{i[0]}</a></td><td>{i[1]}</td><td>{i[2]}</td><td>{i[3]}</td><td>{i[4]}</td>'
            f'<td>{i[5]}</td></tr>' for i in I if i[0] in ids)
        return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> {title} Speedup: estimated factor on '
                f'unzip wall time against the {n["u0"]:.1f} s reference (factors of different ideas roughly multiply, but are '
                'unmeasured). Ratio cost: compression ratio change against today. Exactness risk: the risk of breaking '
                'bit-identical logits between zip and unzip. Each idea links to its description below the table.</caption>'
                '<thead><tr><th>idea</th><th>what</th><th>speedup</th><th>ratio cost</th><th>exactness risk</th><th>effort</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>')
    blk = lambda ids: "".join(f'<details class=more id=idea-{i[0].lower()}><summary><b>{i[0]}. {i[1]}</b>{f" ({i[2]})" if i[2] != "&ndash;" else ""}</summary>'
                              f'<ul>{i[7]}</ul></details>\n' for i in I if i[0] in ids)
    NOFT, FT = ("N1", "N2", "N3", "N4", "N5"), ("F1", "F2")
    tab1 = table(NOFT[:4], 1, "Improvements that keep today&rsquo;s model weights, ranked by expected speedup per effort; N5 lists ideas that do not pay.")
    tab2 = table(FT, 2, "Improvements that fine-tune the model, ranked by expected speedup per effort.")
    Z = sorted(zip_ideas(n), key=lambda x: (x[0][1], x[6]))
    ZNO, ZFT = tuple(z[0] for z in Z if z[0][1] == "N"), tuple(z[0] for z in Z if z[0][1] == "F")
    def ztable(ids, n_tab, title):
        rows = "".join(f'<tr><td><a href="#idea-{i[0].lower()}">{i[0]}</a></td><td>{i[1]}</td><td>{i[2]}</td><td>{i[3]}</td>'
                       f'<td>{i[4]}</td><td>{i[5]}</td></tr>' for i in Z if i[0] in ids)
        return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> {title} Speedup: estimated factor on zip '
                f'throughput against today ({n["zip_tps"]:,.0f} tokens/s on one H100, {n["zs"]:.1f} s for the 2 sessions); factors '
                'roughly multiply but are unmeasured. Ratio cost, exactness risk and effort as in <a href="#tab-1">Table 1</a>.</caption>'
                '<thead><tr><th>idea</th><th>what</th><th>speedup</th><th>ratio cost</th><th>exactness risk</th><th>effort</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>')
    zblk = lambda ids: "".join(f'<details class=more id=idea-{i[0].lower()}><summary><b>{i[0]}. {i[1]}</b>'
                               f'{f" ({i[2]})" if i[2] != "&ndash;" else ""}</summary><ul>{i[7]}</ul></details>\n' for i in Z if i[0] in ids)
    tab3 = ztable(ZNO[:-1], 3, "Zip improvements that keep today&rsquo;s model weights, ranked by expected speedup per effort; ZN6 lists ideas that do not pay.")
    tab4 = ztable(ZFT, 4, "Zip improvements that fine-tune or distill the model, ranked by expected speedup per effort.")
    now = time.strftime("%Y-%m-%d", time.localtime())
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>01b. Faster GPU unzip and zip: ideas</title><link rel=stylesheet href="theme.css"><style>
table.ideas td,table.ideas th{{text-align:left}} table.ideas td:nth-child(2){{min-width:26ch}} details.more{{margin:.35rem 0}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01b. Faster GPU unzip and zip: ideas</h1>
<p class=box><b>Summary.</b> Speculative unzip with n-gram drafts makes GPU unzip of the first 2 PairLogsLong 1 MB sessions
{n["u0"] / n["u8"]:.2f}x faster ({n["u0"]:.1f} s to {n["u8"]:.1f} s, <a href="{R01}#sec-3-3">report 01 Sec. 3.3</a>).
Without fine-tuning, quick fixes to KV memory and padded verify rows (1.2x to 1.4x)
and cutting the fixed cost of each vLLM step (1.5x to 2.3x, up to 4x to 5x with a custom decode loop) are the main levers;
segment boundaries balanced by predicted rounds add up to 1.67x for one file. With fine-tuning, a model fine-tuned on agent
logs can spend its ratio gain on shorter segments (about 2.9x at today&rsquo;s ratio), and a draft head trained with it adds
1.2x to 1.5x. Together, about 6x to 8x at a ratio near 13 is plausible but unmeasured. For zip, using all 8 GPUs of a node gives 8x per node, exact CDF bounds from two reductions about 1.35x per GPU, and body throughput, vocabulary pruning and a distilled student more (about 3x per GPU without fine-tuning, 5x to 7x with). Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> unzip 3x to 10x faster than today at about the same ratio, and zip at fewer node-hours per TB.</li>
<li><b>Reference:</b> {QWEN} in FP8 on one H100 (vLLM 0.31.0, batch-invariant), segments of 8,192 tokens, the first 2
PairLogsLong 1 MB sessions (650,845 tokens, 81 segments): unzip {n["u0"]:.1f} s without drafts, {n["u8"]:.1f} s with
n-gram drafts of up to 8 tokens.</li>
<li><b>Method:</b> no new runs. The estimates are back-of-envelope from report 01 (<a href="{R01}#tab-1">Table 1</a>,
<a href="{R01}#tab-9">Tables 9</a>-<a href="{R01}#tab-10">10</a>) and <a href="{R02}">report 02</a>. The ideas were
reviewed and extended by a Claude Fable 5.2 agent given these numbers and the code (read-only). Each needs a measurement
before it is trusted (<a href="#sec-5">Sec. 5</a>).</li>
<li><b>Layout:</b> <a href="#sec-1">Sec. 1</a> where unzip time goes, <a href="#sec-2">Sec. 2</a> faster unzip without fine-tuning
(<a href="#tab-1">Table 1</a>), <a href="#sec-3">Sec. 3</a> faster unzip with fine-tuning (<a href="#tab-2">Table 2</a>),
each idea with an expandable description, <a href="#sec-4">Sec. 4</a> faster zip (<a href="#tab-3">Tables 3</a>-<a
href="#tab-4">4</a>), <a href="#sec-5">Sec. 5</a> next experiments.</li>
</ul>

<h2 id=sec-1>1. Where unzip time goes</h2>
<ul>
<li><b>Steps:</b> without drafts {n["st0"]:,.0f} GPU steps at {n["ms0"]:.1f} ms each; with drafts of up to 8 tokens
{n["st8"]:,.0f} steps at {n["ms8"]:.1f} ms (profiled runs). Steps fall {n["st0"] / n["st8"]:.1f}x but each costs more:
the coder&rsquo;s own work (drafter, CDF bounds of the verify rows, search, mask) grows from 1.4 to 6.8 ms.</li>
<li><b>The step is host-bound:</b> about 13.6 ms per step outside the coder in both runs, for 81 or 729 rows. The GPU
forward is a small part of it (0.6% MFU).</li>
<li><b>The slowest segment sets the step count</b> while all segments fit in memory: it needs {n["max8"]:,} rounds for
8,192 tokens, the median about 3,000. With more segments than memory holds, total rounds matter instead.</li>
<li><b>The baseline may be inflated</b> by KV preemption ({n["st0"]:,.0f} steps for segments of at most 8,192 tokens;
idea <a href="#idea-n1">N1</a>).</li>
</ul>

<h2 id=sec-2>2. Faster unzip without fine-tuning</h2>
<p>These keep {QWEN} as it is, so the compressed format and ratio stay as today (except <a href="#idea-n3">N3</a>, which
moves segment boundaries at about no ratio cost).</p>
{tab1}
{blk(NOFT)}
<h2 id=sec-3>3. Faster unzip with fine-tuning</h2>
<p>These fine-tune the model on agent logs (as the pilot of <a href="{R02}">report 02</a>, 1.8 node-hours per 2.94B tokens),
optionally with an extra head for drafting. Zip and unzip must then use the same fine-tuned weights.</p>
{tab2}
{blk(FT)}
<h2 id=sec-4>4. Faster zip</h2>
<p>Zip is one prefill per segment, all segments in one batch: {n["zip_tps"]:,.0f} tokens/s on one H100 (about 8% MFU). Of the
{n["zs"]:.1f} s zip of the 2 sessions, the CDF bounds take {n["zcdf"]:.1f} s, the LM head {n["zlog"]:.1f} s, host range
encoding {n["zhost"]:.1f} s, and the model body and engine about {n["zbody"]:.1f} s (profiled run). At scale the target is
node-hours per TB of logs, not the latency of one file: today about {8 * n["nh_tb"]:,.0f} GPU-hours per TB, or
{n["nh_tb"]:,.0f} node-hours with all 8 GPUs of a node in use (<a href="#idea-zn1">ZN1</a>). Ideas reviewed by the same Fable 5.2 agent; about 3x per GPU looks reachable without fine-tuning and 5x to 7x
with it, on top of 8x per node from using every GPU.</p>
<h3 id=sec-4-1>4.1 Without fine-tuning</h3>
{tab3}
{zblk(ZNO)}
<h3 id=sec-4-2>4.2 With fine-tuning</h3>
{tab4}
{zblk(ZFT)}
<h2 id=sec-5>5. Next experiments</h2>
<ol>
<li><b>Fine-tuned segment sweep (zip only, minutes of GPU):</b> zip PairLogsLong with the pilot fine-tuned checkpoint in FP8
at segments of 1,024, 2,048, 4,096 and 8,192 tokens. Measure the ratio per length, the target&rsquo;s top-1 agreement
(overall and in the slowest tenth of segments), and the simulated rounds per length (<code>spec_sim.py</code>); then one
round trip at 2,048 with drafts of up to 8 tokens, for exactness and ms per step with 4x the rows. If segments of 2,048
reach a ratio of 12.5 or more, idea <a href="#idea-f1">F1</a>&rsquo;s 3x to 4x is real.</li>
<li><b>Step-cost fit (no new code):</b> ms per step against requests and rows over 9, 27 and 81 segments, with and without
drafts, with py-spy on the engine core, and one run at <code>gpu_memory_utilization</code> 0.92. This sizes idea
<a href="#idea-n2">N2</a> and confirms or rules out the preemption in idea <a href="#idea-n1">N1</a>.</li>
<li><b>Zip profile (one short job):</b> zip the 2 sessions with GPU-synced timers and the reduction bounds of
<a href="#idea-zn2">ZN2</a>, asserting equality with today&rsquo;s bounds on every token; report tokenize, body, LM head, CDF,
host and engine seconds; repeat speed-only with batch invariance off, in bf16 and with a 64k prefill budget; count the distinct
tokens used (<a href="#idea-zn4">ZN4</a>). This confirms ZN2 and sizes <a href="#idea-zn3">ZN3</a> and ZN4.</li>
</ol>

<details><summary>Computational cost</summary><p>None: no jobs were run for this report. The numbers come from report 01
(its Computational cost section lists the jobs) and report 02 (the pilot fine-tune, 1.8 node-hours). The review used one
Claude Fable 5.2 agent session (read-only, no GPU).</p></details>
<details><summary>Reproducibility</summary>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write reports/01b_improvements.html with a generator ilogs/report_01b.py: ideas to make GPU unzip of the vLLM coder (ilogs/vllm_coder.py) much faster, speculative decoding or otherwise. Start from report 01 Sec. 3.3 (speculative unzip with n-gram drafts, Tables 9-10; results in data/benchmarks/results/vllm_spec, vllm_spec_profile, spec_sim) and report 01 Table 1 (ratio by segment length, results/vllm_long_1m), and report 02 (pilot LoRA fine-tune: median +25% ratio on agent-log sets). Have a strong model critique the analysis and brainstorm (mechanism, back-of-envelope speedup, ratio cost, exactness risk given that unzip logits must be bit-identical to zip's, effort), rank by speedup per effort, and propose the smallest informative next experiment. Read the numbers from the result JSONs; put a ranked table first, then one expandable details block per idea (include Medusa, MTP, EAGLE and DFlash head styles), then next experiments. Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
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
