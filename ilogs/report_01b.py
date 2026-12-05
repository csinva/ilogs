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
R01, R02 = "01_runs.html", "02_qwen_finetune_for_log_compression.html"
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


# Plan after the portability review (other GPUs and MacBooks, mostly what vLLM supports): id -> (verdict, why)
KEEP, CHG, LATER, DROP = "keep", "keep, changed", "later", "drop"
PLAN = {
    "N1": (CHG, "keep the memory flag (vLLM-native); drop FP8 KV, which changes logits per hardware"),
    "N2": (CHG, "keep skipping padded rows and a faster drafter (portable); drop the custom decode loop and GPU range decoder"),
    "N3": (KEEP, "portable: boundaries are data, the drafter is not part of the format"),
    "N4": (DROP, "needs engine surgery (tree attention, KV forking)"),
    "N5": (DROP, "&ndash;"),
    "F1": (KEEP, "top: a plain Hugging Face checkpoint plus a segment length; 2,048-token segments also suit a MacBook "
                 "(KV about 0.23 GB per segment against 0.94 GB at 8,192)"),
    "F2": (LATER, "only through vLLM&rsquo;s own <code>mtp</code> or <code>eagle</code>; could replace the propose() "
                  "patch if measured at least as fast (an 80% head alone simulates 2.57 tokens per step, the n-gram drafter 2.56)"),
    "ZN1": (KEEP, "operational, no code"),
    "ZN2": (KEEP, "portable if the sums run on the device and the final float64 scaling on the host (MPS has no float64)"),
    "ZN3": (CHG, "configuration flags only, no kernel work"),
    "ZN4": (CHG, "merged into one vocabulary revision with added tokens (<a href=\"#idea-f3\">F3</a>)"),
    "ZN5": (KEEP, "raised: model-free CPU preprocessing that speeds every platform"),
    "ZN6": (DROP, "&ndash;"),
    "ZF1": (CHG, "as modest layer pruning (<a href=\"#idea-f4\">F4</a>)"),
    "ZF2": (DROP, "needs a custom vLLM model class"),
    "ZF3": (CHG, "replaced by added tokens on the existing tokenizer (<a href=\"#idea-f3\">F3</a>), which keeps the pretrained embeddings"),
}


def new_ideas(n):
    """Ideas added by the portability review; same tuple layout as ideas()."""
    return [
("F3", "One vocabulary revision: prune unused tokens, add digit/hex pair tokens and log wrapper tokens",
 "zip 1.3x to 1.5x with F1; fewer unzip rounds on hashes and ids", "+1% to +3% (a guess)",
 "a format change; tokenization must stay deterministic", "the pilot&rsquo;s cost, 2 to 4 node-hours", 1, f"""
<li><b>Mechanism:</b> one tokenizer and checkpoint revision, trained in the same fine-tune as F1 (new embedding and LM head rows
unfrozen), so the format breaks once. Three parts: drop tokens agent logs never use (the LM head is 156M of the 600M
parameters, which matters most on a MacBook); add about 356 digit-pair and hex-pair tokens; add wrapper tokens for long
recurring strings (JSON keys, tool-call envelopes, system-prompt chunks).</li>
<li><b>Where the gain is:</b> wrapper tokens cut the token count (a guess: 10% to 20%), so zip and MacBook decoding get 1.1x to
1.25x faster, but the ratio moves only +1% to +3% because those tokens already cost almost nothing, and H100 unzip steps barely
move because the n-gram drafter already copies them. Pair tokens aim at the misses: hashes, UUIDs and timestamps are
high-entropy runs no drafter can guess, likely the slow rounds of the slowest segments, and pair tokens would halve both tokens
and rounds there at about the same ratio. This assumes Qwen splits such runs into single characters (not checked).</li>
<li><b>Determinism:</b> add them as ordinary (non-special) added tokens with normalization and stripping off, or as continued
BPE merges; either stays a plain <code>tokenizer.json</code> that vLLM loads unchanged. Define the format on Hugging Face token
ids and use the Hugging Face tokenizer on every platform (not llama.cpp&rsquo;s).</li>
<li><b>Interactions:</b> segment lengths in tokens, bytes per token and the drafter&rsquo;s statistics all shift: rerun
<code>spec_sim.py</code> on the new token stream.</li>
<li><b>Go only if</b> a CPU-only vocabulary study (<a href="#sec-6">Sec. 6</a>) shows at least 15% fewer tokens or fewer
rounds in the slowest segments.</li>"""),
("F4", "Modest layer pruning (28 to about 20 layers), then a recovery fine-tune",
 "about 1.3x on a MacBook, 1.15x H100 zip, about 1x H100 unzip", "-3% to -6% at 25% of layers (a guess)",
 "none beyond today&rsquo;s", "a full fine-tune, 10 to 30 node-hours (needs approval)", 2, """
<li><b>Mechanism:</b> drop about a quarter of the layers and recover with a full fine-tune; the result is a plain Hugging Face
config that vLLM loads and that converts to MLX or GGUF.</li>
<li><b>Ratio:</b> a guessed loss of 3% to 6% at 25% of the layers (10% to 15% at half), against the fine-tune&rsquo;s median +25%.</li>
<li><b>Speed:</b> roughly linear in depth where the forward dominates (a MacBook); little for H100 unzip, which is bound by host
work per step.</li>
<li><b>Skip</b> head and width pruning: more work for less.</li>"""),
("P1", "Declare platform classes in the format; golden-file tests; a transcode tool",
 "&ndash;", "none", "makes today&rsquo;s implicit rule explicit", "days", 3, """
<li><b>Why:</b> decoding needs bit-identical logits, and vLLM gives that only on the same vLLM version and GPU type (the config
fingerprint already pins them). Files are therefore tied to a platform class, an archival risk even without MacBooks.</li>
<li><b>What:</b> a platform class in the header (for example <code>vllm-0.31/H100/FP8</code>, later
<code>mac-replay/&lt;backend&gt;</code>); a pinned environment image per class; a golden-file round-trip test on every vLLM
upgrade and on any other GPU type available, to learn how wide a class really is; a transcode tool (unzip on one class,
zip again on another).</li>"""),
("P2", "A MacBook &ldquo;replay&rdquo; profile",
 "unknown (no MacBook measurements)", "none", "needs only run-to-run determinism", "a prototype: days", 4, """
<li><b>Mechanism:</b> no MacBook backend (MLX, llama.cpp, PyTorch MPS) guarantees that prefill and step-by-step decoding give the
same logits. So zip runs exactly the forward calls unzip will run (same shapes, same order): that needs only run-to-run
determinism, not batch-invariant kernels. Zip becomes as slow as unzip, which is acceptable at laptop scale.</li>
<li><b>First:</b> a small prototype to measure tokens per second and run-to-run determinism on one MacBook.</li>"""),
("T1", "Training choices for compression",
 "&ndash;", "&ndash;", "&ndash;", "&ndash;", 5, """
<li><b>Train on the deployed segment length</b> (2,048, not the pilot&rsquo;s 8,192) or a mix, so the cold start of each segment
is trained for: keep, free.</li>
<li><b>Measure ratio at two training-set sizes:</b> the pilot used 2.94B of the 140B corpus tokens; check before anything fancier.</li>
<li><b>A loss weighted toward costly tokens:</b> drop. The code length is the cross-entropy; reweighting optimizes something else.</li>
<li><b>Longer context:</b> drop. About +11% ratio per doubling, but it doubles unzip latency and MacBook memory.</li>"""),
    ]


DETERMINISM = [
    ("Same platform class (today, made explicit by <a href=\"#idea-p1\">P1</a>)", "none in speed or ratio",
     "files tied to a vLLM version and GPU type", "<b>recommended now</b>"),
    ("Coarse probability quantization with a safety margin", "ratio loss plus side information",
     "unsound: no worst-case bound on logit drift across backends, and one flipped boundary corrupts the rest of a segment", "no"),
    ("A CPU reference model (as SmolLM2 on CPU, report 01)", "about 1000x slower", "sound but too slow", "no"),
    ("An integer-exact model: integer weights and activations with every accumulator below 2<sup>24</sup>, so fp32 matmuls are "
     "exact on any IEEE backend; lookup tables for nonlinearities and for the CDF&rsquo;s exp",
     "custom model code, a quantization-aware fine-tune, a guessed 5% to 15% lower ratio, slower zip",
     "the only sound cross-device route, but outside vLLM", "only if cross-device unzip becomes a requirement"),
]

V2 = os.path.join(ROOT, "data/benchmarks/results/v2_profile")
V2_WHAT = {"base": "v1 coder, drafts of up to 8 tokens (reference of its job)", "zn2": "ZN2: block-sum bounds (zip and unzip)",
           "host": "N2: batched range-decoder calls", "sparse": "N2: force one logit per row", "cdraft": "N1/N2: drafter in C",
           "skippad": "N1: drafter in C, skip padded rows", "plainbase": "no drafts (reference for the row below)",
           "plainall": "no drafts, ZN2 + batched calls + one-logit forcing", "all": "all of the above (no N3)",
           "allN3": "all + N3 (25% more segments, equal simulated rounds)", "allCG": "all + CUDA graphs up to 2,304 rows",
           "allN3CG": "all + N3 + CUDA graphs up to 2,304 rows"}


def v2_rows():
    """{job letter: [(tag, {part: result})]} of results/v2_profile/*_<letter><i><name>__*.json (first 2 inputs, seg 8192)."""
    import glob, re
    out = {}
    for f in sorted(glob.glob(os.path.join(V2, "*first2__seg8192*_[ABC][0-9]*__*.json"))):
        m = re.search(r"_([ABC])(\d)([A-Za-z0-9]+)__", os.path.basename(f))
        r = json.load(open(f))
        out.setdefault(m.group(1), {}).setdefault((int(m.group(2)), m.group(3)), {})[r["part"]] = r
    return {j: sorted(v.items()) for j, v in out.items()}


def v2_section(n_tab):
    """Sec. 7: each v2 change against the reference run of its own job."""
    R = v2_rows()
    if not R:
        return ""
    def gm(xs):
        import math
        return math.exp(sum(map(math.log, xs)) / len(xs))
    def cell(new, ref, smaller=True, nd=0):
        x = 100 * (new / ref - 1)
        if abs(x) < 0.5 * 10 ** -nd:
            return '<td class=sub>0%</td>'
        good = x < 0 if smaller else x > 0
        return f'<td class="dd {"pos" if good else "neg"}">{x:+.{nd}f}%</td>'
    parts = ("enwik8", "pairlogs")
    body = []
    jobs = []
    for j, rows in sorted(R.items()):
        jobs.append(str(next(iter(rows[0][1].values())).get("slurm_job")))
        body.append(f'<tr class=sep><td colspan=9>Job {j} (slurm {jobs[-1]})</td></tr>')
        base = {}
        for (i, name), d in rows:
            ref_name = "plainbase" if name == "plainall" else ("base" if name != "plainbase" else None)
            if name in ("base", "plainbase"):
                base[name] = d
            cells = []
            for p in parts:
                r = d.get(p)
                if r is None:
                    cells += ["<td class=sub>running</td>"] * 4; continue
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
    return (f'<h2 id=sec-7>7. ilogs v2 results</h2>'
            f'<p>Each change of the plan (<a href="#sec-5-1">Sec. 5.1</a>: <a href="#idea-n1">N1</a>, <a href="#idea-n2">N2</a>, '
            f'<a href="#idea-n3">N3</a> and <a href="#idea-zn2">ZN2</a>; not <a href="#idea-zn1">ZN1</a>) was implemented as a '
            'switch of <code>ilogs.vllm_coder.VllmCoder</code> and timed on the first 2 inputs of each 1 MB part at 8,192-token '
            'segments, against a reference run in the same job. Every change except N3 writes the same bytes; all round trips are checked.</p>'
            f'<table id=tab-{n_tab} class=cmp><caption><b>Table {n_tab}.</b> ilogs v2 changes, one H100 (vLLM 0.31.0, batch-invariant, '
            'Qwen3-0.6B-Base in FP8, <code>gpu_memory_utilization</code> 0.92, minified JSON): ratio (original / compressed bytes, '
            'geometric mean), zip and unzip wall time of the 2-input batch, and unzip MFU (2 &times; 0.6B FLOPs per token against '
            '989 TFLOP/s). Shaded rows: the reference of each job, absolute values; other rows: change against it (blue: higher '
            f'ratio or faster). Jobs {", ".join(jobs)}.</caption>{head}<tbody>{"".join(body)}</tbody></table>' +
            '<p><b>Full benchmark</b> (all 8 enwik8 slices and 6 PairLogsLong sessions at 1 MB, segments of 512 to 8,192 tokens; '
            f'<a href="{R01}#tab-1">report 01 Table 1</a>, ilogs-gpu-v2 block): every v2 run round-trips and, with N3 off, writes '
            'byte-identical files to v1 (sha256). Against v1 in the same job, v2 without drafts zips 1.06x to 1.10x and unzips 1.03x '
            'to 1.08x faster at every length. With drafts, unzip is 1.59x (8,192) and 1.27x (4,096) faster on PairLogsLong, but slower '
            'with a thousand or more segments and on enwik8 (0.42x to 0.97x), so v2 turns speculation on per run. N3 raises PairLogsLong '
            'at 8,192 to 1.91x for a 1.7% lower ratio, but its zip-time simulation slows zip at short segments (0.44x at 512), so it '
            'suits long segments only. The ZN2 estimate of 1.35x faster zip was too high: zip gains 5% to 10%.</p>')


def page():
    n = numbers()
    I = sorted(ideas(n), key=lambda x: x[6])  # by rank
    def gtable(items, ids, n_tab, title, metric):
        rows = "".join(f'<tr><td><a href="#idea-{i[0].lower()}">{i[0]}</a></td><td>{i[1]}</td><td>{i[2]}</td><td>{i[3]}</td>'
                       f'<td>{i[4]}</td><td>{i[5]}</td><td>{PLAN[i[0]][0] if i[0] in PLAN else "new"}</td></tr>'
                       for i in items if i[0] in ids)
        return (f'<table id=tab-{n_tab} class="cmp ideas"><caption><b>Table {n_tab}.</b> {title} {metric} Ratio cost: compression '
                'ratio change against today. Exactness risk: the risk of breaking bit-identical logits between zip and unzip. Plan: '
                'the verdict after the portability review of <a href="#sec-5">Sec. 5</a> (keep, keep changed, later, drop; the reason '
                'is in each description). Each idea links to its description below the table.</caption>'
                '<thead><tr><th>idea</th><th>what</th><th>speedup</th><th>ratio cost</th><th>exactness risk</th><th>effort</th>'
                f'<th>plan</th></tr></thead><tbody>{rows}</tbody></table>')
    def gblk(items, ids):
        out = []
        for i in items:
            if i[0] not in ids:
                continue
            pl = PLAN.get(i[0])
            tag = f' <span class=sub>[{pl[0]}]</span>' if pl else ""
            pli = f'<li><b>Plan ({pl[0]}):</b> {pl[1]}.</li>' if pl and pl[1] != "&ndash;" else ""
            out.append(f'<details class=more id=idea-{i[0].lower()}><summary><b>{i[0]}. {i[1]}</b>'
                       f'{f" ({i[2]})" if i[2] != "&ndash;" else ""}{tag}</summary><ul>{pli}{i[7]}</ul></details>\n')
        return "".join(out)
    UM = (f'Speedup: estimated factor on unzip wall time against the {n["u0"]:.1f} s reference (factors of different ideas '
          'roughly multiply, but are unmeasured).')
    NOFT, FT = ("N1", "N2", "N3", "N4", "N5"), ("F1", "F2")
    tab1 = gtable(I, NOFT[:4], 1, "Unzip improvements that keep today&rsquo;s model weights, ranked by expected speedup per effort; N5 lists ideas that do not pay.", UM)
    tab2 = gtable(I, FT, 2, "Unzip improvements that fine-tune the model, ranked by expected speedup per effort.", UM)
    blk = lambda ids: gblk(I, ids)
    Z = sorted(zip_ideas(n), key=lambda x: (x[0][1], x[6]))
    ZNO, ZFT = tuple(z[0] for z in Z if z[0][1] == "N"), tuple(z[0] for z in Z if z[0][1] == "F")
    ZM = (f'Speedup: estimated factor on zip throughput against today ({n["zip_tps"]:,.0f} tokens/s on one H100, {n["zs"]:.1f} s '
          'for the 2 sessions); factors roughly multiply but are unmeasured.')
    tab3 = gtable(Z, ZNO[:-1], 3, "Zip improvements that keep today&rsquo;s model weights, ranked by expected speedup per effort; ZN6 lists ideas that do not pay.", ZM)
    tab4 = gtable(Z, ZFT, 4, "Zip improvements that fine-tune or distill the model, ranked by expected speedup per effort.", ZM)
    zblk = lambda ids: gblk(Z, ids)
    NW = new_ideas(n)
    NWI = tuple(x[0] for x in NW)
    tab5 = gtable(NW, NWI[:-1], 5, "Ideas added by the portability review, in plan order; T1 lists training choices.",
                  "Speedup: estimated, against today on the platform named.")
    nblk = gblk(NW, NWI)
    det = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in DETERMINISM)
    tab6 = ('<table id=tab-6 class="cmp ideas"><caption><b>Table 6.</b> Ways to make a file zipped on one platform decodable on '
            'another (zip and unzip must compute bit-identical logits): cost, assessment and recommendation.</caption>'
            '<thead><tr><th>option</th><th>cost</th><th>assessment</th><th>use</th></tr></thead><tbody>' + det + '</tbody></table>')
    now = time.strftime("%Y-%m-%d", time.localtime())
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>01b. Faster unzip and zip: ideas and plan</title><link rel=stylesheet href="theme.css"><style>
table.ideas td,table.ideas th{{text-align:left}} table.ideas td:nth-child(2){{min-width:26ch}} details.more{{margin:.35rem 0}} table.ideas td{{white-space:normal}} #tab-6 td:first-child{{max-width:52ch}}</style></head><body>
<nav class=topnav><a href="index.html">&larr; All reports</a></nav>
<h1>01b. Faster unzip and zip: ideas and plan</h1>
<p class=box><b>Summary.</b> Speculative unzip with n-gram drafts makes GPU unzip of the first 2 PairLogsLong 1 MB sessions
{n["u0"] / n["u8"]:.2f}x faster ({n["u0"]:.1f} s to {n["u8"]:.1f} s, <a href="{R01}#sec-3-3">report 01 Sec. 3.3</a>). The plan
below favours changes that work on other GPUs and MacBooks and stay within what vLLM supports (<a href="#sec-5">Sec. 5</a>):
1) one fine-tuned checkpoint with a revised vocabulary, deployed with 2,048-token segments (unzip about 3x at today&rsquo;s
ratio if the pilot&rsquo;s +25% ratio gain holds, zip 1.3x to 1.5x); 2) portable coder fixes (exact CDF bounds from two sums,
batched encoding, skipping padded rows; zip about 1.35x); 3) platform classes declared in the format, golden-file tests and a
MacBook prototype; 4) model-free format work (segments balanced by predicted rounds, deduplication of long repeats); 5) modest
layer pruning and vLLM&rsquo;s own MTP drafting, each only if measured. Custom kernels, a custom decode loop, FP8 KV and a
factorized head are dropped. Bit-identical decoding across devices is only possible with an integer-exact model outside
vLLM, so files stay tied to a platform class for now. <b>Measured since (<a href="#sec-7">Sec. 7</a>):</b> ilogs-gpu-v2 combines
N1, N2, N3 and ZN2 and writes v1&rsquo;s bytes; on the full 1 MB benchmark it zips 1.03x to 1.10x and unzips 1.03x to 1.08x faster
than v1 at every segment length, and 1.27x to 1.59x on PairLogsLong at 4,096 and 8,192 tokens with drafts (1.42x to 1.91x with N3,
for a 1.7% to 2.6% lower ratio); ZN2 gave 5% to 10% faster zip, not 1.35x. The other speedups above are estimates. Generated {now} ET.</p>
<ul class=lead>
<li><b>Goal:</b> unzip 3x to 10x faster than today at about the same ratio, and zip at fewer node-hours per TB, with changes that also work on other GPUs and MacBooks and stay within what vLLM supports.</li>
<li><b>Reference:</b> {QWEN} in FP8 on one H100 (vLLM 0.31.0, batch-invariant), segments of 8,192 tokens, the first 2
PairLogsLong 1 MB sessions (650,845 tokens, 81 segments): unzip {n["u0"]:.1f} s without drafts, {n["u8"]:.1f} s with
n-gram drafts of up to 8 tokens.</li>
<li><b>Method:</b> no new runs. The estimates are back-of-envelope from report 01 (<a href="{R01}#tab-1">Table 1</a>,
<a href="{R01}#tab-9">Tables 9</a>-<a href="{R01}#tab-10">10</a>) and <a href="{R02}">report 02</a>. The ideas were
reviewed and extended by a Claude Fable 5.2 agent given these numbers and the code (read-only). Each needs a measurement
before it is trusted (<a href="#sec-6">Sec. 6</a>).</li>
<li><b>Layout:</b> <a href="#sec-1">Sec. 1</a> where unzip time goes, <a href="#sec-2">Sec. 2</a> faster unzip without fine-tuning
(<a href="#tab-1">Table 1</a>), <a href="#sec-3">Sec. 3</a> faster unzip with fine-tuning (<a href="#tab-2">Table 2</a>),
each idea with an expandable description, <a href="#sec-4">Sec. 4</a> faster zip (<a href="#tab-3">Tables 3</a>-<a
href="#tab-4">4</a>), <a href="#sec-5">Sec. 5</a> portability and the updated plan (<a href="#tab-5">Tables 5</a>-<a href="#tab-6">6</a>),
<a href="#sec-6">Sec. 6</a> next experiments.</li>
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
<h2 id=sec-5>5. Portability and the updated plan</h2>
<p>Constraints: tune for the H100 a little, not much, since ilogs should run on other GPUs and on MacBooks (Apple silicon, no
CUDA; vLLM there is CPU-only or experimental), and stay mostly within what vLLM supports (no custom kernels, model classes or
deep patches). The same Fable 5.2 agent re-reviewed every idea against these; its verdicts are the plan column of
<a href="#tab-1">Tables 1</a>-<a href="#tab-4">4</a>, and the ideas it added are in <a href="#tab-5">Table 5</a>. The two
constraints conflict in one place: vLLM cannot give decoding across devices, and nothing that can is vLLM-native
(<a href="#tab-6">Table 6</a>).</p>
{tab5}
{nblk}
{tab6}
<h3 id=sec-5-1>5.1 Updated plan</h3>
<ol>
<li><b>One new checkpoint, one format revision:</b> a pruned vocabulary plus pair and wrapper tokens
(<a href="#idea-f3">F3</a>), fine-tuned on 2,048-token units (<a href="#idea-t1">T1</a>), deployed with 2,048-token segments
(<a href="#idea-f1">F1</a>): unzip about 3x at today&rsquo;s ratio, zip 1.3x to 1.5x.</li>
<li><b>Portable coder fixes:</b> exact CDF bounds from two sums (<a href="#idea-zn2">ZN2</a>), batched encoding, skipping
padded verify rows (<a href="#idea-n2">N2</a>): hours, zip about 1.35x.</li>
<li><b>Platform classes, golden-file tests and a MacBook replay prototype</b> (<a href="#idea-p1">P1</a>,
<a href="#idea-p2">P2</a>).</li>
<li><b>Model-free format work:</b> segments balanced by predicted rounds (<a href="#idea-n3">N3</a>) and deduplication of long
repeats (<a href="#idea-zn5">ZN5</a>).</li>
<li><b>Layer pruning to about 20 layers (<a href="#idea-f4">F4</a>), then vLLM&rsquo;s own MTP drafting
(<a href="#idea-f2">F2</a>),</b> each only if measured.</li>
</ol>
<h2 id=sec-6>6. Next experiments</h2>
<ol>
<li><b>Fine-tuned segment sweep (zip only, minutes of GPU):</b> zip PairLogsLong with the pilot fine-tuned checkpoint in FP8
at segments of 1,024, 2,048, 4,096 and 8,192 tokens. Measure the ratio per length, the target&rsquo;s top-1 agreement
(overall and in the slowest tenth of segments), and the simulated rounds per length (<code>spec_sim.py</code>); then one
round trip at 2,048 with drafts of up to 8 tokens, for exactness and ms per step with 4x the rows. If segments of 2,048
reach a ratio of 12.5 or more, idea <a href="#idea-f1">F1</a>&rsquo;s 3x to 4x is real.</li>
<li><b>Vocabulary study (CPU only, before the next fine-tune):</b> distinct Qwen tokens used in the agent-log corpus; token
count reduction from 256, 1,000 and 4,000 added tokens; the share of digit and hex runs in the slowest segments; and
<code>spec_sim.py</code> rounds on the re-tokenized stream. Add tokens (<a href="#idea-f3">F3</a>) only if they cut tokens by 15%
or more, or cut the slowest segments&rsquo; rounds.</li>
<li><b>Step-cost fit (no new code):</b> ms per step against requests and rows over 9, 27 and 81 segments, with and without
drafts, with py-spy on the engine core, and one run at <code>gpu_memory_utilization</code> 0.92. This sizes idea
<a href="#idea-n2">N2</a> and confirms or rules out the preemption in idea <a href="#idea-n1">N1</a>.</li>
<li><b>Zip profile (one short job):</b> zip the 2 sessions with GPU-synced timers and the reduction bounds of
<a href="#idea-zn2">ZN2</a>, asserting equality with today&rsquo;s bounds on every token; report tokenize, body, LM head, CDF,
host and engine seconds; repeat speed-only with batch invariance off, in bf16 and with a 64k prefill budget; count the distinct
tokens used (<a href="#idea-zn4">ZN4</a>). This confirms ZN2 and sizes <a href="#idea-zn3">ZN3</a> and ZN4.</li>
</ol>

{v2_section(7)}
<details><summary>Computational cost</summary><p>Sec. 7 (one H100 each, P4): per-change timings 2656096 and
2656102-2656106 (2 to 26 min, 1.6 GPU-hours) and the full benchmark 2656146-2656150 and 2656180-2656184 (17 to 48 min, 4.7
GPU-hours; the first five ran out of memory in the speculative variants), about 6.3 GPU-hours, 0.8 node-hours; unzip at 0.5% to
2.1% MFU, zip at 8% to 9%. Two Claude Fable 5.2 agent sessions designed and audited the changes (CPU only). Sections 1 to 6: none:
no jobs were run for them. The numbers come from report 01
(its Computational cost section lists the jobs) and report 02 (the pilot fine-tune, 1.8 node-hours). The review used one
Claude Fable 5.2 agent session (read-only, no GPU).</p></details>
<details><summary>Reproducibility</summary>
<pre class=prompt style="white-space:pre-wrap">In /data/chandan.singh/misc/ilogs, write reports/01b_improvements.html with a generator ilogs/report_01b.py: ideas to make GPU unzip of the vLLM coder (ilogs/vllm_coder.py) much faster, speculative decoding or otherwise. Start from report 01 Sec. 3.3 (speculative unzip with n-gram drafts, Tables 9-10; results in data/benchmarks/results/vllm_spec, vllm_spec_profile, spec_sim) and report 01 Table 1 (ratio by segment length, results/vllm_long_1m), and report 02 (pilot LoRA fine-tune: median +25% ratio on agent-log sets). Have a strong model critique the analysis and brainstorm (mechanism, back-of-envelope speedup, ratio cost, exactness risk given that unzip logits must be bit-identical to zip's, effort), rank by speedup per effort, and propose the smallest informative next experiment. Read the numbers from the result JSONs; put a ranked table first, then one expandable details block per idea (include Medusa, MTP, EAGLE and DFlash head styles), then a portability review (other GPUs and MacBooks, vLLM-native only: a verdict per idea, new ideas such as a vocabulary revision with added tokens, layer pruning, platform classes and a MacBook replay profile, and the options for decoding across devices), an updated plan, then next experiments. Follow AGENTS.md report rules, then run reports/make_index.py.</pre></details>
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
