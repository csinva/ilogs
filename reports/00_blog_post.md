<!--
Source text of the blog post (reports/00_blog_post.html). Edit freely, then rebuild:
    .venv/bin/python -m ilogs.report_00            (add --watch to rebuild on every save)

Syntax, on top of ordinary markdown (raw HTML is allowed too):
  # Title                        the first line; the byline goes under it
  text before the first "##"     the abstract box: first paragraph = summary box, then bullets, Fig. 1
  ## Heading {#id}               section with a link target, e.g. "## 4. Conclusion {#sec-4}"
  {{name}}  {{name:.1f}}         a number from the benchmark data (Python format spec after ":"), e.g.
                                 {{ratio:.1f}}; any Python expression over these names also works
  ::: details Summary            a collapsed section, closed by ":::"  (::: details.fail for a failed experiment)
  ::: figure fig-2 toggle        a figure: the graphic named after the id, then the caption; the first
                                 paragraph is the bold caption line, later paragraphs the grey sub line
  ::: table tab-1 name           a table: same, the paragraph becomes its caption (no tables at the moment)
  Numbering is automatic: figures and tables are numbered in order of appearance (Fig. A1, A2, ... and Table A1, ... inside
  ::: details blocks); captions and links like [Fig. 2](#fig-2) get the right number on every build.
Graphics: hero (Fig. 1), toggle (Fig. 2, the tabbed chart), flow (the coding diagram, Fig. A1), ablation (unzip ablations, unused). ablate (Fig. 3, ablations).
Numbers: version, ratio, ratio_gain, speedup, best_neural_ratio, fastest_neural_days, best_lm_ratio, best_lm_h, fast_lm_ratio,
  fast_lm_h, fast_lm_name, finezip[chunk], gptzipb[model], round_trip_min,
  zip_time, unzip_time, zip_vs_v1, unzip_vs_v1, small_zip_s, small_unzip_s, pairlogs_ratio, enwik8_ratio,
  zstd_space_pct, segment_k, n_steps; base[kind] = (ratio, zip h, unzip h, agent-log ratio) for cmix, nncp, ts_zip, trace, nacrith, statesmix, lstmcompress.
  Fig. 2 caption paragraphs starting "{view k1 k2}" show only while one of those views is selected.
-->

# Way faster lossless text compression with LLMs

We co-designed a language model and a compression engine for inference-only, lossless text compression.
When a phrase repeats, the engine predicts what follows and our integer GPU kernels score several predicted tokens in one pass.

- On coding-agent logs and Wikipedia, ilogs achieves a **~{{ratio_gain:g}}% higher compression ratio** than the best
  [gptzip] or [tufazip v2][tufazip] configuration we tested.
- For zip + unzip, it’s an estimated **~{{speedup:,.0f}}× faster** than the fastest of those configurations.
- Works seamlessly across devices (tested across Linux-mac).

::: figure fig-1 hero
**Fig. 1.** Compression ratio versus zip + unzip time per GB.

Higher points mean smaller archives. Farther left means faster on the log time scale.
Each line varies one setting: for ilogs-v1, the segment length (2K to 16K events for our main model, lower, and
8K to 32K for a model whose attention looks further back, upper, joined into one line); for ilogs-v0.5, the segment
length (512 to 8,192 tokens); for gptzip, the model (GPT-2, SmolLM2-135M, Qwen3-0.6B-Base), once with its one-token loop and once with its batched mode
(labelled "batched"); for FineZip, the chunk length (128, 512 and 2,048 tokens); for Yan et al., its fast and paper settings and a 7B model.
Longer segments give the model more context and cost time. All other compressors are single settings; a hollow marker
marks an estimated time (LMIC's unzip).
Times are estimates for one H100 GPU for the language models (ilogs also had 8 CPU cores) or 4 CPU cores for the classical compressors;
cmix, ts_zip, StateSMix and lstm-compress ran on CPUs, as 8 to 64 single-thread processes at once.
:::

## 1. Introduction {#sec-1}

We’re about to be swamped with agent logs. The [agent logs OpenAI reported](https://x.com/sama/status/2103567198690349362)
in its review of the Hugging Face incident and other events were ~10,000x the size of [all Wikipedia text](https://huggingface.co/datasets/wikimedia/wikipedia).
When an agent breaks a build, its trace records the commands it ran, the code it changed, and the tests it skipped.
Finding the same mistake across thousands of sessions starts with being able to afford to keep them.

The [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html) and the
[Hutter Prize](https://www.hutter1.net/prize/) score a single gigabyte of Wikipedia and count any model
weights shipped with the decoder. That rewards designs like [tufazip v2][tufazip], which learns as it
compresses. It reaches ~9.5× on that Wikipedia file and ~7× on our coding sessions. For a growing log collection,
we can install a pretrained model once and share it across archives. Our ratios count only the archive bytes.

Paths, commands, and error messages repeat. A language model can predict them well enough to store them in very
few bits. Reading them back is harder. Our decoder uses repeated phrases to recover several tokens per GPU pass.
On our benchmark, ilogs reaches {{ratio:.1f}}× compression in an estimated {{round_trip_min:.0f}} minutes per GB for zip + unzip.
Among the language model baselines in [Fig. 1](#fig-1), the best ratio is {{best_lm_ratio:.1f}}×, at about
{{best_lm_h/24:.0f}} days per GB for zip + unzip, and the fastest round trip takes about {{fast_lm_h:.0f}} hours, at {{fast_lm_ratio:.1f}}× ({{fast_lm_name}}).

## 2. Results {#sec-2}

We evaluate on agent logs and Wikipedia: six long coding sessions from
[PairLogs](https://huggingface.co/datasets/zanwenfu/PairLogs) (two each from OpenCode, Claude Code and Codex) and eight
slices of the [enwik8 Wikipedia corpus](https://mattmahoney.net/dc/textdata.html), about 1 MB each. We report the
compression ratio, the size of the input divided by the size of the archive: higher is better, and at 10× the archive
takes a tenth of the space. We compare ilogs with
classical compressors and with 17 neural compressors: [cmix], [gptzip], [FineZip], [Nacrith], [tufazip v2][tufazip],
[NNCP], [ts_zip], [TRACE], [StateSMix], [lstm-compress], [LLMZip], [llama-zip], [AlphaZip], [Hybrid-LLM], [LMIC] and the
methods of [Adams et al.][Adams] and [Yan et al.][Yan]. gptzip is a minimal implementation that pairs a pretrained
language model with an arithmetic coder, one model pass per token. FineZip codes each token's rank under the model and
compresses the ranks with bzip2. Nacrith mixes a small language model (SmolLM2-135M) with simple online predictors
before arithmetic coding. tufazip v2 was built for the 1 GB Wikipedia file of
the Large Text Compression Benchmark and trains its model as it compresses, as do NNCP (a transformer), TRACE (a
single transformer layer), StateSMix (a small Mamba model mixed with n-gram counts) and lstm-compress (cmix's LSTM). ts_zip runs a small pretrained RWKV model. cmix mixes thousands of models, including an LSTM
trained as it reads, bit by bit on the CPU. LLMZip, llama-zip, AlphaZip and Hybrid-LLM code text with pretrained models of
1.5B to 35B parameters, LMIC with a small byte model, and Adams et al. and Yan et al. speed up such coding with batching.
Only llama-zip, which runs a 35B model, reaches a higher ratio than ilogs ({{base['llamazip'][0]:.1f}}×), at about
{{base['llamazip'][1]/24:.0f}} days per GB each way. Times are estimates
per GB on one H100 GPU, or on 4 CPU cores for the classical compressors.
[Fig. 2](#fig-2) is interactive: the buttons below it switch between nine views of the results, and hovering over a
line, point or label highlights that compressor.

::: figure fig-2 toggle
**Fig. 2.** Compression ratio against estimated time for every compressor; the buttons below the plot switch between views.

{view total} Zip + unzip time per GB, on one H100 GPU for the language models (ilogs also had 8 CPU cores) and on 4 CPU
cores for the classical compressors; cmix, ts_zip, StateSMix and lstm-compress ran on CPUs, as 8 to 64 single-thread processes. Compression ratio on the Wikipedia and agent log mix (1/4 and 3/4).

{view zip} Zip time per GB, on one H100 GPU for the language models (ilogs also had 8 CPU cores) and on 4 CPU cores for
the classical compressors; cmix, ts_zip, StateSMix and lstm-compress ran on CPUs, as 8 to 64 single-thread processes. Compression ratio on the Wikipedia and agent log mix (1/4 and 3/4).

{view unzip} Unzip time per GB, on one H100 GPU for the language models (ilogs also had 8 CPU cores) and on 4 CPU cores
for the classical compressors; cmix, ts_zip, StateSMix and lstm-compress ran on CPUs, as 8 to 64 single-thread processes. Compression ratio on the Wikipedia and agent log mix (1/4 and 3/4).

{view maczip macunzip} Zip or unzip time per GB on an Apple M5 Max laptop with 48 GB. ilogs reads and writes the same
archives as on the H100; ilogs-v0.5 runs its recipe in PyTorch on the Mac's GPU; tufazip cannot run there, and FineZip,
and the other baselines have no Mac runs.

{view mb10} Zip + unzip time for one 10 MB archive. ilogs-v1 from small runs and 64 MB runs, counting one model load;
ilogs-v0.5 as its model load plus its batch time at 10 MB; the other compressors as their time per GB divided by 100.

{view wiki} Compression ratio and zip + unzip time per GB on Wikipedia alone (enwik8).

{view logs} Compression ratio and zip + unzip time per GB on the agent logs alone: OpenCode, Claude Code and Codex
sessions.

{view loghub} Compression ratio and zip + unzip time per GB on [Loghub](https://arxiv.org/abs/2008.06448), system logs
from 14 systems. About 10 of them are absent from our training data; HDFS, OpenSSH, Linux and Apache partly
appear in an agent-trace source in training (4% to 12% of their 32-token windows). We use 384 KB from each system for the ratio and 64 MB in all for the time. ilogs-v0.5,
gptzip, FineZip, Nacrith and tufazip v2 were not run on it, and LLMZip, llama-zip and AlphaZip only on 2 systems; ratios are pooled over the 14 systems. The log compressors (brown) are their
published code, timed on one CPU stream and divided over 8 logical CPUs as for the classical compressors; LogReducer,
LogShrink (after lossless fixes to bugs in their code) and LogLite restore every file exactly; Denum does not. Logzip is
left out because its code has no decompressor.

Higher points mean smaller archives; farther left means faster, on a log scale. Each line varies one setting: for
ilogs-v1, the segment length (2K to 16K events for our main model, lower, and 8K to 32K for a model whose attention looks
further back, upper, joined into one line); for ilogs-v0.5, the segment length (512 to 8,192 tokens); for gptzip, the
model (GPT-2, SmolLM2-135M, Qwen3-0.6B-Base), with its one-token loop and its batched mode (labelled "batched"); for FineZip, the
chunk length (128, 512 and 2,048 tokens); for Yan et al., its fast and paper settings and a 7B model. Longer segments
give the model more context and cost time. All other compressors are single settings; a hollow marker marks an
estimated time (LMIC's unzip).
:::

**Speed & ratio.** Per GB on one H100, ilogs sits about three orders of magnitude to the left of the other language
model compressors, at a higher ratio. Most classical compressors are faster still but store two to three times as many
bytes; paq8px comes closest in ratio and takes more than a day per GB. For ilogs, zip ({{zip_time}}) and unzip ({{unzip_time}}) now take about the same time. Zip scores a whole segment
in one pass while unzip must recover tokens in order, and speculative drafts and our engine closed most of that gap.
Classical compressors lean the other way: zstd spends {{zstd_zip}} per GB choosing matches and unpacks in under a second.

**Logs versus prose.** The gain depends on the text. On agent logs, ilogs reaches {{ilogs_logs:.1f}}×, against
{{gptzip_logs:.1f}}× for gptzip with Qwen3-0.6B-Base and {{zstd_logs:.1f}}× for zstd. Logs repeat paths, commands and tool
output, and both the fine-tuned model and the copy references exploit that. On Wikipedia, ilogs reaches {{ilogs_wiki:.1f}}×,
below gptzip ({{gptzip_wiki:.1f}}×) and our early vLLM version ({{v05_wiki:.1f}}×), which both run the full 28-layer model:
our smaller model gives up some ratio on prose for speed. The long-window model narrows the gap ({{long_wiki:.1f}}× on
Wikipedia, {{long_logs:.1f}}× on logs) at {{long_total}} per GB for zip + unzip.

**Laptops & small archives.** Because the model runs in integer arithmetic, a laptop reads the same archives. On an
M5 Max, ilogs takes about {{mac_zip}} to zip a GB and {{mac_unzip}} to unzip it, about {{mac_slower:.0f}}× slower than the
H100 to unzip but faster than paq8px on the same laptop ({{mac_paq_zip}} to zip). Small archives cost more per byte: one 10 MB
archive takes {{mb10_total:.0f}} seconds on the H100, about {{mb10_fixed:.0f}} of them fixed costs such as loading the
model and running too few streams to fill the GPU. ilogs works best on archives of hundreds of MB or more.

**When is it worth it?** Take ${{gpu_hour:.0f}} per H100-hour, a typical on-demand rate at specialist clouds, and
${{storage_gb_month:.3f}} per GB-month, the price of Amazon S3 Standard. Zipping a GB with ilogs then costs about
${{zip_cost:.2f}} of GPU time and unzipping it ${{unzip_cost:.2f}}. Stored raw, the GB costs ${{raw_year:.2f}} a year; as an
ilogs archive, ${{ilogs_year:.3f}}. Against raw storage, ilogs repays its zip time in about {{payback_raw:.0f}} years. zstd,
however, already shrinks the GB to {{zstd_mb:.0f}} MB (ilogs: {{ilogs_mb:.0f}} MB) for almost no compute, and the extra
saving over zstd is ${{save_zstd:.2f}} a year, a payback of about {{payback_zstd:.0f}} years. On cloud object storage alone,
zstd is the cheaper choice today. ilogs pays off where bytes cost more than GPU time: logs kept on replicated or fast
storage, sent over slow or metered links, or kept on devices with little space, and clusters with spare GPU hours, where
zip time costs little. Each halving of zip time halves the payback.

::: details Datasets & how we estimate times
**Agent logs.** The first 1 MB of the two longest sessions of each agent in PairLogs: 6 files, 6.0 MB of JSON lines.
**Wikipedia.** Eight 1 MB slices of enwik8: 8.0 MB of XML. Wikipedia, OpenCode, Claude Code and Codex each count for a
quarter of the benchmark: we take a weighted geometric mean of compression ratios and a weighted arithmetic mean of times.
Every ilogs {{version}} archive restored its input byte for byte.

**Times per GB.** We estimate times per billion bytes from smaller runs and include one model load. For ilogs we put all
inputs of up to a GB in one archive and calibrate the estimates against full-GB Wikipedia runs. When an 8K run has too few
segments to fill the GPU, we take its steady decoding rate from the 4K run. Every baseline uses the best settings its authors give that we could find for 1 MB inputs, and every
compressor in [Fig. 1](#fig-1) restored its inputs exactly, except LMIC, whose unzip we estimate from a sample
and did not check. LLMZip, llama-zip and AlphaZip are so slow that we ran them on part of each set (one or two files,
or their first 256 KB or 64 KB) and estimate the time per GB. Adams et al. is shown at its paper's best-ratio setting
(512-token context) and is exact only with cuDNN attention turned off. On Wikipedia, Hybrid-LLM's and llama-zip's large
models may have seen the same articles in training. The original gptzip loop runs one model pass per token without batching; we also time its
batched mode, which codes many inputs in one pass. For FineZip we reimplemented the published method on
Qwen3-0.6B-Base, since its code has no licence, and train one adapter per GB of input, shared by every chunk, as its
paper does for its online memorization step. For Nacrith (4 processes on one H100), NNCP (v3.3, its LSTM settings) and
TRACE (batch 128 as in its paper, several processes on one H100) we ran the published code. TRACE's decoder turns
newlines into spaces, so we fixed that one step to restore files exactly. ts_zip's GPU build stored our files
uncompressed on the H100, so we ran its CPU build as 64 single-thread processes. cmix v21 ran as 24 single-thread
processes, and StateSMix and lstm-compress as 8; StateSMix must run on one thread per process, since with more its
archives differ between runs. For tufazip v2 we used its published implementation with online training.

**10 MB.** For ilogs we interpolate between small-archive runs and runs of about 64 MB, counting the model load once.
:::

## 3. Methods {#sec-3}

Like [gptzip], ilogs pairs a language model with an arithmetic coder.
Zip knows the whole input and can score many tokens at once. Unzip uses the same probabilities to recover each
token, but it needs the beginning of a line before it can predict the end.

::: details How arithmetic coding recovers each token ([Fig. A1](#fig-a1))
After `Running tests in`, the model may expect a familiar path. A token with a 50% chance costs about
one bit to store. A token with a 1-in-256 chance costs about eight.

The coder assigns each possible token an interval proportional to its probability. The archive bits select the
interval for the token that occurred. Once the decoder recovers it, both sides have the same context for the next token.

::: figure fig-a1 flow
**Fig. A1.** How next-token prediction turns text into bits & back.

Both paths use the same fixed language model. The diagram shows the basic loop before speculative decoding.
:::
:::

Our first version, ilogs-v0.5, ran stock Qwen3-0.6B-Base in vLLM with this loop. We reached ilogs-v1 one measured
step at a time, keeping a change only when it made zip or unzip faster for a similar ratio. The changes fall into three
groups: a smaller model ([Sec. 3.1](#sec-3-1)), a compression engine ([Sec. 3.2](#sec-3-2)) and kernel work
([Sec. 3.3](#sec-3-3)). [Fig. 3](#fig-ablate) reverts one group at a time to what ilogs-v0.5 used, each measured on one H100. With the base Qwen3-0.6B-Base in
place of our model, unzip is {{model_unzip:.0f}}× slower and zip {{model_zip:.1f}}× slower at 8K segments. Most of the
unzip cost is memory: with 28 layers that each look back over the whole segment, only about 120 segments fit on the GPU
at once, against 2,449 for our model. The base model's ratio is {{100/(1+model_ratio/100)-100:.0f}}% higher at 8K, and
higher still on Wikipedia, but the gap closes at short segments (1% at 2K), where our model's short windows lose
little. So at 8K our model gives up about 9% of ratio for a 25× faster unzip. Without the compression engine, the ratio
is {{100-100/(1+engine_ratio/100):.0f}}% lower, zip {{engine_zip:.1f}}× slower and unzip {{engine_unzip:.1f}}× slower.
Nearly all of that is on logs, where copies and side streams catch repeated lines, IDs and timestamps (ratio 18% lower
at 8K); on Wikipedia the engine changes the ratio by less than 1%. With vLLM in place of our kernels, unzip is
{{kernels_unzip:.1f}}× slower, while vLLM zips about {{100-100*kernels_zip:.0f}}% faster at 8K: zip scores the whole input in one
pass, which vLLM already does well, and unzip decodes one token at a time, which is where our kernels gain.

::: figure fig-ablate ablate
**Fig. 3.** Single ablations: compression ratio against zip + unzip time per GB for ilogs-v1, and for ilogs-v1 with one
group of changes reverted to what ilogs-v0.5 used.

Each line varies the segment length, 2K to 16K events (512 to 8,192 tokens for ilogs-v0.5); longer segments
raise the ratio and cost time. ilogs-v1's upper part is the model whose attention looks
further back, at 8K to 32K events; the ablations are of the main model, the lower part. Each ablation multiplies the ilogs-v1 points by the change in ratio, zip and unzip time
measured between that ablation and ilogs-v1 in the same job, on 64 MB of agent logs and 64 MB of Wikipedia (weighted 3/4
and 1/4). For no custom compression engine, the time factor is the average over segment lengths, since the
per-length factors differ by only a few percent, about the run-to-run noise. The base model runs in our engine with integer weights it was not trained for, which costs it 1 to 5% in bits,
so its ratio here is slightly low. No custom kernels compares ilogs-v0.5 (the base model in vLLM) with the base model in
our engine without the compression engine at 8K, and applies that one factor at every length, keeping the ratio:
on the base model the factor changes with length (unzip 2.2× at 2K, 1.8× at 8K) because both engines' costs grow with
segment length at different rates, which does not carry over to our model, whose time hardly depends on length.
ilogs-v0.5 is measured directly. Every round trip restored its input exactly. One H100 per job.
:::

### 3.1. A smaller, fixed model {#sec-3-1}

We cut [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) from 28 to 14 layers and fine-tune it on
agent logs, system logs and general text, using the full model as a teacher. Twelve layers attend only to the last 64 or
128 tokens and two to the last 512 or 1,024, so the cache for each stream stays the same size at any input length.
In two of the layers, half of the attention heads look at a shorter window still. A dictionary of 4,096 common token pairs,
each with its own embedding, lets one model step code two tokens.

We collected 5.9 billion tokens of public training text from 65 sources ([Table A1](#tab-data)). Half of it is agent
logs from 40 datasets: coding sessions, terminal and research agents, and runs of many agents working together. A fifth
is system logs from 17 sources, such as server, database, cloud and security logs. The rest is general text, code,
structured files and other languages, so the model keeps what the base model knew about ordinary text. Our benchmark
stays out of training: we leave out PairLogs and Wikipedia entirely and drop any training document that shares a rare
32-token window with an evaluation file.

::: details Training data
::: table tab-data md
**Table A1.** Training data of the ilogs-v1 model, by group: number of sources, tokens (Qwen3 tokenizer) and share of
the mix. Each agent log source is capped at about 95M tokens and each system log source at about 78M.

| Group | Examples | Sources | Tokens | Share |
|---|:--|--:|--:|--:|
| Agent logs | [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat), [agentlogs](https://huggingface.co/datasets/risenlab/agentlogs), [Nemotron agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2) | 40 | 2.94B | 49.9% |
| System logs | server, database, cloud & security logs (not Loghub) | 17 | 1.18B | 20.0% |
| Web text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), Wikipedia removed | 1 | 0.64B | 10.9% |
| Code | [Stack v2](https://huggingface.co/datasets/common-pile/stackv2), openly licensed files, about 40 languages | 2 | 0.48B | 8.2% |
| Structured files | JSON, YAML, XML & CSV from Stack v2 | 4 | 0.32B | 5.5% |
| Other languages | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), 15 languages | 1 | 0.32B | 5.5% |
| **All** | | **65** | **5.89B** | **100%** |
:::

Before training we removed 12.7M duplicate documents, 194,092 documents that contained secrets, and 1,404 documents
that overlapped an evaluation file. The final fine-tuning run took 2,500 steps of about 400,000 tokens each, about a
billion tokens; earlier runs in the model's history used similar mixes.
:::

We fine-tune once and use the same weights for every archive. In [tufazip v2][tufazip], the model learns during
compression and the decoder repeats those updates, which costs time at both ends.

::: details Model changes, step by step
1. **Pruning & fine-tuning.** 12 of 28 layers at first, healed with distillation from the full model: unzip about 2× faster.
2. **Deeper models for long inputs.** 14, then 18, then 20 layers trained on inputs of up to 32,768 tokens, which raised the ratio.
3. **Sliding windows.** Most layers attend to a window of recent tokens plus a few fixed ones, with a ring buffer for the cache.
4. **Integer model.** Trained with integer quantization: weights, activations, the cache and the probability table are all integer.
5. **Back to 14 layers, shorter windows.** Four layers dropped, then windows cut in steps from 1,024 to 64 tokens, each step healed.
6. **Token pairs.** 4,096 shared pairs with their own rows: fewer model steps for the same text.
7. **Split windows.** In two layers, four of eight heads see a window of 245 tokens: unzip about 12% faster at the same ratio.
:::

### 3.2. Compression engine: copies, drafts & segments {#sec-3-2}

We store a long exact repeat (at least 48 tokens, or 128 when it is close by) as a reference to earlier text before the
model sees the input. This saves bits and leaves fewer tokens to score. An uncoded marker tells the model where text was
cut out. Timestamps, hex strings, UUIDs, line numbers and long JSON values go to side streams compressed with LZMA, and
all inputs of up to a GB share one archive, so a copy can point anywhere in it.

Shorter repeats help unzip. When a command repeats, the decoder drafts the tokens that followed it last time, up to
eight, and the GPU scores the whole draft in one pass. Each correct token is recovered without a model step of its own.
At the first mismatch, the decoder reads the correct token from the archive and drafts again. A gate spends each step’s
spare rows on the drafts most likely to be accepted. Drafting does not change the archive: unzip produces the same bits
with or without it.

We split each GB into segments of 8,192 events (an event is a token or a token pair) and decode thousands of segments
at once as independent streams. Longer segments give the model more context but leave fewer streams to batch, so short
archives unzip slower. Shorter segments do the opposite. The points along each ilogs line in [Fig. 2](#fig-2) are segment lengths;
8,192 is our default.

::: details Archive format, step by step
1. **Copies.** Long repeats become (gap, distance, length) references, stored with LZMA.
2. **Hoisting.** Long JSON string values move after the structure, so the model sees the structure without them.
3. **One archive per GB.** Copies can reach any earlier input in the same GB.
4. **Vocabulary bitmap.** Token ids that never occur in an archive get the lowest score.
5. **Side streams.** Timestamps, hex, UUIDs, API ids, line numbers and decimal columns are coded apart from the text.
6. **No tuning at zip time.** Earlier versions tuned part of the model on each archive; dropping it made zip faster and
   repeatable for a 0.3% ratio loss.
:::

### 3.3. Kernel work: our GPU engine & exact arithmetic {#sec-3-3}

We replaced vLLM with our own engine. Its Triton kernels use fixed tile shapes, so zip, unzip and verification compute
the same bits, and one CUDA graph runs each unzip step. The coder, the drafter and the probability tables stay on the GPU,
so no step waits for the host. Later kernels fuse attention, normalization and cache writes, and the output head scores only
the token ids that occur in the archive. Tokenizing, field parsing and draft tables run on CPU cores next to the GPU.

::: details Engine changes, step by step
1. **Coder on the GPU.** Probability tables, range decoder and drafter in GPU kernels: about 20% faster unzip.
2. **No vLLM.** Fixed tiles, fused norms, one CUDA graph per step, a 2 s start instead of 40 s: unzip 1.6 to 2.2× faster.
3. **Packed vocabulary.** The head and probability table cover only the ids present in the archive.
4. **Fused steps.** The speculative step as ten fused kernels; one kernel for attention projections, normalization,
   rotary embedding and the cache write.
5. **CPU in parallel.** Tokenizing on all cores, vectorized detokenizing, a compiled field scan and pipelined chunks.
:::

Every operation in the model, the probability table included, uses integer arithmetic, so a laptop reproduces the
GPU’s probabilities bit for bit and can unzip an archive written on an H100.

::: details Why rounding matters
Even on one GPU, batch shape can change the order of floating-point sums. If rounding shifts an interval boundary
past the encoded value, the decoder reads the wrong token and every later prediction uses the wrong history.
Integer arithmetic keeps the boundaries fixed.
:::

## 4. Conclusion {#sec-4}

Language models compress agent logs far better than classical tools, but until now a round trip through one took hours to
days per GB. By co-designing the model and the engine (a small fixed model, copies for long repeats, drafts for short ones
and our own integer GPU kernels), ilogs {{version}} zips a GB in about {{zip_time}} and unzips it in about
{{unzip_time}} on one H100, at a {{ratio:.1f}}× compression ratio. Because the arithmetic is exact, an archive
written on a GPU server can be read back on a laptop. Each archive also carries a small checksum, the length and a CRC32
of the original bytes, so unzip confirms that the decoded text is exactly what went in and reports an error otherwise; it
also checks that the model weights and tokenizer match the ones used to zip.

ilogs has clear limits. It is slow next to classical compressors: unzipping a GB takes {{unzip_time}} on an H100 and
{{mac_unzip}} on a laptop, where zstd takes under a second, and every read needs the model and, in practice, a GPU. It
suits archives that are written once and read now and then, such as agent traces kept for later review, not data read
often. Our ratios also leave out the model itself: the integer weights and the token-pair table (about 400 MB) are not
counted in any compressed size. They are a fixed cost, needed once on each machine that zips or unzips, not stored in
each archive, so they matter less the more data they serve. ilogs is also built for text only: we trained the model on
logs and prose and tested it only on text, so images, audio or files that are already compressed are better left to
other tools. The same approach, a small model and engine trained and built for one kind of data, could be extended to
other domains, such as biological images; small pretrained transformers already compress images and audio better than
standard codecs, even with their own size counted ([Heurtel-Depeiges et al., 2024](https://arxiv.org/abs/2410.05078)).
Another way to shrink agent logs is to produce fewer tokens in the first place: looped models, which repeat their
layers to reason in hidden states rather than in written text, may reduce the huge number of tokens that frontier
models produce (although this is probably quite a bad thing for monitorability, since much of the reasoning would no
longer be readable).
Check out the code today on
[GitHub](https://github.com/csinva/ilogs)!

::: details Related work

**Language modeling as compression.** [Shannon (1948)](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) showed that
a source's entropy bounds how short a lossless code can be, and [later estimated](https://doi.org/10.1002/j.1538-7305.1951.tb01366.x)
the entropy of English from people guessing the next letter. [Arithmetic coding](https://doi.org/10.1145/214762.214771)
turns any model's next-symbol probabilities into a code close to that bound, so the model and the coder can be designed
apart. [Delétang et al. (2023)](https://arxiv.org/abs/2309.10668) showed that large language models used this way are
general compressors, and [Huang et al. (2024)](https://arxiv.org/abs/2404.09937) found that how well an LLM compresses
text tracks its benchmark scores almost linearly. The [Hutter Prize](http://prize.hutter1.net/) and the
[Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html) rank compressors on enwik8 and enwik9, the
Wikipedia data we also test on.

**LLM and neural compressors.** [DeepZip](https://arxiv.org/abs/1811.08162) paired an RNN with arithmetic coding and
[TRACE](https://arxiv.org/abs/2203.16114) a single transformer layer. [cmix](https://www.byronknoll.com/cmix.html) and
[NNCP](https://bellard.org/nncp/) mix or train models as they read and reach some of the best enwik9 results, at days
per GB. [ts_zip](https://bellard.org/ts_zip/) runs a small RWKV model on a GPU and, like ilogs, keeps its arithmetic
exact so that a file decodes on another machine. In our runs cmix reaches {{base['cmix'][0]:.1f}}× ({{base['cmix'][3]:.1f}}× on the agent logs) at
about {{base['cmix'][1]:.0f}} h to zip and {{base['cmix'][2]:.0f}} h to unzip per GB with 24 processes on the CPU, the highest ratio of the CPU baselines;
NNCP with its LSTM settings reaches {{base['nncp'][0]:.1f}}× at about {{base['nncp'][1]:.0f}} h per GB each way; ts_zip reaches
{{base['ts_zip'][0]:.1f}}× at about {{base['ts_zip'][1]:.0f}} h on the CPU; TRACE {{base['trace'][0]:.1f}}× at {{base['trace'][1]:.1f}} h to zip and {{base['trace'][2]:.0f}} h to unzip; and two CPU compressors that train as they
read, [StateSMix (Tacconelli, 2026)](https://arxiv.org/abs/2605.02904) and lstm-compress, {{base['statesmix'][0]:.1f}}× and {{base['lstmcompress'][0]:.1f}}× at about
{{base['statesmix'][1]+base['statesmix'][2]:.0f}} h and {{base['lstmcompress'][1]+base['lstmcompress'][2]:.0f}} h per GB for zip + unzip. [LLMZip](https://arxiv.org/abs/2306.04050),
[FineZip](https://arxiv.org/abs/2409.17141), [AlphaZip](https://arxiv.org/abs/2409.15046),
[LMCompress](https://arxiv.org/abs/2407.07723), [Hybrid-LLM (Armstrong et al., 2026)](https://arxiv.org/abs/2603.25526)
and [llama-zip](https://github.com/AlexBuz/llama-zip) apply pretrained LLMs, with fine-tuning in FineZip and LMCompress,
and reach high ratios. In our runs llama-zip (Qwen3.5-35B-A3B) reaches {{base['llamazip'][0]:.1f}}×, LLMZip (Llama-2-7B)
{{base['llmzip'][0]:.1f}}×, Hybrid-LLM (Llama-3.1-8B) {{base['hybridllm'][0]:.1f}}× and AlphaZip (GPT-2 XL) {{base['alphazip'][0]:.1f}}×, at {{base['llamazip'][1]/24:.0f}} to {{base['alphazip'][1]/24:.0f}} days per GB
each way, and LMIC, the small byte model of Delétang et al., {{base['lmic'][0]:.1f}}×. In our runs FineZip on Qwen3-0.6B-Base, with one adapter trained per GB as in its paper, reaches
{{finezip[512][0]:.1f}}× at about {{finezip[512][1]:.0f}} h per GB each way ({{finezip[2048][0]:.1f}}× with 2,048-token chunks, at {{finezip[2048][1]:.0f}} h), below gptzip with
the same model ({{gptzipb['Qwen3-0.6B-Base'][0]:.1f}}×): coding token ranks with bzip2 keeps much less than arithmetic coding does.
[Nacrith (Tacconelli, 2026)](https://arxiv.org/abs/2602.19626) mixes SmolLM2-135M with online n-gram predictors and
reaches {{base['nacrith'][0]:.1f}}× in our runs, at about {{base['nacrith'][1]/24:.0f}} days per GB each way with 4 processes on one H100. Speed is what holds
these methods back, as FineZip reports 9.5 days to compress 10 MB with LLMZip and about
4 h with its own method. Two 2026 studies target speed directly: [Adams et al.](https://arxiv.org/abs/2610.17586)
compare inference engines and reach 181 KB/s on one A100, about 1.5 h per GB, and
[Yan et al.](https://arxiv.org/abs/2611.05871) batch and parallelize the coder for up to 5.8× faster zip and 3.0×
faster unzip at the same ratio. In our runs Adams et al.'s method reaches {{base['adams'][0]:.1f}}× at {{base['adams'][1]:.0f}} h to zip and {{base['adams'][2]:.0f}} h to
unzip per GB, and Yan et al.'s fastest setting {{yan['batch 1,024'][0]:.1f}}× at {{yan['batch 1,024'][1]:.1f}} h and {{yan['batch 1,024'][2]:.1f}} h; with a 7B model it reaches
{{yan['Qwen2.5-7B, batch 256'][0]:.1f}}× at {{yan['Qwen2.5-7B, batch 256'][1]:.0f}} h and {{yan['Qwen2.5-7B, batch 256'][2]:.0f}} h. ilogs adds a smaller model, copies and drafts on top of batching, which brings both
directions to minutes per GB. [Adler & Tang](https://arxiv.org/abs/2601.10678) and
[Hu & Tang](https://arxiv.org/abs/2601.17684) change the coder so it tolerates small differences between the
probabilities seen at zip and at unzip; we remove the differences instead, with integer kernels that give the same
result on every machine. [Mao et al. (2025)](https://arxiv.org/abs/2505.06297) find that text written by LLMs
compresses especially well with an LLM (over 20×, against about 3× for gzip), in line with what we see on agent logs.
Among our baselines, [gptzip](https://github.com/jxmorris12/gptzip) is a minimal LLM coding loop, and
[tufazip](https://github.com/Tufalabs/tufazip) a transformer trained online and tuned to enwik9, which its authors report
takes about a week per GB on two B200 GPUs. [Heurtel-Depeiges et al. (2024)](https://arxiv.org/abs/2410.05078) carry the idea to
images and audio.

**Classical compressors.** [PPM](https://doi.org/10.1109/TCOM.1984.1096090) predicts each symbol from the longest
matching context, and [PAQ](https://mattmahoney.net/dc/) mixes the predictions of many such models with a small neural
network; [paq8px](https://github.com/hxim/paq8px), our strongest classical baseline, descends from it. The LZ family,
[xz](https://tukaani.org/xz/), [zstd](https://www.rfc-editor.org/rfc/rfc8878) and
[brotli](https://www.rfc-editor.org/rfc/rfc7932), replaces repeats with references to earlier text and runs at hundreds
of MB per second, which is why it remains the default for logs.

**Log compression.** [Loghub](https://arxiv.org/abs/2008.06448) collects the system logs used across log research.
[Logzip](https://arxiv.org/abs/1910.00409), [LogReducer](https://www.usenix.org/conference/fast21/presentation/wei),
[LogShrink](https://arxiv.org/abs/2309.09479), [Denum](https://arxiv.org/abs/2408.05760) and
[LogLite](https://arxiv.org/abs/2507.10337) split log lines into templates and variables, store timestamps and numbers
apart (for example as deltas), and pass the pieces to classical coders. Our side streams for timestamps, hex values
and IDs follow the same idea, but find the structure automatically rather than with rules for each log format, and the
remaining text goes to a learned model. We ran all five with their published code and their papers' best settings, fixing bugs in LogReducer's and
LogShrink's own code that lost bytes. On Loghub they reach ratios of 15× to 27× (ilogs 28×, paq8px 47×, xz 21×);
LogReducer, LogShrink and LogLite restore every file exactly, Denum does not, and Logzip has no decompressor. On agent
sessions, which are not built from fixed templates, LogReducer (3.0×), LogShrink (3.1×) and LogLite (6.1×) all fall
below xz (6.3×). We found no LLM-based compressor built for logs.

**Inference techniques we build on.** [Speculative decoding](https://arxiv.org/abs/2211.17192) lets a cheap draft
propose tokens that the model checks in one step ([Chen et al., 2023](https://arxiv.org/abs/2302.01318)); unzip uses it
with drafts that cost almost nothing to make. Sliding-window attention ([Longformer](https://arxiv.org/abs/2004.05150),
[Mistral 7B](https://arxiv.org/abs/2310.06825)) keeps each segment's cache the same size at any length.
[Integer-only inference](https://arxiv.org/abs/1712.05877) and the finding that floating-point results depend on batch
size ([He, 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)) led to our integer
kernels. ilogs-v0.5 ran on [vLLM](https://arxiv.org/abs/2309.06180), and we shrank Qwen3 by pruning and distillation,
as in [Sheared LLaMA](https://arxiv.org/abs/2310.06694) and [Minitron](https://arxiv.org/abs/2407.14679).
:::

[gptzip]: https://github.com/jxmorris12/gptzip
[tufazip]: https://tufalabs.ai/research/tufazip/
[FineZip]: https://arxiv.org/abs/2409.17141
[Nacrith]: https://arxiv.org/abs/2602.19626
[cmix]: https://www.byronknoll.com/cmix.html
[NNCP]: https://bellard.org/nncp/
[ts_zip]: https://bellard.org/ts_zip/
[TRACE]: https://arxiv.org/abs/2203.16114
[StateSMix]: https://arxiv.org/abs/2605.02904
[lstm-compress]: https://github.com/byronknoll/lstm-compress
[LLMZip]: https://arxiv.org/abs/2306.04050
[llama-zip]: https://github.com/AlexBuz/llama-zip
[AlphaZip]: https://arxiv.org/abs/2409.15046
[Hybrid-LLM]: https://arxiv.org/abs/2603.25526
[LMIC]: https://arxiv.org/abs/2309.10668
[Adams]: https://arxiv.org/abs/2610.17586
[Yan]: https://arxiv.org/abs/2611.05871
