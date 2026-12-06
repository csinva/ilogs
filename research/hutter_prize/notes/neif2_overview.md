# cmix-neif 2.0: overview, build, zmix comparison (2026-12-06)

Summary. cmix-neif 2.0 (Marcus Wölk, GPL-3.0, pending) has S = 93,388,956 B (record 100,424,672 B: -7.01%).
Our build from its source with its pinned toolchain is byte-identical to the published `comp9`
(sha256 976bf2d3..., 4,042,564 B), built without root. 91.5% of S is the coded stream (85.42 MB), 8.0% is the
transformer container counted twice (7.49 MB), 0.4% is program. The transformer alone codes the text at 1.4051 bits
per token (85.6 MB); its bf16 parent reaches 1.3450, so quantization costs 0.060 bits per token = 3.66 MB of
transformer code. That gap is the largest single number in the entry that training compute can attack.
The plan and the ranked hypotheses are in `notes/neif2_plan.md`.

Sources: `/data20/chandan.singh/hutter/ext/neif2/src` (README.md, training/README.md), published files in
`/data20/chandan.singh/hutter/ext/neif2/pub/` (comp9, archive9, entry.env, source tarball: all four sha256 match
SHA256SUMS; `pub/training/` = the published bf16 state `b3_e0400_model.tch` + `b3_e0400_opt.pt`, sha256 checked).

## 1. Pipeline (compress; decompress mirrors it)

1. Preprocess enwik9 into the "page form" (fork of cmix-lex / phda9 line): metadata block (per page: page id delta,
   revision id, restrictions; timestamp, contributor) at the head, census metadata block behind it (36,148 census
   template pages split into template choice + values coded by a number model against a ridge-regression / nearest
   places estimate), then the text start (dictionary article, contributor-name article, census pseudo article), the
   redirect block, articles in the neif 1.0 article order (rule + 40.7 KB residual), calendar block, census page
   stubs, image pages, Wikipedia: pages, disambiguation pages.
2. Reversible text rules (a/an, title repeats, link text that follows from the target, ISBN-10 check digits, repeated
   edit comments), word dictionary transform (dictionary derived from enwik9 + 45.8 KB hint package; the decompressor
   reads it from the first article of the stream). Coder stream: 501,062,281 B over 208 byte values.
3. Models per bit: cmix context-model bank (fxcm text model, PPMd order 14 to 20 paged to disk, match models,
   word-label model), a frozen transformer (byte level; inputs: PPMd distribution, two previous fed tokens, match
   channel; plus fed-not-coded rows: link context, computed values, census facts), a fast-weight head on MLP blocks
   12 to 15 (learned online), SEMCACHE (kNN memory over 16.8M transformer states, 2.2 GB).
4. Two-stage mixer with adaptive depth -> SSE -> frozen BITLSTM (3 weight sets, 16/32/32 cells, 24,579 bf16 weights)
   -> floor stage -> two SEMCACHE end stages -> arithmetic coder.
5. The transformer and SEMCACHE are off in the two metadata blocks (first 13,023,920 stream bytes, "gate zone 3").
6. Packaging: own context-mixing packer for the program; blocks appended to comp9: hints, order residual, weight
   container, 12 B header. archive9 = decompressor part of the packed program + container + coded stream.

## 2. What each part costs in S

| part | bytes | in S | share of S |
|---|---:|---:|---:|
| coded stream (archive9 minus decompressor and container) | 85,417,878 | 85,417,878 | 91.47% |
| transformer weight container (3,744,629 B, in comp9 and archive9) | 3,744,629 | 7,489,258 | 8.02% |
| packed program: compressor 188,741 + decompressor 161,189 | | 349,930 | 0.37% |
| BITLSTM weights, packed (22,697 + 22,696) | | 45,393 | 0.05% |
| dictionary hints 45,782 + article-order residual 40,703 + header 12 (comp9 only) | | 86,497 | 0.09% |
| **S** | | **93,388,956** | |

Coded stream by section (from `doc/stream_rate.tsv`, 0.1% windows, section edges interpolated):

| section | stream MB | coded MB | bits per stream byte |
|---|---:|---:|---:|
| metadata block (no transformer) | 3.74 | 1.106 | 2.37 |
| census metadata block (no transformer) | 9.28 | 1.410 | 1.22 |
| text start (dictionary 0.49, contributors 1.69, census pseudo 0.08) | 2.26 | 0.353 | 1.25 |
| rest of the text | 485.78 | 82.549 | 1.36 |

Readme figures inside the text: census pages 21.7 MB of stream at 1.01 (2.74 MB coded; census total with its block
4.15 MB), calendar block 0.74, articles before it 1.48 and behind it 1.28.

Weight container (measured here, `scripts/neif2/wexp.cpp` on the decoded tensors): 9,241,392 int4 weights cost
3,669,347 B under its own model (3.18 bits per weight, 97.5% of the container before the 20,349 B of bits-back);
39,523 bf16 scales, 44,236 bf16-rounded fp32 values, names and metadata take about 95 KB.

## 3. Time and memory margins

- Test machine: GCP c2d-highcpu-8, AMD EPYC 7B13 (Zen 3), Geekbench 5 single core T = 1,284, limit 70,000 / T =
  54.52 h per program. Compression 49.18 h, decompression 49.3 h: 9.6% of the limit is free (5.2 h). The Judging
  Assistant measures T on its own machine, so the margin that counts is relative.
- Peak RSS 9.77 GiB (compression, whole process tree) against 10 GiB. The PPMd page pool resizes itself to stay 256
  MiB below the limit, so RSS is pinned by design: any new table has to come out of the pool (as SEMCACHE's 2.2 GB did).
- Disk 13 GB allocated (21 GB apparent, `ppm.page` sparse 14,000 MiB) against 100 GB.
- Readme time shares (all computed, not profiled per component): SEMCACHE +4.5 to +5.5 h, fast-weight head +1.0 to
  +2.2 h, new transformer +1.3 h over neif 1.0's, each packer start about 50 s (3 starts in compression).
  No per-component profile is published; we should take one on a prefix (plan, Sec. 3).

## 4. How the transformer was trained (training/README.md, training/tf/)

- Model: 16 layers, d_model 192, pattern 3 KDA (linear attention) + 1 window attention, four times; MLP width 1024;
  attention residuals; one key/value head; value embeddings on layers 3/7/11/15; prior-logit mixing head; window
  2,048; 9,285,596 parameters; vocabulary 208 (+8 unused rows).
- Data ("training package", built by the compressor itself with `training/tf/1_dump/trainmodes.patch`,
  `TRAIN_MODE` 1 to 5): coder stream, fed rows dump (543.8M rows = 487.9M stream rows + 56.0M inserted rows), zone
  mask, match channel, PPMd priors (416 B per token, 203 GB). 488,038,367 training tokens, 487,298,491 scored.
  Recipe `training/tf/2_package/build_package.sh` (`ENTRY=<source>`; `PREFIX=<bytes>` builds a probe package of whole
  pages): 6 h 18 min on one EPYC 7502P core pair, 50 GiB RAM, 245 GiB disk. In-sample only: training data = enwik9.
- Trainer: fx2-cmix-transformer training tree (verbatim in `tf/tree_upstream`) + overlay (`tf/tree_overlay`) +
  beehive scripts with 4 changes (`tf/3_train/tree`); torch 2.12.1, fla 0.5.1 with `fla.ops.attnres`, python 3.11.
- Chain (lr 5e-4 x multiplier, optimizer fastmuon; `tf/3_train/chain/*.json`, results in `chain/results/`):

| stage | epochs | schedule | cards, time | bits per token after |
|---|---:|---|---|---:|
| start = beehive container dequantized, 102 dead MLP neurons revived | | | | |
| b1 bf16 | 100 | ramp 0.1 to 1 over 2%, cosine to 0.025 | 4 x RTX 5090, 7.4 h | 1.3475 |
| b2 bf16 | 100 | cosine 1 to 0.025 | 8 x 5090, 6.1 h | 1.3450 |
| b3 bf16 | 400 | constant 1 from epoch 30 (not cooled) | 8 x 5090, 18.7 h | 1.3774 |
| Fisher allocation of 2/3/4 bits per row, budget 1.00 | | 0.25% of rows 2 bit, rest 4 bit | minutes | |
| QAT (int4 weights, int8 activations) with size term lambda 2.7e-9 nats per weight bit, tau 0.25 | 96 | cosine 1 to 0.025 | 8 x 5090, 12.2 h | 1.4095 (1.4343 at 32, 1.4198 at 64) |
| fp32 tail | 16 | lr 1e-7 to 1e-15 | 8 x 5090, 4.6 h | 1.4051 (strict, as the engine runs) |

  The author states that the bf16 epochs after the first 100 brought almost nothing, that the effect of the new
  transformer alone was never measured, and that width, depth and bit budget were not tuned for this stream.
  lambda = 2.7e-9 nats per token per weight bit x 487.3M tokens = 1.9 archive bits per container bit: the size term
  already sits at the exchange rate of a container counted twice.
- Export: bf16 rounding of fp32 tensors, container v3 -> v4 (zero collapsed rows) -> v5 (int4 values through 24
  counting trees chosen by a row x column width context) -> NP2 (order of interchangeable units coded by bits-back,
  20,349 B carried). 3,777,558 -> 3,769,904 -> 3,767,643 -> 3,744,629 B. All steps reproduce bit for bit
  (`tf/3_train/export/`, numpy only, 3.5 min). Binding: container path + FNV-1a-64 fingerprint in `src/transformer.h`.
- Total GPU: about 2,000 GPU-hours on RTX 5090 for the whole project; the shipped chain is about 360 5090-hours.

## 5. How BITLSTM was trained (training/bitl/)

A trace build (`TRAIN_MODE=5`, `-e enwik9`, 18.5 h, 278 GB) records the 39 inputs per bit (1.694e9 records). Three
zones (metadata blocks; text to the calendar block; rest). PyTorch trainer, 256 windows of 1,024 bits per Adam step,
cosine lr (1e-2 to 1e-4 metadata, 3e-3 to 3e-5 text), 1,024 / 256 / 256 epochs, then fine-tuning on weights rounded
to bf16 with 3 or 4 mantissa bits. RTX 3060 / 5060 Ti, 0.5 to 4.4 h per zone. Gains against no BITLSTM (replay):
-12 / -302 / -193 KB of S. A retrained transformer needs a new trace and new BITLSTM weights.

## 6. Build and verification status

- Toolchain without root: `scripts/neif2/make_rootfs.py` resolves the dependency closure of neif2's build packages in
  the Ubuntu archive snapshot 20260927T160000Z that `install.sh` pins (149 packages, 33/33 pinned versions match:
  clang/lld/llvm 18.1.3-1ubuntu1, gcc 13.3.0, glibc 2.39 dev, binutils 2.42), checks every .deb against the index
  sha256 and unpacks with `dpkg-deb` into `/data20/chandan.singh/hutter/toolchain18/noble-rootfs` (820 MB).
  `scripts/neif2/in_rootfs.sh` runs commands in it through bwrap (unprivileged, own uid, no network; compute nodes
  lack bwrap, so a copy of the login node's binary is in `toolchain18/bin/`). `install.sh` was not run.
- Build: `scripts/neif2/build_neif2.sh <dir>` (`<dir>/src` = source copy). Reference build in
  `/data20/chandan.singh/hutter/build/neif2/ref/` (slurm job 2657491, 32 cores, 6 min):
  **`out/comp9` sha256 976bf2d309707ab555e0c92720da5508ff0e5e6b846fc7082234262b06767f82 = published.** The kept build
  tree `ref/out/.build/` has `cmix.unpacked` and `cmix.unpacked.map` (function-level size map source).
- Since the binary is identical, its output on enwik9 is the published archive9 by construction (same machine class
  caveats: README 1.7 lists glibc 2.35, our hosts' version, as giving the same coder stream).
- Prefix round trips: see `notes/neif2_plan.md` Sec. 2 (jobs `ilhp01-neif-prefix`, results in
  `/data20/chandan.singh/hutter/build/neif2/runs/*/result.txt`).
- Full run: 49 h on Zen 3 exceeds the 24 h limit of P4 and 12 h of P3. Partitions P2, low, voyage, eval and debug
  have no time limit. A full compress + decompress is 1 core and 10 GiB for about 100 h (about 0.6 node-hours), so
  the cost is not the issue, only the partition: it needs P2 (allowed for runs a headline result waits on) or
  the user's permission for `low`. The program has no checkpoint or resume; segmented runs are not equivalent
  (model state carries over the whole stream). What a full run adds over the byte-identical build: wall time on the
  Xeon 8468V and proof that our hosts (glibc 2.35, Sapphire Rapids) reproduce archive9 (sha256 88dd7087...).

## 7. zmix 1.0 compared with cmix-neif 2.0

zmix 1.0 (James Byrne, S = 99,312,424 B) is a Zig port of fx2-cmix-transformer with the same 12-layer 5.9M model.
neif 1.0/2.0 already took from it (NOTICE.md): adaptive depth, indel recovery in the match model, the end-to-end
gradient of the mixer cascade, the word-label model, one context-map time constant, two SSE field widths, a
check-value hash stage, and the dictionary derived at compression time.

| zmix mechanism | in neif 2.0? | could it add? |
|---|---|---|
| size term in the training loss (soft bits per weight) | yes, stronger (per-row rate model with the exporter's rules, lambda at the 2x exchange rate) | no |
| lossless re-container of int4 planes (tfwc3) | yes, further (v5 width contexts, bits-back) | no |
| no command line, plain allocator | yes (no arguments; own packer beats UPX by 232 KB) | no |
| `-Oz` weight loading path | yes (`tf1_load_oz.h`) | no |
| int8 attention key/value cache (speed, byte-identical) | not evident in `src/tf1` (int8 activations are used; the cache layout was not checked) | maybe a few % of transformer time; check in the profile |
| compile-time deletion of context-model slots the transformer made redundant (speed for bytes) | partly (26 constant fxcm slots and the byte LSTM removed) | a slot-ablation sweep on a prefix could free time; bytes cost unknown |
| PPMd eviction cadence tuned for time against RSS | own paging layer, pool sized to the RSS limit | no |
| vendored libm + opcode gate (determinism) | own transcendental functions; 4 libm calls remain, checked across glibc versions | no bytes |
| reworked table layouts / state quantization of the model bank, RLS mixer stage (`mixer1_rls.zig`), shadow mix | not taken | unknown, each likely a few KB; zmix's own doc bounds "a better mixer" at about nothing |
| measured dead ends: weight sharing, sub-4-bit weights, retrieval channel, next-word channel | neif's SEMCACHE contradicts the retrieval verdict (-730 KB) | n/a |

zmix's most useful statement for us is its measured flat model-size axis (depth 8 vs 12 within +-50 KB): the same
conclusion as our own fx2 experiments. zmix has nothing left that would move neif 2.0 by more than a few KB.
