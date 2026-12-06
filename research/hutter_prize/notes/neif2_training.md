# cmix-neif 2.0: transformer training, reproduced on our H100s

Status 2026-12-06 (ET). Source read: `/data20/chandan.singh/hutter/ext/neif2/src/training/` (README.md, tf/1_dump,
tf/2_package, tf/3_train). Our tooling: `scripts/neif2/nt/` (this note's code), data and runs under
`/data20/chandan.singh/hutter/neif2/`.

## 1. Recipe (as documented and shipped)

### 1.1 Data: the coder stream and the training package
- enwik9 -> the compressor's own preprocessing (dictionary `dictionary/english.dic`, article order residual
  `src/readalike_prepr/data/new_article_order`) -> **coder stream** 501,062,281 B, 208 byte values.
- The first 13,023,920 coded positions (metadata block + census metadata block) are a gated zone and never reach the
  transformer. Training tokens: 488,038,367.
- The transformer's input rows are dumped **by the coder itself** (the coder is the specification): builds of the
  entry source with `tf/1_dump/trainmodes.patch` give 4 tools (`cmix_bed`, `cmix_stream`, `cmix_dump`,
  `cmix_priors`, TRAIN_MODE 4/1/2/3).
  - bed run (`-e enwik9`, ~6 min): canonical stream (bed of the `-n` runs) + coder stream.
  - dump run (`-n` on the bed, 2 h 20 min, 1 core): `paket-zeilen.bin`, 12 B per fed row: token, prev1, prev2,
    match byte, match length class, flags (inserted row, masked, doc start, redirect page, prior0 row,
    contributor/alias bytes, metadata prompt). 543,832,786 rows = 487,865,904 stream rows + 55,966,882 rows the
    coder inserts (titles, aliases, link context "z3", census values, sentinels).
  - prior run (`-n`, PPMd only, 4 h 45 min, 1 core): **PPMd distribution over the 208 values per fed byte, float16,
    416 B/row** = the `ppmd-probs.float16` file, 203,023,960,672 B. This is the only large artefact.
  - package build (`tf/2_package/build_package.sh`): cut at the gate zone, `zeilen.dump` (6.5 GB), doc tables, trims
    the priors to the coded rows, checks (loader against raw dump, loader probe over every micro-batch, acceptance).
    Documents = pages cut at 2^17 coded positions by the coder; 487,298,491 scored positions.
- Every row's target is the next stream token of the same document; masked rows (coder-forced bytes) are not scored.
  The model gets per row: token embedding + "paket" channels (two predecessor tokens, match byte + length class)
  + the PPMd prior row (as embedding input and as mixed-in logits).

### 1.2 Model (architecture of cmix-neif-beehive)
16 layers, d_model 192, pattern (KDA, KDA, KDA, sliding-window attention) x 4, window 2048, 3 query heads x 64,
1 KV head, MLP width 1024 (relu^2), value embeddings on layers 3/7/11/15, prior-logit-mixing head, Attention
Residuals ("replace" mode, block 2; no U-net skips, no token re-injection), logit softcap 15.
9,285,596 parameters (9,325,119 with quantizer scales). Vocab 208 (+8 sentinel rows).

### 1.3 Training chain (8 x RTX 5090 except b1 on 4), lr base 5e-4, Muon (wd 0.1, mom 0.95) + AdamW (wd 0.01)
Optimizer batch 2^20 positions (8 micro-batches of 2^17), "epoch" = one pass over all documents (~544M rows).
| stage | epochs | LR multiplier | time |
|---|---:|---|---|
| start: beehive container -> weights (102 pruned MLP neurons revived) | | | CPU |
| b1 bf16 | 100 | 0.1 -> 1 over 2 %, cosine -> 0.025 (fresh moments) | 7.4 h on 4 cards |
| b2 bf16 | 100 | cosine 1 -> 0.025 | 6.1 h |
| b3 bf16 | 400 | cosine over 400 to epoch 29, then constant 1 (not cooled) | 18.7 h |
| Fisher allocation | 48 batches | 2/3/4 bits per weight row at a 4-bit budget: 0.25 % rows 2-bit, rest 4-bit | min |
| QAT (rx7r) | 96 | cosine_exact 1 -> 0.025; int4 rows (per-row qmax), int8 activations, 256 scale-init batches, moments of b3, plus a differentiable container-size term (c1_rate_v2, lambda 2.7e-9 nats/weight-bit, tau 0.25) | 12.2 h |
| fp32 (rx3a) | 16 | lr 1e-7 -> 1e-15 (effectively an fp32 strict evaluation) | 4.6 h |
In-sample cross-entropy (bits/token over the 487.3M scored positions): b1 1.3475, b2 1.3450, b3 1.3774 (hot LR),
QAT end 1.4095, strict fp32 eval 1.4051.
So the shipped model saw ~600 bf16 + 96 QAT epochs = ~380B row-passes; about 360 5090-GPU-hours in all.

### 1.4 Export (stage e)
fp32 checkpoint -> reference file FX2TFW01 (43,087,894 B) -> bf16 rounding of fp32 tensors -> container v3 ->
dead-neuron pruning (none dead) -> zero collapsed attention rows (v4) -> v5 (entropy coding of weights) -> NP2
(bits-back coding of the order of interchangeable neuron groups, dead KDA key dims zeroed): **3,744,629 B**,
counted twice in S. The decoder checks an FNV-1a-64 fingerprint of the container (`src/transformer.h`, also in
`src/tf1/weights_io_compressed.cpp`); a retrained container needs both constants changed.
The container also holds "fast weight" tensors (fw): the coder runs a second head with online updates (after
ex-girlfriend 1.0); not part of the GPU training.

## 2. What we built (scripts/neif2/nt/)

All paths: scripts `research/hutter_prize/scripts/neif2/nt/`, data/runs `/data20/chandan.singh/hutter/neif2/`.
Python env `/data20/chandan.singh/venvs/hutter-fx2-fla061` (torch 2.12.1+cu130, triton 3.7.1, fla 0.6.1 incl.
`fla.ops.attnres`, flash-attn 2.8.3, jaxtyping); no new venv needed. Training tree = upstream + overlay + patch_paket11
in `neif2/train_tree`; a copy of `tf/3_train` (scripts + chain) in `neif2/train3` (unchanged; our patches are applied
at run time by `launch.py`).

| file | what it does |
|---|---|
| `env.sh` | the training-form environment of reproduce.sh (PKG, TFT_TREE, ZCTX_ARM=pkd, ...) |
| `build_tools.sh` | builds cmix_{bed,stream,dump,priors} (clang 18 in the noble rootfs; binaries need glibc 2.38) |
| `build_package.sh <work> [PREFIX]` | runs the author's `build_package.sh` (ENTRY form) with the prebuilt tools; coder runs go through the rootfs loader (`GATE`) |
| `np2_to_tch.py`, `run_conv.sh` | shipped NP2 container -> `ckpt/shipped_strict.tch` (fp32 phase), `shipped_bf16.tch`, `shipped_qrow.npz` (per-row qmax: 101 rows 1, 4 rows 3, 39,250 rows 7); 155/155 quantized tensors int-equal, 9,325,119 params |
| `score.py`, `score_job.sh` | one-GPU scorer: nats/token over scored positions, per-doc sums (`.perdoc.npz`), `--only docs.npy`, `--phase fp32/bf16/qat`, `--noquant`, `--dump-docs` for the C++ check |
| `cpp_check/tf1_harness.cpp`, `build_harness.sh`, `cpp_check.py` | static harness over the entry's `src/tf1` engine (TransformerOpt, int8 KV, as in the coder), fed with the dumped rows; compares NLL with the GPU scorer |
| `launch.py` | runs `rx7q.py` / `rx7r.py` / `fisher_alloc_a.py` unchanged with patches: `NT_SUBSET=docs.npy` (train/eval on a document subset), `NT_NO_SCALE_INIT=1` (continue QAT with the container's scales) |
| `bases/*.json`, `mkcfg.py`, `run_one.sh` | config bases (qat_cont, bf16_cont, bf16_scratch, bf16_cool_b3, fisher) + JSON overrides -> one run + final score, line in `results/neif2_runs.jsonl`; resumes from `<run>/state` |
| `nt_sweep.sbatch`, `submit.sh` | sweep file (name, base, overrides, [subset], [pkg]) -> slurm array of 1-GPU tasks, `%N` concurrency |
| `subsets.py` | contig{1,5} / rand{1,5} document subsets (no data copy) and subset scores from `.perdoc.npz` |
| `bench.sh` | throughput benchmarks (stop_step runs) |
| `l3_polish.py` | L3 gate: greedy +-1 int4 code flips from gradient + Fisher on page set A, strict eval on B |
| `t3_make5bit.py` | T3 start: top-Fisher rows to qmax 15 with half scale (function-preserving) |

### 2.1 Data
- Probe package C40 (first 40 MB of the canonical stream, the documented probe): `neif2/data/c40/pkg_check`
  (package + priors, 10.2 GB priors). Every documented hash reproduced (bed c10b5f3d, coder stream c35d3073, dump
  29,546,663 rows, prior0 97de4610, trimmed priors fb615d84), acceptance passed. 4,844 documents, 29.5M rows,
  23,847,433 scored. Tools ran 10 min (dump) and 14 min (priors) on our CPUs.
- Full package: Fable's job 2657578 (`build/neif2/trainwork/pkg_full/`); mine was cancelled to avoid a duplicate.
- Subsets: `subsets.py make <pkg> <dir>` (contig5 from 45 % of the rows, rand5 seed 0).

### 2.2 Scorer and C++ agreement (C40)
| model / numerics | nats/token | bits/token |
|---|---:|---:|
| shipped, strict fp32 (as the engine runs it) | 0.88719 | 1.2799 |
| shipped, no fake-quant (int4 weights, fp32 activations) | 0.88929 | 1.2830 |
| shipped, bf16 numerics | 0.88947 | 1.2832 |
| b3_e0400 (published pre-QAT state), bf16 | 0.87229 | 1.2585 |
| b3_e0400, fp32 | 0.87211 | 1.2582 |
C++ engine vs GPU scorer, 4 documents (490,359 scored rows): 1.444196 vs 1.444193 nats/token, relative difference
of the summed NLL 2.8e-6, per document <= 1e-4. Individual rows differ more (mean |dNLL| 0.035, max |dp| 0.22),
most likely from int8 activation/KV rounding flips in the engine; they average out.
Strict scorer speed 273K positions/s (full stream about 35 min on one H100).

### 2.3 Throughput, one H100 (C40, positions incl. inserted rows)
| setup | positions/s | MFU |
|---|---:|---:|
| bf16, micro 2^17, compiled, fastmuon | 589K | 4.5 % |
| bf16, micro 2^18 | 656K | 5.0 % |
| bf16, micro 2^19 | OOM | |
| QAT eager, gradient checkpointing (the chain's setting) | 305K | 2.3 % |
| QAT eager, no checkpointing | 397K | 3.0 % |
| QAT compiled (fakequant + emulate_precision_casts) | 354K | |
MFU = (6 x 9.17M matmul params + window attention + KDA, about 76 MFLOP/position) / 989 TFLOP/s.
Reference: b2 on 8 x RTX 5090 ran about 310K positions/s per card, so one H100 is about 2.1x a 5090 in bf16
and about 2.7x in QAT (the chain's QAT: 1.02 card-h/epoch; H100: about 0.38 h/epoch). Compiling QAT does not help:
the author's fakequant is already an opaque fused Triton kernel, so our fx2 qat_compile_fix has nothing to fix.
Full-stream costs on one H100: bf16 epoch about 14 min, QAT epoch about 23 min, strict eval about 35 min.

### 2.4 Packing several QAT arms on one GPU (C40, MPS, `pack_bench.sh`)
| processes per GPU | setting | optimizer steps/s per process | total | SM util. |
|---:|---|---:|---:|---:|
| 1 | no checkpointing | 0.375 | 0.375 | 94 % |
| 2 | checkpointing (2 x 40 GB does not fit without) | 0.191 | 0.382 (+2 %) | 98 % |
| 3 | checkpointing | 0.148 | 0.444 (+18 %) | 100 % |
One process already keeps the SMs busy (94 %), so packing gains little: 3 arms per GPU give +18 % total throughput
but each arm runs 2.5x slower, which pushes a 16-epoch QAT arm past the 12 h P3 limit. We run 1 arm per GPU for
the gating sweeps and pack 3 only for short or P4 arms. CUDA graphs were not tried: the step is dominated by
large fused kernels (fakequant, KDA, attention), so launch overhead is small.

### 2.5 Which bf16 state is the gap reference
b2's end (1.3450 bits/token on the full stream) is a cooled state; b3_e0400 (1.3774) is the hot end of b3 (400
epochs, no cool-down), which QAT then starts from. The shipped strict model is at 1.4051. The full quantization gap
is measured against a cooled state: 1.4051 - 1.3450 = 0.0601 bits/token = 3.66 MB of transformer code over 487.3M
scored positions, about 2.75 MB of S at a pass-through of 0.75. Against the hot b3 start the gap is 0.0277 bits =
1.69 MB, about 1.27 MB of S. L4 (cool b3 for 8 epochs) tests whether a cooled b3 lands at or below 1.3450 and is a
better QAT start.

### 2.6 Step 0, entropy of the int codes (`step0_entropy.py`, CPU)
Order-0 entropy per tensor of the codes of all 9,241,392 quantized weights, with the shipped per-row grids
(qmax 1/3/7):
| weights | bits/weight |
|---|---:|
| shipped (QAT end, shipped scales) | 3.180 |
| b3_e0400 rounded, scale = row absmax / qmax | 3.253 |
| b3_e0400 rounded, per-row MSE-optimal scale | 3.538 |
| container, measured | 3.18 |
The container codes at order-0 entropy (3.180 vs 3.18), so its coder gains nothing from context. Plain rounding of
b3 gives codes 0.07 to 0.36 bits/weight more expensive than the QAT codes, i.e. +84 KB to +415 KB of container.
QAT buys a smaller container on top of the better loss, so the rate term (C1) earns its keep.

### 2.7 Wave 1 on the full package (started 2026-12-06 ~04:47 ET)
- C++ check on 4 mid-stream documents (58319..58322, 17,781 scored): GPU 1.11300 vs C++ 1.11326 nats/token,
  relative difference 2.3e-4.
- Window probe, shipped strict weights, no retraining, rand5: w2560 1.40288, w3072 1.43952, w4096 1.43725 bits/token.
- Smoke: continued QAT 1 epoch (5 steps) on contig1, 55 s training, strict contig1 1.60271 bits/token.
- First sweep array failed in 15 s: bash `read` with IFS=tab merged the empty subset column, so the package path
  became the subset. Fixed in nt_sweep.sbatch (cut -f).
- H1 passed: shipped strict on the full package 1.405072 bits/token (0.973921 nats, 487,298,491 positions, 28.5 min),
  documented 1.4051. Noquant (int4 weights, no weight/activation fake-quant): 1.408620 (+0.00355, dS +162 KB).
- Subset baselines, shipped strict (nats/token): contig1 1.111551, rand1 0.970207, contig5 1.132972, rand5 0.967237
  (1.39543 bits). Window probe vs w2048 on rand5: 2560 +0.00745, 3072 +0.04409, 4096 +0.04182 bits/token, so a
  longer window needs training; no window arm added (rule: only if 2560 wins without retraining).
- Smoke on contig1: 1.60363 before, 1.60271 after 5 QAT steps (-0.00091 bits/token).
- dS conversion (`ds.py`): dS = d(bits/token) x 487,298,491 / 8 x 0.75 vs S = 93,388,956.
- L3 (greedy +-1 int4 flips, layers 7 and 12 MLP, gradients and Fisher diagonal on pages A = d%16==0, eval on B =
  d%16==8): killed. No K improves even page set A, where the gradients came from. Plain: K=100 dA +0.000044, dB
  +0.000052 nats/token (predicted dA -0.000058), K=1000 dB +0.0025, K=5000 +0.010, K=20000 +0.038. Toward-zero:
  K=100 dB +0.000003, K=1000 +0.00035, K=5000 +0.0017 (K=20000 cancelled). The diagonal quadratic model of the
  strict objective does not hold for single-code flips, and flips add order-0 code bits (+162 to +49,038 bits).
  Gate threshold was a gain of 0.0005 bits/token.

### 2.8 Distillation and looping arms (`nt_ext.py`, 2026-12-06)
Both arms use t1a_e8's schedule: continued QAT from the shipped weights, 8 epochs, cosine lr multiplier 0.2 -> 0.025,
no checkpointing, full package. The code is opt-in. `nt_ext.py` is installed by `launch_x.py` / `score_x.py`, and
`run_one_x.sh` and `nt_sweep_x.sbatch` are copies of `run_one.sh` and `nt_sweep.sbatch` that call them. Configs
without `nt_distill` or `arch.nt_loop` run unchanged. Sweep: `sweeps/nt_x_full.txt` (smoke: `sweeps/nt_x_smoke.txt`).
- **kd_e8**: loss = CE + alpha x KL(teacher || student) on the scored positions, with alpha 0.5 -> 0 linear in
  fraction_done. Teacher = `runs/l4_cool8/model.tch`: bf16, frozen, same architecture, forward under no_grad on the
  same micro-batch. Check: on the first step the KD path's CE equals the stock forward's loss exactly. During training,
  KL is about 0.06 nats/token and the teacher's CE is 0.045 nats/token below the student's. Cost: +30 % per epoch on
  the full stream (1780 s vs 1366 s; the contig1 smoke showed less).
- **loop_e8**: 17 layers. KDA layer 8 runs twice with shared weights (sharing pattern [0..8,8,9..15]). The repeat
  block has its own AttnRes queries (q_mix, q_mlp) and two output gains (gain = 10 x parameter, init 0), i.e. 386
  extra floats. AttnRes blocks follow the original layer index, so the warm start computes the shipped function
  exactly. Check: on contig1, `ckpt/loop8_init.tch` (from `nt_loop_init.py`) scores 1.1115563 vs shipped 1.111551
  nats/token. End gains: attention -0.153, MLP +0.013. Cost: +5 % per epoch. Decode cost (`decode_flops.py`): +4.5 %
  transformer FLOPs, +3.1 % decode CPU. The C++ engine hard-codes NL=16, so this is a GPU-only test.

| run | strict bits/token | dS loss (x0.75) | order-0 code bytes (d) | dS container x2 | dS total |
|---|---:|---:|---:|---:|---:|
| t1a_e8 (reference) | 1.403258 | -82.9 KB | 3,637,156 (-36,173) | -72.3 KB | -155.2 KB |
| kd_e8 | 1.403612 | -66.7 KB | 3,676,504 (+3,175) | +6.4 KB | -60.4 KB |
| loop_e8 | 1.403471 | -73.1 KB | 3,636,656 (-36,673) | -71.8 KB (+1.5 KB of floats incl.) | -144.9 KB |

Both arms do worse than t1a_e8.
- **kd_e8**: loss is worse by 0.00035 bits/token. The codes also no longer shrink (+3 KB vs t1a's -36 KB), so
  distillation from the cooled bf16 teacher costs about 95 KB against plain continued QAT. This agrees with fx2's
  negative KD result.
- **loop_e8**: loss is worse by 0.00021 bits/token and decode CPU rises by 3.1 %, so looping one KDA layer buys
  nothing in 8 epochs. Not pursued.

Cost: kd_e8 4.44 H100-h (4.10 training + 0.34 scoring), loop_e8 3.73 H100-h (3.39 + 0.35), smokes and the init
check about 0.15 h. Total 8.3 H100-h (1.04 node-h). All runs were single-GPU P3 jobs.
