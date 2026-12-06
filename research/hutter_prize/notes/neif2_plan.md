# Improving cmix-neif 2.0 by 2%: measurement plan and ranked hypotheses (2026-12-06)

Summary. Target: S <= 91.52 MB, i.e. -1.87 MB against cmix-neif 2.0 (93,388,956 B). The ranked list below sums to
a central estimate of about -1.0 MB (range -0.4 to -2.0): 2% is reachable only if the quantization gap of the
transformer (0.060 bits per token = 3.66 MB of transformer code, [Sec. 3](#3-ranked-hypotheses) T1 to T3) closes by
about half and the pass-through to the archive is at least 0.75. Everything exact that we found on fx2 (weight
container coding, packer, dictionary, header transforms) is already in neif 2.0, usually stronger: a context-mixing
model over its int4 weights measured here gains 0.04 to 0.16% of the container (-1.5 to -6 KB per copy,
`scripts/neif2/wexp.cpp`), so the weight container is closed as a source of bytes. Overview and build status:
`notes/neif2_overview.md`.

Units: MB of S, negative = smaller = better. 1 MB of S = 0.0164 bits per token of the transformer at pass-through 1
(487,298,491 scored tokens), 0.0219 at pass-through 0.75. H100-h = hours of one H100.

## 1. Measurement plan

Three harnesses, cheapest first. Paths: scripts in `research/hutter_prize/scripts/neif2/`, outputs under
`/data20/chandan.singh/hutter/build/neif2/`.

**H1. GPU score of a transformer on the neif2 coder stream (bits per token).** The trainer's own strict evaluation
(`training/tf/3_train/tree/rx3a.py`, "eval": the quantized model as the engine runs it; 186 s on 8 RTX 5090 for the
whole stream) on the training package. Reference values: shipped weights 1.4051 (0.97392 nats), QAT end 1.4095, bf16
b2 1.3450. Needs the training package (fed rows, zone mask, match channel, PPMd priors):
- probe package (first 60 MB of the canonical stream, whole pages): job `ilhp01-neif-package`, `TAG=pkg_probe60`,
  `PREFIX=60000000` -> `trainwork/pkg_probe60/{pkg,priors}` (job 2657575, running at hand-over; stage 0 passed:
  tools, training tree, trainer preflight). The first 13 MB are the gated metadata blocks, so it holds
  about 47 MB of text (text start, redirect block, first articles). Use it to bring the trainer up and for smoke tests,
  not for decisions: on fx2 the first 5% overstated gains.
- full package: same job without PREFIX (`TAG=pkg_full`; 245 GiB disk, 50 GiB RAM, about 6.5 h; job 2657578,
  running at hand-over; resumable by resubmitting the same command). All training hypotheses need it. Expected
  sha256 of every output: `training/README.md` Sec. 4.
- Environment: `/data20/chandan.singh/venvs/hutter-fx2-fla061` already has the versions neif2 names (python 3.11.15,
  torch 2.12.1+cu130, triton 3.7.1, numpy 2.4.6, flash-attn, jaxtyping) and `fla.ops.attnres` (fla 0.6.1 instead of
  0.5.1: check that the fused AttnRes kernel gives the reference loss before trusting it).
- Training tree: `cp -a tf/tree_upstream <work>; cp -a tf/tree_overlay/. <work>/; python3 tf/2_package/patch_paket11.py
  <work>` (build_package.sh assembles one in `$WORK/train_tree`). Chain commands: `tf/3_train/reproduce.sh`.
- Shipped weights as a trainer state (done): `scripts/neif2/np2_to_v5.py` rewrites the NP2 container as a plain v5
  container (`build/neif2/wc/shipped_plain.c5`, same tensors, sha256 checked), and the author's
  `tf/3_train/container_to_tch.py` turns it into `build/neif2/trainwork/start/shipped_strict.tch` (fp32-phase model
  with quantizers; 155 of 155 quantized tensors give back the container integers, 9,325,119 parameters) and
  `shipped_bf16.tch`. It needs the training-form environment of `reproduce.sh` (`TFT_GEOMETRY=poc8m_w2048 ZCTX_ARM=pkd
  ZCTX_SEED=20260901 PK_LAST_X0ROW=1 PK_REDIRMERGE=1 PK_SLOT_DIM=16`; without it the embedding shapes differ) and
  `TFT_TREE=build/neif2/trainwork/pkg_probe60/train_tree`.
- First check (the gate for the whole harness): strict evaluation of `shipped_strict.tch` on the full package must
  give 1.4051 bits per token (0.97392 nats; the stored unit order and the zeroed dead KDA dims differ from the
  author's checkpoint only at rounding level). Until that number reproduces, no training result counts.
- Decision subsets: score on the whole stream when possible (25 to 30 H100-min expected). For sweeps, a fixed set of
  whole pages spread over the stream (every 16th micro-batch of the loader) rather than a prefix.

**H2. CPU "full run read at N%" of a real comp9 (coded bytes against stream position).** The release binary only
accepts the whole enwik9 (`-e` on a prefix stops with E178 in the dictionary derivation, checked with 10 and 30 MB
prefixes), and the stream order is fixed, so two builds are compared at equal stream positions, as the author did
("at 11% of a full run"). `ilhp01_neif_readat.sbatch` runs any comp9, samples the size of the growing archive9 at
each progress line (every 500 KB of stream) and stops at `STOP` percent. No source patch. Reference curve:
`doc/stream_rate.tsv` (published, 0.1% windows; cumulative coded bytes: 2.517 MB at 2.6%, 4.952 MB at 6%, 8.396 MB at 10% of the stream)
and job `ref_read6` (2657574, reference build to 6%, running at hand-over, output `runs/ref_read6/curve.tsv`; it also
gives the speed of the Xeon 8468V against the published 49.18 h and validates the sampling against the published
curve).
- Stream map: metadata block 0 to 0.75%, census metadata block to 2.60% (no transformer in both: fast), text start to
  3.05%, then redirect block and articles. A change to the metadata coders is fully measured at STOP=2.6; a transformer
  or mixer change needs STOP >= 10 (about 5 h per arm at the published speed).
- Pass-through: build comp9 twice with two containers that differ by a known H1 amount (the first continued-QAT
  checkpoint of T1 against the shipped one), read both at 10%, and divide the archive difference by the H1 difference
  on the same stream range. Until then assume 0.75 (fx2 measured 0.76; neif adds SEMCACHE and BITLSTM, which are fed
  by the transformer and may raise or lower it).
- A new container needs: the container file under the shipped name, its FNV-1a-64 in `WeightsFingerprint()`
  (`src/transformer.h`), a rebuild (6 min, `build_neif2.sh`). BITLSTM weights stay (stale but valid; a final
  candidate needs a new trace, 18.5 h + 278 GB, and retrained BITLSTM sets).
- Round-trip check of a format-changing edit: `archive9` cannot be produced early, so add a development switch that
  truncates the coder stream after preprocessing (encoder) and compares the decoded stream with it (decoder). Not
  written yet.

**H3. Trace replay for the stages behind the mixer.** `cmix_trace` (`TRAIN_MODE=5`, built:
`trainwork/tools/cmix_trace`) writes the 39 BITLSTM inputs, the final-mixer output and the coded bit for every bit
(278 GB for the whole stream, 18.5 h). BITLSTM changes (cells, inputs, zones, recipe) are scored by the author's
GPU trainer on this trace (`training/bitl/tools/tb_eval.py`), no CPU run needed. Replay figures showed the order
of the real gain, not its exact size (author's caveat).

**Also wanted from the reference build (not done):** a per-component time profile on the first 4% of the stream (perf
or our `scripts/speed/pc_sampler.cpp` on `ref/out/.build/cmix.unpacked`), a function-level size map from
`ref/out/.build/cmix.unpacked.map`, and a per-field cost table of the two metadata blocks (the coder knows the field
of every byte: `src/metablock.h`, `src/census_block.h`; sum -log2 p per field in a development build).

Reproducible build: `scripts/neif2/build_neif2.sh <dir>` gives the published comp9 byte for byte from `<dir>/src`
(see overview Sec. 6). Dev tools need glibc 2.38 and run inside the tree: `scripts/neif2/rootfs_exec.sh <cmd>`.

## 2. Where the bytes are

| | MB | note |
|---|---:|---|
| text, coded | 82.9 | transformer alone would need 85.6 (1.4051 bits per token): the ensemble adds 3.1% |
| quantization gap of the transformer (bf16 1.3450 -> shipped 1.4051) | 3.66 | at pass-through 0.75: 2.7 MB of S |
| weight container x 2 | 7.49 | int4 3.18 bits per weight; coder within 0.2% of what context mixing reaches |
| census data (pages 2.74 + block 1.41) | 4.15 | number model + template form |
| metadata block | 1.11 | ids, timestamps, addresses; no transformer |
| program + BITLSTM weights + hints + order | 0.48 | own packer, already 232 KB below UPX |

## 3. Ranked hypotheses

Expected = central estimate if pursued to the end; certainty = probability of at least half the central estimate.

| # | hypothesis | expected MB (range) | certainty | compute | cheap gate |
|---|---|---|---|---|---|
| T1 | Longer and better-scheduled QAT. The shipped QAT is 96 epochs started from an uncooled bf16 state (1.3774) and is still falling at the end (1.4343 / 1.4198 / 1.4095 at 32 / 64 / 96). Arms: (a) continue QAT from the shipped weights at low lr (our fx2 result: 16 epochs at lr/2 recovered 16% of the gap); (b) restart QAT from the published `b3_e0400` state with 300+ epochs; (c) cool the bf16 model first (b2 reached 1.3450), then QAT | -0.6 (-0.2 to -1.2) | 0.6 | 1 QAT epoch about 1 RTX 5090-h upstream (eager); 16 epochs gate = 16 to 30 H100-h; a 300-epoch run = 2 nodes for 1 to 2 days unless QAT is compiled (our `qat_compile_fix.py` gave 4.6x on fx2) | H1: arm (a) for 8 and 16 epochs; go if 16 epochs gain >= 0.004 bits per token (-0.18 MB) |
| T2 | Size term at the true exchange rate and per-position loss weights. lambda is set for pass-through 1 (1.9 archive bits per container bit); with pass-through p the optimum is lambda / p. Second arm: weight each token's loss by its measured pass-through (transformer gains count little where SEMCACHE, match model or PPMd already predict) | -0.15 (0 to -0.4) | 0.35 | rides on T1 runs (one extra arm each) | H2 pass-through by stream region; weights only if regions differ by more than 0.2 |
| T3 | Wider grids for sensitive rows: allow 5 bits (31 levels) in the Fisher allocation, held in check by the size term; the shipped allocation only chose among 2/3/4 and put 99.75% of rows at 4. The beehive container already has a 5-bit row class (`ENC_INT5M`); the engine's integer dots need a check | -0.2 (0 to -0.6) | 0.3 | one QAT arm (as T1) + engine work | H1 after 16 QAT epochs from the shipped weights with the top 5% Fisher rows at 5 bits, against T1(a) |
| T4 | BITLSTM retrained for the final transformer, with more cells and our compute: 48 cells text 1 (author: -11 KB net), more zones, longer schedules, inputs from the new transformer | -0.05 (-0.02 to -0.12) | 0.6 | trace 18.5 CPU-h + 278 GB; training 10 H100-h | H3 on the existing zones with the shipped transformer |
| T5 | Census: tighter number model in the census metadata block (1.41 MB) and census pages (2.74 MB): exact arithmetic relations between fields (densities, percentages, per-capita values), better neighbours | -0.1 (0 to -0.3) | 0.3 | CPU only, H2 at STOP=2.6 (under 1 h per arm) | per-field cost table: go for fields above 100 KB with visible structure |
| T6 | Metadata block (1.11 MB): timestamp conditioned on the same record's revision id, address and id fields. neif already forecasts revids by interpolation over page ids (-21 KB) and timestamps from the slope of the last 9 records above a rank edge | -0.03 (0 to -0.08) | 0.4 | CPU only, H2 at STOP=0.8 (minutes) | per-field cost table |
| T7 | Transformer in the gate zone: let the transformer code the census metadata block (9.3 MB of stream at 1.22 bits per byte) or a dedicated small frozen model for it | -0.08 (-0.2 to +0.05) | 0.25 | package rebuild (gate mask) + bf16 fine-tune 20 H100-h; +1.9% run time | H1 with the gate mask lifted on the census block: needs < 1.0 bits per byte there |
| T8 | Architecture at equal time and bytes (author: width, depth, bit budget never tuned; window 2560 gave -13 KB at 39% for +5.5% instructions). zmix and our fx2 runs both measured the size axis as flat | -0.1 (0 to -0.4) | 0.2 | 8 bf16 arms x 100 epochs = 100 to 200 H100-h, then QAT for the winner | H1 at 32 epochs from the b3 state with function-preserving widening, ranked at equal S |
| T9 | SEMCACHE as an input of the transformer (author's open item): feed the kNN distribution as a channel and fine-tune | -0.2 (-0.5 to +0.1) | 0.15 | SEMCACHE on GPU or a 500 MB dump of its outputs from the coder, then bf16 + QAT | dump SEMCACHE outputs for 10% of the stream; fit a 2-input logistic mix offline first |
| T10 | SEMCACHE and mixer tuning by replay (neighbours 32, memory size, thresholds, end stages; mixer rates) | -0.04 (0 to -0.1) | 0.4 | H2 runs, 5 h each, many in parallel | H2 at 10% |
| T11 | Exact speed work, spent on window 2560 or more SEMCACHE neighbours (fx2: mixer / fxcm prefetch -5 to -8%; neif already tuned prefetch for Zen) | -0.03 (0 to -0.06) | 0.4 | CPU profile + H2 | profile first: go if a non-transformer component takes > 15% |
| T12 | Weight container coder: context mixing over width, tensor kind and neighbours | -0.01 (0 to -0.02) | 0.9 | none | done: -0.04 to -0.16% of the int4 bytes (untuned), `wexp.cpp` |
| T13 | Distillation from a larger or longer-trained teacher into the QAT student | 0 (-0.2 to +0.1) | 0.1 | 40+ H100-h | not first: no gain on fx2 at 8 to 16 epochs |

Sum of central estimates: -1.6 MB if all were independent and all landed; weighted by certainty about -0.75 MB.
T1 to T3 share one mechanism (the quantization gap) and are not additive beyond about -1.2 MB together.

Not on the list, with reasons: more bf16 epochs (author: nothing after the first 100 of 600; b3 stayed flat for 370
epochs), online adaptation of the transformer (measured on fx2: 0.02 MB; neif's fast-weight head already takes
-71 KB), fewer weight levels or ternary (lost on fx2; zmix rejected it too), packer / link / dictionary coding
(already beyond what we found on fx2), replacing the word dictionary (lost on fx2).

## 4. Order of work

1. Finish the probe package, then the full package (H1 data). In parallel: reference `read6` curve (H2 timing).
2. H1 reproduction of 1.4051 from the shipped container (the gate for all training numbers).
3. T1(a) gate, 8 and 16 epochs, full stream; in the same sweep one T2 arm (lambda x 1.33) and one T3 arm.
4. CPU track, independent of GPUs: per-field cost tables (T5, T6), time profile (T11), size map.
5. First new container -> H2 pass-through at 10% -> rescale every estimate in Sec. 3.
6. Decide the long QAT run (T1 b or c) from the 16-epoch slopes; BITLSTM (T4) only for the final transformer.

## 5. State of half-done work

- Weight coding (old task 5): measured, not implemented. A context-mixing coder would save at most about 6 KB per
  copy before its own decoder code; nothing to continue unless T3 changes the alphabet (then `wexp.cpp` is the place
  to price a 31-level model).
- Probe package job and `ref_read6` job: running at hand-over; see the job table in the hand-back report.
- Full-enwik9 run of the reference build (49 h, 1 core, 10 GiB): not submitted; it needs a partition without the 24 h
  limit (P2, or `low` with the user's permission).
