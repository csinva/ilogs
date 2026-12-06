# ilogs: design of the next fine-tuning run (speed through the fine-tune, learned speculation, code co-design)

Written 2026-12-06 ET by a Claude Fable 5.2 agent. Read-only on the repo; all scratch code and results are in this directory
(`research/spec_finetune/`). Every number is tagged **[M]** measured here, **[R]**
taken from report 01b / 02, or **[E]** estimate.

## 0. Summary

- **What was measured here** (5 single-GPU srun jobs, 33 GPU-minutes in total, plus CPU analyses; [Sec. 2](#sec-2)):
  the base and pilot models' per-token probabilities on 2.5M tokens, the n-gram drafter replayed per position, three
  draft heads trained for 8 to 10 minutes each, unhealed layer-drop and local-window probes, a Jacobi probe, log-specific
  BPE merges and vocabulary coverage. A policy simulator (`sim.py`) turns these arrays into rounds, rows and side-info bits.
- **Rounds are bounded by surprises, and most surprises are intrinsic.** On PairLogsLong the pilot model's top-1 is right
  on 80.8% of tokens; the 19.2% it misses carry 89.8% of the bits [M]. With exact acceptance, the shipped n-gram drafter
  advances 2.85 tokens per round (k = 8), a drafter equal to the model's own top-1 3.96, and an oracle choice between the
  two 5.11 (6.53 at k = 16) [M]. So a learned drafter can cut rounds by at most 1.8x to 2.3x on agent logs.
- **An attention-free head on the last hidden state does not get there.** A 30M-parameter recurrent MLP head (Hydra /
  ReDrafter style, 34M training tokens) reaches 44% top-1 at depth 1 against the model's 81%, and adds only 5% to 8% tokens
  per round on top of the n-gram [M]. A first probe of the same head with a slim attention memory reached 36.5% in 1,780
  steps and was still improving, so it is inconclusive ([Sec. 2.4](#sec-2-4)). About 60% at depth 1 is needed for 1.3x.
  The head is therefore a gated bet: settle it with a 0.4 node-hour bake-off before any large run.
- **The largest sure win needs no training:** stop drafting when the calibrated cumulative confidence falls below about
  0.05 to 0.15 and raise k to 16. Rows per round fall from 8.3 to 5.6 at more tokens per round: 1.17x faster unzip with
  the n-gram alone and 1.24x to 1.30x with even the weak head, bytes unchanged [M simulated, with the row cost measured
  in job 2655898].
- **Side information is not near-free.** An explicit accept length costs 31% to 45% of the stream as written, and still
  2% to 6% (PairLogsLong) or 8% to 18% (validation mix) after conditioning the token code on it; it only saves rows, which
  the free confidence rule already does [M]. Signalling a branch index or a correction is the same thing as coding that
  token under the draft distribution q instead of the model's p, at an excess of log2 p(x)/q(x) bits; with the probed head
  that is far too expensive (2x fewer rounds for +88% bytes) [M]. Recommendation: keep exact acceptance and a zero-bit
  co-design (header hints, a cost-model stop rule, zip-side simulation for cuts), and re-evaluate q-coding ("bridging")
  with the simulator once a head with q close to p exists ([Sec. 5](#sec-5)).
- **For the KV-bound step, restrict attention rather than drop layers.** Unhealed, on the pilot: dropping 4 layers costs
  +32% bits at best and 8 layers +121%, while giving every second layer a 512-token window plus the 4 sink tokens costs
  +15% and removes 44% of the KV reads at 8,192 tokens (1.41x per step [E from Table 9 of report 01b]) [M]. Healing is
  untested; it is the second experiment.
- **Log-specific tokens:** 4,096 BPE merges learned on the corpus on top of Qwen3 ids remove 28% of the tokens of
  PairLogsLong (not a training source) and 30% of the validation mix [M]. Zip scales with tokens (1.40x [E]); speculative
  unzip gains less (1.3x [E]) because the removed tokens were the easy ones: draft misses fall only 7% [M].
- **Budget:** de-risking experiments 2.3 node-hours, main run 4 to 7, head 0.5 to 1, checks 0.3; about 8 to 11 node-hours
  in total, above the 4 node-hour approval threshold of `AGENTS.md` ([Sec. 7](#sec-7), [Sec. 8](#sec-8)).

<a id="sec-1"></a>
## 1. Constraints checked in the code

- **Exactness.** `ilogs/vllm_coder.py`: compressed size is the model's cross-entropy; zip codes each segment from one
  prefill, unzip decodes token by token. Losslessness needs bit-identical logits for a row whether it is computed in a
  prefill, alone in a decode step, or as one of 1 + k verify rows. This comes from vLLM's batch-invariant mode
  (`VLLM_BATCH_INVARIANT=1`), within one vLLM version, GPU type, model and engine config; `fingerprint()` hashes the
  config into the header. The CDF is built from the logits with elementwise IEEE operations and exact integer sums
  (`cdf_rows`, `fused_cdf.py`), and the GPU range decoder repeats the C decoder's float64 arithmetic (`gpu_range.py`).
- **Drafts are outside the format.** `apply_spec_gpu` takes a draft only if the code value lies inside the draft token's
  interval, which is the decode test itself. So the drafter may be non-deterministic (the GPU n-gram tables are direct
  mapped and racy by design, `gpu_draft.py`). Consequence for every proposal below:
  - a learned drafter under exact acceptance may use any kernels, FP8, its own small KV cache: **no determinism needed**;
  - anything that puts drafter-dependent symbols into the stream (accept lengths that are obeyed, q-coded tokens) makes the
    drafter, its kernels and the round boundaries part of the format. The batch-scope n-gram tables could then not be
    used as they are (their content depends on scheduling across segments).
- **Which hidden state a head can read.** A round's forward has rows 0..k; row a (after a accepted drafts) gives the
  distribution from which the bonus token x_t is decoded. The newest valid hidden state is therefore h_{t-1}, and x_t is
  known. A head must predict x_{t+1}, x_{t+2}, ... from (h_{t-1}, x_t): the EAGLE / Hydra / DeepSeek MTP setting, not
  Medusa's (whose heads do not see x_t).
- **Where the time goes [R]** (report 01b Tables 1, 2, 9): plain decoding costs 1.9 ms + 10 us per row + KV bytes / 3.2
  TB/s per step. Late in an 8,192-token speculative run attention is 71% to 74% of kernel time, FP8 linears 11% to 13%,
  the LM head 2% to 3%, norms 6% to 7%, the coder's own kernels 1%, other (mostly its PyTorch work on the logits) 6%. At
  512 tokens: linears 35%, attention 17% to 20%, norms 18%, LM head 7%, other 18%, and 32% of the wall time is host time.
  Zip: linears 50% to 60%, attention 7% to 22%, LM head 9% to 10%, other 13% to 15%.
- **Rows are not free.** Job 2655898 (v1 coder, PairLogsLong, 8,192 tokens): spec8 0.386 ms per round at 7.1 draft rows,
  spec16 0.474 ms at 13.2, plain 0.228 ms per token [R, recomputed]. So a round costs c0 (1 + 0.05 per draft row) with
  c0 = 0.285 ms, and a plain step 0.80 c0. All "rel. time" columns below use this model [E]; v3 removed host waits, so
  the per-row share should be re-measured (experiment E0).
- **Training** (`ilogs/finetune/`): units of [EOS] + segment packed in 16,512-token rows, frozen bf16 trunk, LoRA rank 64,
  FA4 varlen custom ops, quack fused CE, 77.1K tokens/s per GPU on 8 H100 (42.3% MFU), 2.2B tokens per node-hour [R].
  From the model shape: 4 N_linear = 1.76 GFLOP, LM head and CE 0.62, attention about 2.8 (mean context 4,097), so about
  5.3 GFLOP per token; attention is half of it.

<a id="sec-2"></a>
## 2. Measurements made for this design

Models: Qwen3-0.6B-Base and the round 2 pilot (`/data20/chandan.singh/runs/lp03_ft/pilot_2656298/merged`; the round 3
pilot has no merged checkpoint yet). HF transformers in bf16, not the bit-exact vLLM path: statistics only. Data: the
first 2 PairLogsLong sessions, whole and minified (1,267,164 tokens, 156 segments of 8,192; report 01b uses their first
1 MB), the first 2 enwik8 1 MB slices (536,433 tokens), and "valmix": validation documents of 8 corpus sources (717,457
tokens). Jobs 2657265, 2657405, 2657479, 2657482 (P4, 1 GPU each).

<a id="tab-1"></a>
**Table 1.** Base and pilot model, per token [M]. Ratio is 8 x bytes / model bits (HF bf16), not a coder run.

| set | model | bits per token | ratio | top-1 right | top-2 right |
|---|---|---|---|---|---|
| PairLogsLong (2 sessions) | base | 1.415 | 17.41 | 79.6% | 84.6% |
| | pilot | 1.285 | 19.17 | 80.8% | 85.9% |
| valmix | base | 2.010 | 11.99 | 71.0% | 77.2% |
| | pilot | 1.572 | 15.34 | 75.8% | 81.6% |
| enwik8 (2 x 1 MB) | base | 2.964 | 10.06 | 56.8% | 67.2% |
| | pilot | 3.107 | 9.59 | 55.3% | 65.8% |

Fine-tuning raises "draftability" with the ratio: top-1 +1.2 points on PairLogsLong, +4.8 on valmix. The pilot's top-1
misses hold 89.8% (PairLogsLong), 89.5% (valmix) and 90.1% (enwik8) of the bits.

<a id="sec-2-1"></a>
### 2.1 Ceilings for exact acceptance

<a id="tab-2"></a>
**Table 2.** Tokens per round under exact acceptance, simulated per position with teacher forcing (`sim.py`), pilot model
[M]. n-gram: orders 32..1, lockstep batch scope, most recent occurrence, chained (3% to 10% above the shipped copy rule:
2.85 here against 2.56 in `spec_sim` on the 1 MB cut). "model top-1": a drafter that always proposes the model's own
top-1 (the limit of a head trained to imitate p). "oracle union": right when either is right (the limit of a perfect
selector). Rel. time = rounds x (1 + 0.05 x draft rows) / tokens; plain decoding is 0.80.

| drafter | PairLogsLong tok/round | rel. time | valmix tok/round | rel. time | enwik8 tok/round | rel. time |
|---|---|---|---|---|---|---|
| n-gram, k 8 (shipped rule) | 2.85 | 0.479 | 2.19 | 0.607 | 1.36 | 0.966 |
| n-gram, k 16 | 3.11 | 0.542 | 2.30 | 0.690 | 1.36 | 1.121 |
| model top-1, k 8 | 3.96 | 0.353 | 3.40 | 0.412 | 2.18 | 0.643 |
| model top-1, k 16 | 4.61 | 0.390 | 3.79 | 0.475 | 2.22 | 0.809 |
| oracle union, k 8 | 5.11 | 0.274 | 3.94 | 0.355 | 2.30 | 0.607 |
| oracle union, k 16 | 6.53 | 0.276 | 4.57 | 0.394 | 2.37 | 0.760 |

Reading: the n-gram and the model are complementary (the union is 29% above the model alone on PairLogsLong); the
ceiling for a learned drafter combined with the n-gram is 1.8x (k 8) to 2.1x (k 16 against n-gram k 16) fewer rounds on
agent logs and 1.7x on enwik8. The round after a miss is the weak spot: after an n-gram miss the n-gram's next first
draft is right 37.5% of the time, the model's top-1 68.4% (PairLogsLong; 26.0% and 60.3% on valmix) [M].

<a id="sec-2-2"></a>
### 2.2 Stop rule (no training, bytes unchanged)

<a id="tab-3"></a>
**Table 3.** Drafting stops when the product of calibrated per-position confidences falls below a threshold (n-gram:
accuracy of its match order; head: binned confidence). "hybrid": per position, whichever of n-gram and the MLP head of
[Sec. 2.3](#sec-2-3) has the higher calibrated confidence [M simulated; speed-up from the row-cost model, E].

| policy | PairLogsLong tok/round | rows/round | speed-up vs n-gram k 8 | valmix speed-up | enwik8 speed-up |
|---|---|---|---|---|---|
| n-gram k 8 (shipped) | 2.85 | 8.31 | 1.00x | 1.00x | 1.00x (0.83x of plain) |
| n-gram k 16, stop < 0.05 | 3.01 | 5.60 | 1.17x | 1.17x | 1.18x |
| hybrid k 8, no stop | 3.07 | 8.99 | 1.05x | 1.07x | 0.95x |
| hybrid k 16, stop < 0.05 | 3.29 | 6.47 | 1.24x | 1.29x | 1.20x |
| hybrid k 16, stop < 0.15 | 3.15 | 5.07 | 1.25x | 1.30x | 1.18x |

The threshold follows from the cost model: one more draft row costs 0.05 c0 and pays a round's share with the probability
that the whole prefix is accepted, so drafting should continue while that probability exceeds about 0.05 x (tokens per
round) = 0.05 to 0.15. On enwik8 the rule brings speculation from 0.83x to 1.0x of plain decoding, which is what
spec-hint was meant to fix. Caveat: it needs vLLM to run a per-request number of draft rows (today padded rows are
skipped by the coder; whether the forward skips them must be checked, E0).

<a id="sec-2-3"></a>
### 2.3 Attention-free draft head (negative result)

Head: state s0 = W h_{t-1}; per draft step s = s + W_e E(previous token), two residual MLP blocks (width 1,536, hidden
4,096), output through the frozen tied LM head; 29.9M parameters; cross-entropy to the true token at depths 1 to 6 with
the head's own states and true tokens as inputs (which is the inference condition under exact acceptance, so there is
no exposure bias in the token inputs).

<a id="tab-4"></a>
**Table 4.** Draft head probes on the frozen pilot trunk [M]. Top-1 by depth is teacher-forced on PairLogsLong / valmix /
enwik8; the model's own top-1 is 80.8% / 75.8% / 55.3%.

| head | training | depth 1 top-1 | depth 2 | depth 4 | depth 8 | bits at depth 1 (model: 1.29 / 1.57 / 3.11) |
|---|---|---|---|---|---|---|
| recurrent MLP, full vocabulary | 3.1M tokens reused 3.5x, 5 min (overfit: train loss 1.0 nat) | 41.1 / 42.1 / 15.0% | 30.4 / 34.9 / 10.7% | 26.8 / 31.6 / 8.7% | 23.6 / 27.1 / 7.3% | 5.92 / 5.80 / 10.5 |
| recurrent MLP, 32,768 tokens + escape | stream of 33.8M fresh tokens, 8.5 min, 6,060 steps | 44.1 / 44.2 / 15.5% | 33.1 / 37.4 / 12.7% | 29.9 / 35.2 / 11.8% | 27.8 / 32.0 / 10.6% | 4.74 / 4.81 / 8.81 |
| + slim attention memory (8 x 64), 34.1M parameters | stream of 24.8M tokens, 8.3 min, 1,780 steps (undertrained: loss 3.3 to 3.9 nats and falling) | 36.5 / 36.2 / 11.8% | 29.0 / 31.3 / 9.8% | 26.7 / 29.3 / 8.2% | 20.2 / 20.2 / 5.4% | 5.40 / 5.61 / 9.47 |

Tenfold more data moved depth-1 accuracy by 3 points, so the limit is the architecture: h_{t-1} was computed to predict
x_t, and what follows x_t (often a copy from the context keyed on x_t) needs attention with x_t in the query. Used alone
the head gives 1.63 tokens per round on PairLogsLong; with the oracle union 3.51 against 2.85 for the n-gram, with a
calibrated selector 3.07 [M].

<a id="sec-2-4"></a>
### 2.4 Slim attention memory (probe 4)

The MLP head cannot look anything up, so the same head was given one attention read per draft step over a memory of
verified positions: key from (h_g, x_g), value from (h_g, x_g, x_{g+1}), 8 heads x 64 dimensions (2 KB of KV per token,
1.8% of the trunk's 114.7 KB), chains started at every position (`probe4.py`). In the time available it ran 1,780
optimizer steps against 6,060 for the MLP head (each step also recomputes the memory for 8 segments) and ended at 36.5%
depth-1 top-1 on PairLogsLong with the training loss still falling (3.3 to 3.9 nats against 2.2 to 2.5 for the MLP head
at its end) [M]. With the calibrated selector it gives 2.97 tokens per round at k = 8 (MLP head 3.07, n-gram 2.85). So
this probe does not show that the memory helps, and it does not show that it cannot: at equal steps it was behind the
MLP head, which may be the learning rate, the correlated batches (4 steps on the same 8 segments), or a real limit.
What the three probes do establish is that a head fitted for minutes on a frozen trunk stays near 40%, far from the
model's 81%, and that this number, not the code design, decides the speculative line. From [Table 2](#tab-2) and
[Table 3](#tab-3), tokens per round grow from +8% at 44% depth-1 accuracy to +79% at the model's own accuracy with a
perfect selector, so roughly 60% is needed for a 1.3x gain over the n-gram [E].

<a id="sec-2-5"></a>
### 2.5 Jacobi carry (negative result)

Idea: after a miss, reuse the predictions of the rows behind the miss (already computed, with one wrong input token) as
the next round's drafts. Measured with a tree-masked forward on 7,200 n-gram miss events of PairLogsLong (control rows
with true tokens agree with the plain forward's top-1 on 96%): the carried draft is right 19% at depth 1 and 10% to 16%
after, against 37.5% to 50% for a fresh n-gram draft; expected accepted length 0.44 against 1.28 [M]. Only an oracle
choice between the two would help (1.69). Dropped.

<a id="sec-2-6"></a>
### 2.6 Structure probes, unhealed

<a id="tab-5"></a>
**Table 5.** Pilot model with layers removed or attention restricted, no retraining, bits per token on 16 segments
(8 PairLogsLong, 8 valmix; reference 1.543) [M]. "sink 4": the first 4 positions of the segment stay visible.

| change | bits per token | change | KV reads at 8,192 [E] |
|---|---|---|---|
| drop 2 layers (best: 12-13) | 1.731 | +12% | -7% |
| drop 4 layers (best: 12-15) | 2.038 | +32% | -14% |
| drop 8 layers (best: 8-15) | 3.411 | +121% | -29% |
| drop 14 (every second) | 16.04 | +940% | -50% |
| all layers window 1,024, no sink | 4.319 | +180% | -75% |
| all layers window 1,024, sink 4 | 1.861 | +21% | -75% |
| every second layer window 1,024, sink 4 | 1.698 | +10% | -37% |
| every second layer window 512, sink 4 | 1.777 | +15% | -44% |
| every second layer window 128, sink 4 | 2.023 | +31% | -48% |
| 3 of 4 layers window 512, sink 4 | 1.942 | +26% | -66% |
| lower 14 layers window 512, sink 4 | 1.752 | +14% | -44% |
| upper 14 layers window 512, sink 4 | 2.062 | +34% | -44% |

Two findings. (a) Keeping the sink tokens visible accounts for most of slide-evict's loss in report 01b (+180% to +21%).
(b) At equal KV savings, local windows cost about a tenth of what dropping layers costs before healing, and the lower
layers tolerate them best.

<a id="sec-2-7"></a>
### 2.7 Tokens and vocabulary (CPU)

<a id="tab-6"></a>
**Table 6.** BPE merges learned on top of Qwen3 token ids on 17.6M training tokens of 41 sources (`cpu_tok.py`), applied
in order to held-out text: tokens remaining [M].

| merges added | train sample | valmix (41 sources) | PairLogsLong (not a source) | val swe_chat | val terminal_trials | FineWeb-Edu val | enwik8 |
|---|---|---|---|---|---|---|---|
| 256 | 85.0% | 84.9% | 83.8% | 90.9% | 78.3% | 94.8% | 94.4% |
| 1,024 | 77.0% | 78.1% | 77.8% | 85.5% | 72.7% | 91.9% | 92.4% |
| 4,096 | 67.8% | 70.5% | 71.6% | 80.2% | 64.4% | 88.3% | 89.9% |

On PairLogsLong the tokens removed by 4,096 merges were top-1 right for the pilot 90.6% of the time and held 10.1% of the
bits; counting a merged token as a miss when any part was, misses fall by 7.1% while tokens fall by 28.4% [M]. So merges
shorten zip and every KV read in proportion to tokens, but not the number of speculative rounds.

Vocabulary: 72,536 distinct tokens in the 17.6M-token sample; the 32,768 most frequent cover 98.86% of training tokens
but miss 2.79% of validation tokens (65,536: 0.77%; never seen in the sample: 0.59%) [M]. A hard cut with a plain
escape would cost about 0.4 bits per token, so vocabulary pruning needs the two-level head of [Sec. 3.3](#sec-3-3).

<a id="sec-3"></a>
## 3. Inference speed-ups obtained through the fine-tune

Per-step factors come from the kernel shares of report 01b Table 9 (`profile_est.py`): linears, norms and attention scale
with layers, attention with KV bytes, LM head + coder + 80% of "other" with vocabulary [E].

<a id="tab-7"></a>
**Table 7.** Estimated per-step speed-up by change (speculative unzip late in a run, and zip) [E], with what was measured
on the ratio side.

| change | unzip 8,192 | unzip 2,048 | unzip 512 | zip 8,192 | zip 512 | ratio |
|---|---|---|---|---|---|---|
| every second layer window 512 + sinks | 1.41x | 1.07x | 1.00x | 1.09x | 1.01x | unhealed +15% bits [M]; healed: unknown, target under 2% |
| 3 of 4 layers window 512 + sinks | 1.79x | 1.12x | 1.00x | 1.15x | 1.01x | unhealed +26% [M] |
| KV heads 8 to 4 (GQA merge) | 1.51x | 1.16x | 1.06x | 1.11x | 1.05x | not measured |
| 4,096 merged tokens, per step (shorter context) | 1.23x | 1.09x | 1.03x | 1.05x | 1.03x | about 0 [E] |
| ... and fewer steps | x1.08 (spec), x1.40 (plain) | same | same | x1.40 | x1.40 | |
| two-level head, 32,768 + escape | 1.06x | 1.13x | 1.14x | 1.18x | 1.24x | -0.3% to 0 [E] |
| drop 4 layers | 1.13x | 1.10x | 1.07x | 1.11x | 1.12x | unhealed +32% [M]; healed -3% to -6% [E] |
| drop 8 layers | 1.32x | 1.22x | 1.16x | 1.25x | 1.26x | unhealed +121% [M]; healed -8% to -15% [E] |

<a id="sec-3-1"></a>
### 3.1 Layers: prune attention reach, not depth

- Dropping layers is the expensive way to cut KV reads for this model: 28 narrow layers (d = 1,024) are all in use
  ([Table 5](#tab-5)). Report 01b's guess of -3% to -6% ratio for 20 layers looks optimistic; I would not spend the main
  run on it. Keep one 4-layer configuration in the healing experiment as the reference point, and consider it later for
  the MacBook target, where FLOPs rather than KV reads bind.
- **Local / global attention** (as Gemma 3 interleaves local and global layers): global layers keep full attention and
  the sink behaviour; local layers read a 512-token window plus the first 4 positions. This attacks the 72% of the
  8,192-token step directly, shortens training (attention FLOPs per token fall from about 2.8 to 1.6 GFLOP, so the same
  MFU gives about 1.25x tokens/s [E]), and it helps zip. Pattern to train: lower-biased, e.g. layers 0-13 local except
  every fourth, upper layers global; choose among 3 patterns in the healing experiment (E3).
  Engine: vLLM applies `sliding_window` per layer through `layer_types` (report 01b Sec. 6.5), but a window that keeps a
  prefix exists only in FlashAttention 4, which batch-invariant mode disables. So either (a) train local layers without
  sinks (the fine-tune may relearn where to park attention; a config in E3), or (b) put the 4 sink keys into the window
  by construction (not available in vLLM 0.31). The engine gate E1 checks round trip and step time before any training.
- **KV heads 8 to 4** (each KV head then serves 4 query heads): halves KV bytes in every layer and is a plain config
  change for vLLM, so it has no engine risk; the ratio cost after healing is unknown. One configuration in E3.
- Early exit and self-speculative layer skipping (LayerSkip, Draft&Verify, SWIFT, Kangaroo) do not fit: a draft token
  through E layers reads E/28 of the KV bytes, sequentially per draft token, so k drafts cost k E/28 of a round (4 drafts
  through 7 layers = one extra round), and per-token exits leave ragged KV state in a batched engine.

<a id="sec-3-2"></a>
### 3.2 Tokens: merges on top of the Qwen3 ids

- Implement as a deterministic post-pass over token ids (apply the M merges in learned order; invert by expanding), so
  the HF tokenizer is untouched and the merge table is hashed into the fingerprint. 4,096 merges at first; the curve is
  still falling (2,048: 74.9%, 4,096: 71.6% on PairLogsLong).
- Effect: zip time and KV length fall with tokens (28% on agent logs, 10% on prose). Speculative unzip: rounds -7%,
  KV per round -28%, about 1.3x at 8,192 tokens [E]. Plain unzip (short segments): 1.4x fewer steps. At a fixed
  8,192-token segment the context covers 40% more bytes, which should raise the ratio slightly; or keep bytes per segment
  and take the speed.
- dedup (v4) already removes long repeats; merges act on short frequent sequences, so the two overlap little, but the
  28% should be re-measured on v4's residual tokens.
- Context / KV pruning by token (dropping "unimportant" tokens from the cache) is not proposed: the model reads far
  context for copies, eviction must be decided identically by zip and unzip, and the local/global pattern gets the same
  saving with a rule that is trivially identical on both sides.

<a id="sec-3-3"></a>
### 3.3 Vocabulary: two-level head with a trained escape row

- Sort the vocabulary by corpus frequency and keep K = 32,768 (+ merged tokens) as the fast set. Add one output row
  ("escape") trained with cross-entropy to carry the summed probability of all other tokens. A row is coded as a
  (K + 1)-way symbol; on escape (2.8% of validation tokens) the remaining 119K logits are computed for that row only and
  the token is coded under their renormalised distribution. The total probability of a token equals the full softmax's
  up to the calibration of one scalar per row, so the ratio cost is small (target under 0.3%) [E].
- Effective width about 36K: LM head and CDF work fall 4.2x. Zip 1.18x to 1.24x, unzip 1.06x to 1.14x [E]; the draft
  head's own output layer uses the same 32,768 rows (4.6x cheaper per draft step).
- Training cost: one 1,024-vector, trained in the main run with a (K + 1)-way CE on a 2% subsample of positions.

<a id="sec-4"></a>
## 4. Learned speculation: what the literature offers and what fits

Fit is judged against three facts: the step is bound by KV reads shared by all rows of a request (a row costs 5% of a
round); acceptance is exact match with the true token, so the draft should predict the data, not imitate the model's
sampling distribution; the newest valid state is h_{t-1} plus the known token x_t.

| method | mechanism | fit |
|---|---|---|
| Blockwise parallel decoding (Stern 2018), Medusa | k independent heads on the last hidden state, tree verification | no: heads do not condition on x_t or on earlier drafts; accuracy falls fastest exactly where rounds start |
| Hydra, ReDrafter | heads conditioned on the drafted tokens (Hydra: MLP; ReDrafter: RNN from the LLM state, beam) | the right interface (state from h_{t-1}, one cheap step per token). Measured here without attention: 44% top-1 ([Table 4](#tab-4)) |
| EAGLE-1/2/3, HASS | one transformer layer autoregressing on (feature, token) pairs; EAGLE-2 dynamic tree from calibrated confidence; EAGLE-3 / HASS train on the head's own multi-step states | closest fit. Its attention reads a 1-layer KV over the context per draft step: k/28 of a round with the trunk's KV width. Use a slim KV (1 to 2 KB per token) so 8 steps cost about 1% to 2% of a round ([Sec. 6](#sec-6)) |
| MTP (DeepSeek-V3) | sequential modules (previous module state + embedding of the next token, one block, shared head), trained jointly at weight 0.3 then 0.1 | take the joint-training recipe: the trunk can be made "draftable" through the LoRA; test the NTP cost (E5) |
| Lookahead / Jacobi decoding, CLLM | reuse parallel guesses across iterations | measured: carried rows are right 19% after a miss, worse than the n-gram ([Sec. 2.5](#sec-2-5)); dropped |
| LayerSkip, Draft&Verify, SWIFT, Kangaroo | draft with a prefix of the layers | no: every draft token reads KV sequentially ([Sec. 3.1](#sec-3-1)) |
| REST, prompt lookup, SuffixDecoding | retrieval / suffix-tree drafts with frequency-based draft length | this is the existing n-gram drafter; take the adaptive draft length ([Table 3](#tab-3)) and feed its proposal to the head |
| SpecDec++, AdaEAGLE | learned stopping (predict acceptance) | take: calibrated confidence and the cost-model threshold |
| Sequoia, SpecInfer, EAGLE-2 trees | verify several branches per position | not now: needs tree masks, which batch-invariant vLLM does not offer, and the model's own top-2 adds only 5 points over top-1 ([Table 1](#tab-1)); under exact acceptance a branch index in the stream is q-coding ([Sec. 5.3](#sec-5-3)) |
| DistillSpec | distil the target into the draft (TVD) | not the objective here: acceptance is against the true token, so train on the data; p is at most a soft-label regulariser |

Choice: a **recurrent draft head (state from h_{t-1}, one cheap step per drafted token), fed with the n-gram proposal,
chain drafts, calibrated stop**, combined with the n-gram drafter by confidence. Whether it also gets a slim attention
memory, and whether the trunk must be trained jointly to make its hidden state "draftable" (the MTP route), is settled
by the bake-off E2 and by E5: the attention-free head on a frozen trunk failed (44%), and the first memory probe is
inconclusive. If neither reaches about 60% at depth 1, ship the stop rule and the n-gram only.

<a id="sec-5"></a>
## 5. Co-design of the code and the speculative model

<a id="sec-5-1"></a>
### 5.1 Cost model

Unzip time = sum over rounds of c0 (1 + 0.05 x draft rows) x (KV factor of the context). Exact acceptance gains
1 + a tokens per round, a = accepted drafts. With per-position accept probabilities pi_j the expected gain is
1 + sum_j prod_{i<=j} pi_i. Bits: zero. The reference exchange rate of the existing knobs: eq-rounds buys 31% less unzip
time for 3.7% ratio (8:1), segment length 4,096 to 2,048 buys 20% for 11% (2:1) [R]. A side-info scheme is interesting
only above about 8:1.

<a id="sec-5-2"></a>
### 5.2 Writing the accept length (rejected)

Zip knows a for every round. Coding a under the drafter's calibrated confidences costs
-sum_{j<=a} log2 c_j - log2(1 - c_{a+1}) bits per round. Measured ([Table 8](#tab-8)): 0.9 to 1.6 bits per round, 31% to
45% of the stream on agent logs, because the stream itself is only about 4 bits per round. If the token code is then
conditioned on the flags (an accepted draft needs no bits, a miss excludes the draft token) the net cost falls to 2% to 6%
on PairLogsLong and 8% to 18% on valmix. What it buys is rows only (8.3 to 3.7 per round: at most 1.20x), and the
drafter becomes part of the format. The confidence stop of [Table 3](#tab-3) gets 1.17x for zero bits and no format
change. An accept length obeyed by unzip is dominated.

<a id="tab-8"></a>
**Table 8.** Side information measured with the simulator, k = 8 [M]. "gross": accept-length bits as a share of the
stream; "net": after conditioning the token code on it.

| set | drafter | accept-length bits per round | gross | net | rows saved per round |
|---|---|---|---|---|---|
| PairLogsLong | n-gram | 1.63 | 44.5% | 5.9% | 8.31 to 3.67 |
| PairLogsLong | n-gram where order >= 8, else MLP head | 1.28 | 36.6% | 2.2% | 8.99 to 3.60 |
| valmix | n-gram | 1.33 | 38.7% | 17.5% | 7.60 to 3.04 |
| valmix | n-gram where order >= 8, else MLP head | 1.08 | 30.8% | 8.4% | 8.99 to 3.15 |
| enwik8 | n-gram | 0.93 | 22.1% | 14.8% | 7.19 to 2.27 |

<a id="sec-5-3"></a>
### 5.3 Branch index, corrections, "stop here": all are q-coding

A round ends because the input of the next row is unknown. The only way to continue past a miss inside one forward is
to give unzip the true token before the forward, from the stream. Whatever the syntax (a branch index in a draft tree, a
rank, a correction), the cheapest code for it is the token coded under the drafter's distribution q, and the token is
then not coded under p. So the general scheme is: **each token is coded either under p (exact, known only after a
forward) or under q (known before it)**, and the price of q-coding token x is

    Delta(x) = log2 p(x) - log2 q(x)   bits,

which zip can compute exactly. Bridging one miss saves about one round. With S bits and R rounds per file, bridging pays
against an exchange rate rho when Delta < S / (rho R): on PairLogsLong S/R = 1.285 x 3.1 = 4.0 bits, so Delta < 0.5 bits
at rho = 8 and < 2 bits at rho = 2.

Stream layout that needs no second coder: per round, unzip decodes the q-coded tokens speculatively before the forward
(snapshotting the range decoder: interval, code value, bit position, which `gpu_range` already holds per segment),
verifies, and rewinds to the snapshot after the last valid one if a verified draft missed earlier. Zip emits, per round,
the valid q-coded tokens and then the p-coded ones.

Which positions are bridged must be known to unzip:
- **Rule on the head's confidence** (bridge when c_j < tau): no flag bits. Measured with the MLP head: 5.16 tokens per
  round for +88% bytes (tau 0.3); about 5.2 excess bits per bridged token. Useless with this head.
- **Flag chosen by zip** (bridge the misses with Delta + flag cost below lambda), flags coded with contexts (depth,
  confidence decile): zip picks cheap bridges (the excess is even negative, -2.7%), but the flags cost 6.0% of the stream
  to bridge 1.2% of the tokens (about 6.7 bits per bridge), and 24% at lambda = 4 [M]. Rare events are expensive to flag.
- **Fixed stride** (q-code K - 1 tokens of every K, no verification, batches always full, zip fully parallel):
  +134% bytes at K = 2, +248% at K = 4 [M]. Rejected.

The data do contain the opportunity: at the pilot's top-1 misses the model itself pays 6.0 bits on average and even the
weak head is within 1 bit of it on 47% of them (median excess 1.29 bits) [M]. Exploiting it needs (a) a q close to p and
(b) a flag-free rule that predicts Delta. Both are properties of the head, so the head gets a second scalar output
trained to regress Delta (training has p and q at every position), and the rule becomes "bridge when the predicted
Delta < lambda and the draft would not be verified anyway". Decision rule after E2: adopt bridging only if `sim.py` on
the new head's arrays shows at least 1.3x fewer rounds for at most 3% bytes (13:1).

Cost of adopting it: the head, its kernels, the n-gram tables and the round boundaries enter the format (deterministic
segment-local drafter, batch-invariant kernels for q, the CDF built by `fused_cdf`), and zip must replay the rounds:
either the head at all positions and depths in parallel (about +45% zip compute at k = 8) or about 2,700 sequential waves
across all segments (+10% to 20%) [E].

<a id="sec-5-4"></a>
### 5.4 Recommended scheme

1. **Exact acceptance stays the only rule that touches correctness.** Bytes identical to v4.
2. **Zero-bit co-design from zip's knowledge:**
   - a 2-byte advisory header per file: speculation on or off, k, and the stop threshold, chosen by zip's simulator with
     the cost model (replaces spec-hint; removes the enwik8 loss). Wrong hints cost time, never correctness.
   - draft length per round from calibrated confidence and the threshold c_row/c0 x tokens per round ([Table 3](#tab-3)).
   - eq-rounds cuts computed with the hybrid drafter's simulated rounds, so batches stay full with the new drafter. Zip
     has the hidden states; for the cuts a proxy is enough (the model's own top-1 correctness, which zip already has,
     scaled by the head's measured agreement).
3. **Train the head for the acceptance metric** ([Sec. 6](#sec-6)), including a calibrated confidence and a Delta
   regressor, so that bridging can be switched on later as a labelled ratio-for-speed hyperparameter without retraining.

<a id="sec-6"></a>
## 6. How the speculative part should be trained

- **Inputs.** State s0 from h_{t-1} (final hidden after the norm, of the last verified row). Per draft step: embedding
  of the previous token (true token in training; equal to the draft while the chain is still accepted), embedding of
  the n-gram proposal for this position and of its match order (the head then learns when to trust the copy, and no
  separate selector is needed), and one read of a slim memory.
- **Slim memory (if E2 confirms it).** For every verified position g the head stores a key from (h_g, x_g) and a value from (h_g, x_g,
  x_{g+1}), 8 heads x 64 dimensions = 2 KB per token against the trunk's 114.7 KB. A draft step attends over the
  entries whose successor is decoded. Reading it for 8 draft steps costs about 14% of one trunk KV read at full length;
  with a 2,048-entry window, 4% at 8,192-token segments. It may run FP8 and non-deterministic kernels.
- **Targets.** The true tokens (hard labels), not the trunk's distribution: acceptance is equality with the truth.
  Output over the 32,768 fast tokens + escape (a token outside is a miss).
- **Unroll.** Chain started at every position of the packed row, D = 6 steps in training with the head's own states;
  inference runs to k = 16 (measured decay beyond depth 3 is shallow: 31%, 30%, 29%, 28% for the MLP head).
- **Loss matched to the metric.** Expected accepted length A = sum_j prod_{i<=j} q_i(x_i). Its gradient puts the weight
  w_i = sum_{j>=i} prod_{l<=j} q_l(x_l) on log q_i(x_i). Train with L = -sum_i (eps + sg[w_i]) log q_i(x_i), eps = 0.1
  (plain CE keeps a signal where the prefix is unlikely). Depth 1 gets the largest weight, which is where rounds are lost.
- **Start positions matched to deployment.** Rounds start after misses. Give half of the loss weight to chains that
  start at positions following an n-gram miss (the loader replays the C drafter per unit on CPU and passes a mask) or
  where the trunk's own token loss exceeds 1 bit.
- **Confidence and Delta.** One temperature per depth fitted on validation; a scalar head regressing
  Delta = log2 p(x)/q(x) (Huber loss), used only if bridging is adopted.
- **Chain, not tree.** Rows cost 5% of a round each, tree masks are not available in batch-invariant mode, and a second
  candidate at depth 1 is better spent as bits (bridging) if at all.
- **Draftable trunk.** Add the head's loss to the trunk's LoRA gradient at weight 0.1 (DeepSeek's final MTP weight) in
  the main run only if E5 shows it: at least +5 points of depth-1 accuracy for at most +0.2% NTP bits.
- **Combination with the n-gram at inference.** Per position take the proposal with the higher calibrated confidence
  (n-gram: by match order and source recency; head: its own), stop on the cumulative threshold, k up to 16.

<a id="sec-7"></a>
## 7. Training setup, MFU plan and budget

Reference: 5.3 GFLOP per token, 77.1K tokens/s per GPU, 2.2B tokens per node-hour at 42.3% MFU [R].

**Stage 0. De-risking experiments** ([Sec. 8](#sec-8)), 2.3 node-hours.

**Stage 1. Main run: trunk LoRA, one pass over 15B tokens** (the 10 to 20B of report 02's next steps), with whichever of
these passed Stage 0:
- attention pattern (local / global masks from step 0; LoRA rank 64 everywhere, rank 128 on q, k, v, o of local layers);
- merged tokens: new embedding rows as a small trainable matrix next to the frozen tied embedding. Input row initialised
  to the mean of its parts, output logit computed as a second small GEMM; loss = -logit_true + logaddexp(lse_frozen,
  lse_new), with the fused CE kernel returning its log-sum-exp (a 50-line extension of `kernels.py`). Rows trained at
  10x the LoRA learning rate for the first 500 steps;
- the escape row (K + 1)-way CE on 2% of positions;
- the draft head's loss on 12.5% of positions (post-miss positions oversampled), weight 0.1 into the LoRA if E5 passed,
  else head-only gradients.
- FLOPs and MFU: the head adds per sampled chain step 0.15 GFLOP (MLP) + 0.13 (32,768-row output layer, forward and
  backward) + a slim attention pass over the row (under 1% of the trunk's attention), so 6 steps on 12.5% of positions add
  0.22 GFLOP per token (+4%), all dense GEMMs: MFU should not fall if the head's CE goes through the same quack kernel
  in one call over [positions x depth] and the chain is unrolled inside the compiled graph with static shapes (shifted
  views of the embedding tensor, no gathers). Local layers remove 1.2 GFLOP of attention per token; FA4 has the window +
  prefix mask, so those layers stay on FA4. Count the true (q, kv) pairs and the head in the MFU formula. Target: at
  least 42% MFU and 85K to 95K tokens/s per GPU [E]; profile 3 steps as every run does.
- Cost: 15B Qwen3 tokens are 10.7B merged tokens; at 2.2B x 1.2 per node-hour about **4.1 node-hours**; without merges
  and local layers 6.8.

**Stage 2. Head on the frozen final trunk, 2 to 3B tokens.** Trunk forward only (2.1 GFLOP per token, no activations kept,
B 6 rows per GPU), head on 50% of positions x 6 steps (0.9 GFLOP per token): about 3.0 GFLOP per token, 135K tokens/s per
GPU at 42% MFU, 3.9B tokens per node-hour [E]: **0.5 to 0.8 node-hours**. Staged after Stage 1 because the head must be
fitted to the final hidden states; if joint training was used, this stage is a short polish.

**Stage 3. Checks in the real coder**, 0.3 node-hours: merged checkpoint in vLLM, round trip and sha256 on the 2-input
subsets, unzip and zip timing at 512 / 2,048 / 8,192 with the new drafter against v4 in the same job (AGENTS.md rules),
then the full 1 MB benchmark.

Layer-drop distillation, if ever run: train the student on the data with plain CE (the target is the data's
cross-entropy, and 128B tokens are available), optionally plus an MSE on the final hidden state against the full model on
10% of positions (the LM head is shared, so matching hidden states matches logits without any vocabulary-sized op).
Teacher forward adds 2.1 GFLOP per token; not in the budget.

| stage | what | node-hours [E] |
|---|---|---|
| 0 | experiments E0 to E5 | 2.3 |
| 1 | main run, 15B tokens | 4.1 to 6.8 |
| 2 | head, 2 to 3B tokens | 0.5 to 0.8 |
| 3 | coder checks and benchmark | 0.3 |
| | total | 7.2 to 10.2 |

<a id="sec-8"></a>
## 8. Experiments, ranked by information per node-hour

| # | experiment | cost | decides | pass criterion |
|---|---|---|---|---|
| E0 | Confidence stop + k 16 in the real coder (n-gram only, order-based confidence), v4 at 8,192 and 2,048, 2-input subsets; also spec8 against spec16 for the v3 row cost | 1 GPU, 30 min (0.06 node-h) | the row-cost model behind every estimate here; whether vLLM runs per-request draft lengths; ships a 1.1x to 1.17x gain with identical bytes | measured speed-up within 5 points of [Table 3](#tab-3) |
| E1 | Engine gate for local / global: pilot checkpoint with `layer_types` alternating (window 512), no training; round trip, ms per step at 8,192 | 1 GPU, 20 min (0.04) | whether windows reduce KV reads in batch-invariant vLLM and stay exact; with or without sinks | round trip passes; step at least 1.3x faster |
| E2 | Head bake-off on the frozen pilot: (a) MLP (reference, 44%), (b) + slim memory with a tuned learning rate and shuffled batches, (c) + n-gram proposal input, (d) + accept-weighted loss and post-miss starts; 150M streamed tokens each (5x the probes here); evaluate with `sim.py` (tokens per round, rel. time, bridging curve) on PairLogsLong, SWE-chat, valmix, enwik8 | 4 x 1 GPU x 45 min (0.4) | the head architecture; whether a learned head is worth shipping; whether bridging is worth a format change | depth-1 top-1 at least 60%, hybrid at least 1.3x over n-gram + stop; bridging: 1.3x fewer rounds for at most 3% bytes |
| E3 | Healing: LoRA, 300M tokens each from the pilot: continue (reference), odd layers window 512 with sinks, the same without sinks, lower-biased local pattern, KV heads 8 to 4, drop layers 12-15 | 6 x 1 GPU x 70 min (0.9) | which structural change enters the main run | at most 2% ratio loss on the report 01 agent-log sets for at least 1.4x per step |
| E4 | Merged tokens: 4,096 merges, embedding init as in Stage 1, 300M-token equivalent against the reference of E3 | 1 GPU x 70 min + CPU retokenisation (0.15) | whether bits per byte hold with the new tokens; token count on v4's residual | ratio change at least -0.5% |
| E5 | Joint head loss into the LoRA: weight 0, 0.1, 0.3; 300M tokens each | 3 x 1 GPU x 80 min (0.5) | joint or staged; the fallback if E2's best frozen-trunk head stays under 55% | +5 points depth-1 accuracy for at most +0.2% bits |

E0 and E1 first (0.1 node-hours together, no training). E2 next: it is the gate for the whole speculative line. E3 and
E4 can run on the same node side by side. E5 runs if E2 picks a head or if its best head is close (45% to 60%). Total
2.05 node-hours plus slack.

<a id="sec-9"></a>
## 9. Risks

- **Determinism.**
  - Exact acceptance: none added; the head is outside the format. Keep it that way in the first version.
  - Local windows: prefill and decode must apply the same window per layer bit-identically; report 01b ran sliding
    windows in zip only. E1 is the gate. FP8 KV failed for exactly this kind of asymmetry.
  - Two-level head: zip and unzip must slice the same rows and build the CDF from the same integers; the escape path
    renormalises over the remaining rows with the same block sums; the slice must be a batch-invariant GEMM.
  - Merges: a pure function of the token ids, applied before segmentation and dedup; the table goes into the fingerprint.
  - Bridging (if adopted): the head, its kernels, the drafter's tables and the round boundaries become format. The
    batch-scope n-gram tables are racy and scheduling dependent, so only a segment-local or strictly ordered scope can be
    used, which costs draft quality; vLLM preemption or chunked prefill must not change a segment's round sequence.
  - A fine-tuned model is a new format version in any case (FP8 quantisation at load is part of the fingerprint).
- **The head may not get close to the model's top-1.** Three probes gave 36% to 44% at depth 1. If neither a longer
  trained memory head nor joint training reaches about 60%, the learned head is worth about 1.05x to 1.1x over the stop
  rule and should be dropped; the plan then rests on E0, E3 and E4, which do not depend on it.
- **Healing may not recover the local / global pattern**, or only with sinks that the engine cannot provide. Fallbacks:
  KV heads 8 to 4, or the lower-layers-only pattern.
- **Cost model.** The 5% per row is from a v1 job; if rows are cheaper in v3 the stop rule gains less and longer drafts
  gain more. E0 measures it.
- **Simulator approximations.** HF bf16 instead of the exact engine; lockstep n-gram scope with chained one-step
  predictions (10% above `spec_sim`'s copy rule on tokens per round); in-sample confidence calibration; 2 PairLogsLong
  sessions. Relative comparisons are more reliable than absolute tokens per round.
- **General text.** Merges and the fast vocabulary are fitted to agent logs: enwik8 keeps 90% of its tokens and would see
  more escapes; check Loghub and enwik8 in E4 and keep FineWeb-Edu at 20%.
- **MFU.** The head adds small kernels and a second CE; if it is not fused into the compiled graph, tokens/s can fall by
  more than its 4% of FLOPs. Profile in E5 before the main run.

<a id="sec-10"></a>
## 10. Files

All in `research/spec_finetune/`:
`probe.py` (model statistics, MLP head on cached states, structure probes), `probe2.py` (MLP head, streamed data),
`probe3.py` (Jacobi carry), `probe4.py` (slim memory head), `sim.py` (policy simulator; `ONLY=cal` for the stop-rule
policies), `cpu_tok.py` (merges, vocabulary), `bpe_rounds.py`, `profile_est.py`; results in `out/` (probe.json,
tok.json, bpe_rounds.json, profile_est.json, merges.npy), `out2/` (probe.json, sim.json, sim_cal.json),
`out3/jacobi.json`, `out4/probe.json`; logs `*.log`. The per-token arrays (`arrays_*.npz`) were deleted to keep the home
disk small; each probe regenerates its arrays in 10 GPU-minutes, after which `sim.py` runs on CPU.

Computational cost of this study: 5 srun jobs at P4 on 1 H100 each (10.1, 1.5 failed, 10.8, 0.7 and 10.2 minutes; jobs
2657265, 2657383, 2657405, 2657479, 2657482), 33 GPU-minutes = 0.07 node-hours; CPU analyses on the login node (BPE 15 minutes on one core, simulator 3 to 4 minutes per run).
