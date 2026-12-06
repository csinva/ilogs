# cmix-neif 2.0: learning-based ideas beyond T1 to T3 (advisor notes, 2026-12-06)

Summary. Six learning-based directions are ranked below. Their central estimates sum to -0.85 MB of S if all land
and were additive; weighted by certainty they add about -0.25 to -0.3 MB to the plan's -0.75 MB (weighted). With
T1 to T3 at their central values the stacked central estimate is about -1.3 MB, so -1.87 MB needs T1 to T3 in their
upper range plus two of L1 to L3. I put the chance of reaching 2% near 0.2. Nothing here was run: read-only advice
from `notes/neif2_overview.md`, `notes/neif2_plan.md`, `notes/brainstorm_2026-12-06.md`, the neif2 README and
`training/tf/3_train` (chain configs, results, `rx3a.py`, `fakequant.py`), `src/semantic_cache.h`.

Units: MB of S, negative = better. 1 MB of S = 0.0219 bits per token at pass-through 0.75. GPU-h = one H100,
assumed equal to one RTX 5090 until measured: bf16 epoch 0.4 to 0.5 GPU-h (b2: 8 x 6.1 h / 100; b3: 0.37),
QAT epoch 1.0 eager (8 x 12.2 h / 96), about 0.25 if our compile fix carries over (4.6x on fx2), whole-stream
strict eval 0.4 GPU-h. "Certainty" = probability of at least half the central estimate.

## 1. One pricing rule that the plan does not use

The size axis is flat (zmix, our fx2 runs, 13 layers break-even). At an optimum that means the gross gain of 1% more
parameters equals its byte cost: 1% of 7.49 MB = 75 KB of S. So any training change worth "x% more effective
capacity" is worth about x% x 7.5 MB, and any idea should be asked how many percent of capacity it frees. It also
answers the time question: extra CPU time cannot be turned into bytes through a bigger model, because the bigger
model pays for itself only to break-even. Bytes of weights bind, not time.

## 2. Ranked list (top 6)

| # | idea | expected MB (range) | certainty | GPU-h | decode time risk | needs |
|---|---|---|---|---|---|---|
| L1 | Mixer-aware training: loss on a surrogate of the final mixed probability, not on the transformer alone | -0.25 (0 to -0.7) | 0.3 | gate 4; arm 40 to 60 bf16, then rides on the QAT run | none (weights only) | H1, H3 trace aligned to package rows, H2 to confirm |
| L2 | SEMCACHE-aware state: auxiliary retrieval loss on the last-layer state (and optionally a learned key projection) | -0.15 (+0.05 to -0.4) | 0.25 | gate 3 to 4; arm rides on bf16/QAT (+10% step time) | none for the loss; +0 time and about +50 KB of S if a learned 192x128 projection is stored | H1 (state dump), H2 for the real figure |
| L3 | Discrete polish of the int4 codes on the exact objective (stream loss + exact container bits), plus oscillation freezing in the QAT tail | -0.08 (0 to -0.25) | 0.35 | gate 2; full polish 20 to 40 | none | H1 only; gives a first new container for the H2 pass-through measurement |
| L4 | One long bf16 schedule with a real cool-down, as a population of 8 to 16 members (lr, accum, wd, seed), then QAT as its cool-down | -0.15 (0 to -0.5) | 0.25 | gate 4 (to 14 if ambiguous); 400 to 800 | none | H1 |
| L5 | Distillation from a wider in-sample teacher (d_model 384, about 37M parameters), KD term annealed to zero | -0.12 (+0.05 to -0.4) | 0.2 | proxy gate 2 to 4 (weak); teacher 150 to 300; student arm 60+ | none | H1 |
| L6 | Offline-trained end stages: BITLSTM with more zones and inputs, frozen SEMCACHE end stage, offline-fit mixer rates | -0.06 (-0.02 to -0.15) | 0.5 | gate 4; 10 to 30 | neutral or slightly negative | H3 trace of the final transformer |

Step 0 before any of them (2 to 3 GPU-h, forward passes only, H1): gap anatomy, Sec. 4.

### L1. Mixer-aware (complementary) training

- Why: the transformer is trained on its own cross entropy, with PPMd as an input and a prior-logit head, so it
  already complements PPMd. It does not know about the match models, fxcm, the fast-weight head, SEMCACHE (-730 KB)
  or the mixer cascade. Pass-through 0.75 says a quarter of its marginal gain is absorbed by them. The gradient of
  the mixed loss is near zero where the others already decide the bit, so capacity moves to tokens that count.
  By Sec. 1, freeing 3 to 5% of effective capacity is -0.2 to -0.4 MB.
- How: the TRAIN_MODE=5 trace has per bit the 39 BITLSTM inputs, the final-mixer output and the coded bit. Dump per
  bit the stretch of a "rest of ensemble" probability (the mix without the transformer inputs; needs one small dev
  switch) or use the trace inputs directly. Surrogate loss per bit: -log sigmoid(w_c . [st(p_tf,bit), st(q_rest,bit),
  SEMCACHE logit, ...]) with a few context-selected weight rows fit offline; p_tf,bit comes from the model's byte
  distribution (differentiable). T2's second arm (per-token weights) is the zero-order version of this.
- Risks: the experts behind the transformer are online and partly keyed on it (SEMCACHE keys, fast-weight head), so
  the dump goes stale as weights move: refresh once. The gain is second order if pass-through is uniform over tokens.
- Gate (4 GPU-h): (1) no training: on a 10% trace slice, histogram of loss mass by per-token pass-through (coded cost
  against transformer cost); dead if < 15% of the transformer's loss mass sits on tokens with pass-through < 0.4.
  (2) 4 bf16 epochs from `b3_e0400` at low lr, CE against surrogate loss, both scored through the frozen surrogate
  on a fixed 1/16 page set; go if the surrogate-mixed gain is >= 0.002 bits per token.

### L2. SEMCACHE-aware state

- Why: the key is the 192-value state the last MLP reads, mean-subtracted and projected by a fixed random +-1 matrix
  to 128 values (README 4.1). Nothing trained that state for retrieval. kNN-LM work with adapted keys reports clearly
  larger retrieval gains than with raw states; +20 to 50% of 730 KB is -0.15 to -0.35 MB, less whatever the
  auxiliary loss costs the main loss.
- How: (a) auxiliary loss on the last-layer state (positions with top-1 < 0.95 only): cosine at temperature 0.02
  against a memory bank of earlier states, target = same next byte, i.e. the kNN log loss itself; (b) cheaper: learn
  only the 192x128 projection (24.6K int8 values, about 25 KB per copy). T9 (SEMCACHE as an input) is the heavier
  cousin and stays below this.
- Gate (3 to 4 GPU-h): GPU emulation on 10% of the stream: dump states with H1, exact kNN with the shipped rule
  (32 neighbours, temperature 0.02, >= 1,024 back), interpolate with the transformer by a fitted logistic mix. It
  must first reproduce the order of the real gain (about 0.9% of text). Then fit the projection on a disjoint slice
  with the kNN loss. Dead if the interpolated gain grows by less than 15% relative.

### L3. Discrete polish and oscillation freezing

- Why: STE training leaves weights oscillating around rounding thresholds (Nagel et al. 2022: freezing them helps at
  3 to 4 bits). The shipped objective is exactly computable: strict loss + container bits. A greedy search over code
  flips (+-1) with gain estimate g.d + 0.5 F d^2 + lambda x delta bits, verified by line search per row block, works
  on the true discrete objective and needs no latent weights, so it runs on `shipped_strict.tch` today.
- Gate (2 GPU-h): gradient and Fisher at the integer point on one 1/16 page set, flips on the MLP matrices of two
  layers, strict eval on a different 1/16 set. Dead if < 0.0005 bits per token.
- Side use: the cheapest "container that differs by a known H1 amount" for the H2 pass-through measurement.

### L4. Long bf16 schedule

- Evidence against: b1 to b2 gave 0.0025 bits for 100 epochs (-0.11 MB before QAT); the author calls the later epochs
  useless; the lineage already holds more than 1,600 epochs (neif 1.0: 1,000 over four stream forms). Evidence for:
  on fx2 one long schedule beat restarts, and b3's 370 hot epochs were never cooled, so nobody knows what they hold.
- Gate (4 GPU-h): cosine cool of `b3_e0400` over 8 epochs. <= 1.3450 after only 8 epochs says the hot epochs did
  something and a long run pays; >= 1.350 is ambiguous, extend to 32 epochs (14 GPU-h); a 32-epoch cool that stops
  at 1.3450 kills L4. The cooled state is needed anyway as T1(c)'s start and as L5's same-size teacher (b2 itself is
  not published, only `b3_e0400`).
- Wall time: 1,000 epochs is 400 to 500 GPU-h, i.e. 17+ days as a single-GPU job. It needs 8-GPU DDP jobs (upstream
  recipe) or it is not on the table.

### L5. Distillation

- The brainstorm's argument (one-hot CE is the exact objective, a memorising teacher says nothing) stands, and fx2
  showed no gain with the bf16 parent as teacher at 8 to 16 QAT epochs. What is untested: a capacity-limited wider
  teacher. The student cannot memorise (30 Mbit of container against 685 Mbit of code), so about 96% of what it
  learns is structure a better model also has. Published LM distillation gains at fixed student size are 1 to 3% in
  short training and shrink toward zero at convergence; 0.3% here would be -0.2 MB.
- No cheap gate is decisive. Proxy (2 to 4 GPU-h): student d_model 128 from scratch on a fixed 1/16 page set, 30
  epochs, CE against CE + 0.5 KL to the cooled `b3` teacher. No gain there kills L5; a gain only licenses the
  150+ GPU-h teacher. Keep it behind L1 to L4.

### L6. Offline-trained end stages

- BITLSTM is worth -0.5 MB with 24.6K weights and must be retrained for any new transformer anyway (stale weights
  cost part of that). Extra with our compute: zone split of the "rest" zone, SEMCACHE end-stage features as frozen
  weights, mixer rates fit by replay. The author's own 48-cell figure (-11 KB net) bounds the cell axis.
- Gate (4 GPU-h): `tb_eval.py` on the existing trace: go if a variant gains >= 15 KB net of its weights.

## 3. Asked about, ranked below the top 6

- CPU time reallocation: no profile exists; from operation counts (about 12M int8 MACs per fed row x 544M rows) the
  transformer is probably 40 to 60% of the run, so it is the largest component, but Sec. 1 says freed time has no
  good buyer: +17% parameters costs +1.27 MB of S and needs -0.028 bits per token to break even; window 2560 gives
  about -35 KB for +5.5% instructions. Take the profile (T11), expect < 0.05 MB.
- GPTQ / AWQ / AdaRound as rounding rules: dominated by long QAT; only useful as the QAT start (saves epochs, not
  bytes). Learned step sizes are already in (`PerRowQuantize` is LSQ per row).
- Learned dictionary or token set jointly with the model: every arm needs new PPMd priors (4.75 CPU-h) and a
  retrain; replacing the dictionary lost on fx2. -0.1 (+0.2 to -0.4), certainty 0.15, 500+ GPU-h. Not now.
- Lattice (E8) weight quantization: theory says 0.65 dB, about 0.1 bit per weight at equal distortion (-0.2 MB),
  but QAT through a lattice and its kernels are a research project of their own.

## 4. What I think is mis-estimated in T1 to T13

1. The 3.66 MB "quantization gap" is not all recoverable. Part of it was bought on purpose by the size term:
   lambda sits at the exchange rate, and the container is at 3.18 bits per weight where plain int4 would be near
   3.6 to 3.8. That trade saved an estimated 1.0 to 1.4 MB of S and knowingly paid perhaps 0.3 to 0.8 MB of code.
   The gap also contains int8 activations and the 16-epoch difference between b2 (cooled, 1.3450) and the QAT start
   (b3 hot, 1.3774). Step 0 (2 to 3 GPU-h): strict eval of the shipped weights with activation quantization off;
   numpy entropy of `b3_e0400` rounded to int4 with the same row rule against 3.18. I would cut T1 to -0.45.
2. "QAT is still falling at the end" (1.4343 / 1.4198 / 1.4095) is the cosine schedule, not unfinished training:
   any annealed run falls until its last epoch. The real support for T1 is fx2's continued-QAT result (16% of the
   gap in 16 epochs), which here is -0.44 MB of S at pass-through 0.75.
3. The fp32 stage (lr 1e-7 to 1e-15) trains nothing; 1.4095 to 1.4051 is fake-quant eval against strict eval. Compare
   new QAT arms strict to strict only.
4. T1(b)'s "2 nodes for 1 to 2 days" assumes a 16-GPU DDP job. As single-GPU jobs, 300 QAT epochs are 12 days eager
   and 3 days compiled. The compile fix is a precondition, not an option.
5. T2 arm 1 (lambda / p) is a second-order change near an optimum: expect -0.02 to -0.05, not a large share of
   -0.15. Its second arm is L1's zero-order form and carries most of T2's value.
6. T8's gate (32 epochs after function-preserving widening) is biased against the wider arm (fx2: rerank at >= 64
   epochs). By Sec. 1 both directions break even; a smaller model is as likely to win as a larger one.
7. T4 is not optional: a new transformer with stale BITLSTM weights loses part of -0.5 MB. Budget the trace
   (18.5 CPU-h, 278 GB) into every final candidate.
8. T13 stays low, but for the wider-teacher form the range should be -0.4 to +0.05, not -0.2 to +0.1.

## 5. Suggested order

Step 0 gap anatomy -> L3 gate (also yields the H2 pass-through container) -> L4 gate (cooled b3, reused by T1(c)
and L5) -> L1 gate part 1 once a trace exists -> L2 gate -> decide the long run: T1(c) QAT from the cooled state
with L1's loss and L2's auxiliary term as arms. L5 and L6 last.

## Reproducibility

Prompt: "Read notes/neif2_overview.md, notes/neif2_plan.md, notes/brainstorm_2026-12-06.md in
/data/chandan.singh/misc/ilogs/research/hutter_prize, and in /data20/chandan.singh/hutter/ext/neif2/src: README.md
(Sec. 3.8, 4.1, 4.3, 5), training/README.md, training/tf/3_train/chain/*.json and chain/results/*.json,
training/tf/3_train/tree/{rx3a.py,fakequant.py,c1_rate_v2.py}, src/semantic_cache.h. Without running anything,
rank learning-based strategies beyond T1 to T3 for cmix-neif 2.0 with expected MB of S, GPU-hours, decode-time
risk, a falsifying experiment under 4 GPU-hours and the H1 dependency, and list mis-estimates in T1 to T13."
