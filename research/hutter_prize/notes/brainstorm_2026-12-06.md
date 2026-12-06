# Fable brainstorm, 2026-12-06 night: where the next 1.3 to 2.3 MB can come from

Summary. v1 is about -0.55 MB of S at pass-through 0.76 (-0.183 exact, -0.37 from 0.911606 -> 0.907005 nats/token), so
-1.45 to -2.45 MB more are needed for 2% to 3%. The largest lever left is more bf16 optimization of the same 6M model
(a power law through the 16 / 32 / 320-epoch scores predicts -0.69 MB at 640 epochs and -1.18 MB at 1280), then the
joint stream rebuild (-0.35 MB), then the bytes spent on the article order (0.43 MB paid, part of it recoverable).
Stacked central estimate: about -1.6 MB more, i.e. about -2.1 MB in total: 2% is reachable if everything lands, 3% is
not in sight. Two things were measured tonight on voyage-gpu-1 (no slurm job): online adaptation of the transformer
during compression gains at most 0.00027 nats/token (0.02 MB) even when all 5.9M parameters adapt, so that direction
is closed; and the running C64_6m continuation tracks 0.035 below W64_base12 on the same batches, i.e. about 0.883,
no better than 6m.tch, so a restart at lr 1e-3 buys nothing and longer training has to be one schedule from scratch.
Gates for tonight are in sweeps/b01.txt (6 runs, about 4 h on 6 GPUs).

Units: MB of S at pass-through 0.76 (1 MB = 0.0124 nats/token), negative = better. H100-h = hours of one H100.

## 1. Ranking

| # | direction | expected MB (range) | certainty | cost | gate tonight | decision rule |
|---|---|---|---|---|---|---|
| 1 | (a) more bf16 optimization of the same model: more epochs, more steps per epoch (smaller batch), low-lr tail | -0.8 (-0.3 to -1.2) | 0.55 | 66 to 132 H100-h bf16 + 39 H100-h QAT per candidate; 0 CPU | b01 gates A and B; W64_base12 (running) | Sec. 2 |
| 2 | (e) joint stream rebuild: wcl2a + timestamp residuals + interlanguage links equal to the title | -0.35 (-0.25 to -0.45) | 0.75 | PPMd priors 7.5 CPU-h; training shared with #1 | none needed (parts measured); build it | must be the data of the long run of #1 |
| 3 | (e2) article order bytes: 201 KB order file in the compressor + 224 KB of page-id deltas in the archive | -0.15 (0 to -0.35) | 0.3 | 15 CPU-h + 1 H100-h | CPU gate, Sec. 4 | go if the loss without reordering (or with an order computed in the compressor) is < 0.3 MB |
| 4 | (c) int4 gap (0.025 nats = 2.0 MB left): longer QAT, then a 31-level entropy-held grid as a second arm of the next full QAT | -0.2 (0 to -0.6) | 0.3 | q06 running; A/B = +39 H100-h | q06 (running) | Sec. 5 |
| 5 | (f) cmix side: mixer contexts, transformer lr, APM (replays running) | -0.1 (0 to -0.25) | 0.4 | CPU replays | running (ilhp01-mix-v1_*) | keep what a 5% replay shows, confirm on a full replay |
| 6 | (d) architecture at equal bytes (NAS round 1, 13 layers) | -0.1 (0 to -0.4) | 0.25 | 33 H100-h per round | n01, a01 (running) | notes/nas_plan.md; rerank winners at >= 64 epochs |
| 7 | seed selection (s09) | -0.1 (0 to -0.2) | 0.4 | 8 x 3.3 H100-h | s09 (queued) | fold into #1: every long run starts from the best of 4 to 8 seeds |
| 8 | (b) distillation from a larger or longer-trained teacher | 0 (-0.2 to +0.1) | 0.15 | 40+ H100-h | none | not tonight (Sec. 6) |
| 9 | (g) online adaptation during compression | -0.02 | measured | 2 to 3x transformer CPU | done (Sec. 3) | closed |

Rank = expected MB x certainty / cost. #1 and #2 are one pipeline ("v2", Sec. 7) and carry about -1.1 of the -1.6 MB.

## 2. Direction (a): the record is short of optimization, not of annealing or restarts

Evidence (whole stream, bf16, train_6m schedule scaled to the epoch count):
- 16 / 32 / 320 epochs: 0.9828 / 0.9453 / 0.8828. Exact power law through the three: L = 0.8532 + 0.508 N^-0.493.
  Predictions: 64 epochs 0.9186, 128 epochs 0.8997, 640 epochs 0.8742 (-0.0086 = -0.69 MB), 1280 epochs 0.8681
  (-0.0147 = -1.18 MB), 2560 epochs 0.8638 (-1.53 MB).
- The fit has no spare degree of freedom until W64_base12 finishes. Refit through 32 / 64 / 320 for possible W64 scores:

  | W64_base12 | exponent | 640 epochs MB | 1280 epochs MB |
  |---|---|---|---|
  | 0.912 | 0.91 | -0.33 | -0.51 |
  | 0.915 | 0.72 | -0.47 | -0.75 |
  | 0.9186 (predicted) | 0.50 | -0.69 | -1.18 |
  | 0.922 | 0.29 | -0.97 | -1.77 |

- C64_6m (64 more epochs from 6m.tch, restart at lr 1e-3) is -0.030 to -0.035 against W64_base12 on identical batches
  (same seed and order), flat over the last 20% of the run. With W64 near 0.9186 that is 0.883 to 0.885: no gain over
  6m.tch (0.8828). A restart loses what it then re-learns.
- Risks: the gain has to survive 272 epochs of QAT (unknown; assume 0.8 of it); a model that packs more into the same
  weights may be more sensitive to int4.

Two questions decide how to spend the compute, and both are cheap (sweeps/b01.txt):
- Gate A, batch size at 32 epochs (--accum 4, 2, 16 against W32_base12 = accum 8). If halving the batch gives at
  least half of what doubling the epochs gives, then steps are the limit and "320 epochs at accum 4 or 2" is the
  cheap long run (33 to 45 H100-h, same wall time as the record on one GPU). If not, epochs are the limit and the
  compute goes into 640 to 1280 epochs; then accum 16 tells whether larger batches (data parallel) cost anything.
- Gate B, low-lr tail (16 epochs from 6m.tch at the record's final lr, cosine to 0, and at 4x that). Continued QAT
  gained 0.0046 at a tiny lr; this asks whether the bf16 parent has the same slack. <= 0.8798 means every long run
  gets a longer, lower tail.

What to launch after the gates (1 GPU each, --requeue): the 320-epoch run at the winning --accum, and W640 at accum 8
(or W640 at the winning accum if gate A says both steps and epochs matter). Wall time is the constraint (640 epochs =
66 h on one H100): if gate A says epochs matter, add data parallel training to train_scratch.py (upstream's recipe is
already DDP with 2^20 / world_size tokens per rank; the loader takes rank and world_size) before starting 1280 epochs.
Do not start a > 60 h run on the old stream if the rebuilt stream (#2) will exist within about 12 h.

## 3. Direction (g): online adaptation is closed (measured tonight)

scripts/dyneval.py scores each micro batch (131,072 tokens, file order) with the current weights, then takes one Adam
step on it; a frozen copy scores the same micro batches. bf16 6m.tch, results in results/dyneval.jsonl:

| slice | adapted parameters | lr | gain nats/token | MB at 0.76 |
|---|---|---|---|---|
| 99.1M tokens (17% of the stream) | all 5.9M | 3e-7 | +0.00020 | 0.016 |
| same | all | 1e-6 | +0.00020 | 0.016 |
| same | all, decay 0.01 toward the checkpoint | 1e-6 | +0.00027 | 0.022 |
| same | all, one step per 4 micro batches | 3e-6 | -0.00009 | -0.007 |
| 12.6M tokens | all MLPs + unembedding | 3e-6 | +0.00017 | 0.014 |
| same | last block + unembedding | 3e-6 | +0.00002 | 0.002 |
| same | unembedding only | 1e-5, 1e-4 | +0.00002, +0.00003 | 0.002 |

The gain does not build up over 800 steps. After 320 epochs on this very file, one more step on the last 131k tokens
says almost nothing about the next 131k. Not tested: updates every few tokens inside an article; the KDA state and the
1024-token window already cover that range, and the earlier match / cache probe (<= 0.0014) points the same way. A
second small online model is the same idea and gets the same verdict. sweeps/b01d.txt (optional) repeats the two
best arms on the whole stream.

## 4. Direction (e2): the article order costs 0.43 MB and the transformer does not use it

run/comp_order is 201,042 B inside the compressor, and the reordered pages' id deltas cost 224 KB in the archive
(notes/fail_critique.md). The transformer codes every article as an independent sequence, so only PPMd (whose
distribution is the transformer's prior input) and the cmix models gain from similar neighbours.
- Option 1: no reordering. Saves about 0.4 MB (order file + most of the id deltas), loses the neighbour benefit.
- Option 2: compute the order inside the compressor from the text (deterministic, for example a greedy chain on
  minhash sketches of each article; minutes of CPU). Saves the 201 KB file if the order is as useful.
- Gate (CPU, tomorrow, not in b01): build the stream without reordering, run PPMd only (7.5 h, as ilhp01-ts-ppmd),
  score 6m.tch on it with the new priors (1 H100-h; an upper bound of the loss, the model was trained with the old
  priors), and replay a 5% prefix through cmix. Go if transformer loss x 0.76 + cmix-side loss < 0.3 MB.
  Certainty is low: the reordering was worth more than this to fx2-cmix before the transformer existed.

## 5. Direction (c): the int4 gap

- Longer QAT (q06, 64 epochs + EMA) and schedules (q07) are running; expect -0.05 to -0.15 MB over q02_e16_lrh. If
  q06 reaches <= 0.9050, the final model's QAT should be 512 epochs, not 272.
- The 31-level arms (q03_all31, all31c) started from a model tuned for 272 epochs to its 15-level clip and had 4
  epochs at lr 2.5e-6. That tests "can a deep optimum be moved in 4 epochs", not "is a wider grid better". The fair
  test is a second arm in the next full QAT from a bf16 parent: 31 levels with the row step tied to the weights
  (TQ scale_mode='absmean', k about 0.376 so the code entropy stays near 3.8 bits; no clipping at 4.5 sd), against
  upstream's 15 learned-step levels. Before spending 39 H100-h on it: (1) post-hoc on 6m.tch, no training, data-5:
  loss with the shipped scales and 15 levels against the absmean 31-level grid at equal entropy; continue only if
  the 31-level loss increase is under 60% of the 15-level one; (2) the C++ kernels accumulate VPMADDUBSW pair sums
  in int16, so codes up to 15 need a check of the block sizes (255 x 15 x 2 = 7,650 per pair).
- MSE is a weak guide here: the trained model clips 8.7% of its weights on purpose (its weight MSE is 2.5x the best
  15-level MSE), so the loss cares more about resolution near zero than about the tails. Expect less than the 3.4x
  MSE ratio suggests: -0.2 to -0.6 MB at certainty 0.25.
- QAT from step 0 (a01 W16_fs_i4mlp_s0: 1.0006 against 0.9828 bf16 at 16 epochs, MLP weights only) shows no sign
  that early quantization closes the gap; not pursued.

## 6. Why distillation ranks low

The score is the training loss on the training data. For a capacity-limited student the one-hot cross entropy on
enwik9 is already the exact objective; a teacher's soft targets change the objective and can only help the
optimizer. A teacher that memorises enwik9 outputs one-hot targets, i.e. nothing new. QAT with the bf16 teacher gave
no gain at 8 to 16 epochs. If #1 confirms that optimization is the limit, a distillation arm (teacher = 16 layers,
320 epochs) could be one line of a later sweep, not tonight.

## 7. The v2 pipeline (what the gates feed)

1. Rebuild the stream once: wcl2a dictionary + timestamp residual column + interlanguage = title (+ the order decision
   of Sec. 4 if its gate passes), new PPMd priors.
2. bf16 from scratch on it with the schedule the gates pick (accum, epochs, tail), best of 4 to 8 seeds screened at
   10% (s09's method).
3. QAT with upstream's recipe (two arms if Sec. 5's post-hoc check passes), then continued QAT (q02 / q06 recipe).
4. make_checkpoint.py + wc4.py (v1's exact changes), the best cmix mixing change, full replay, round trip.
Expected: v1 -0.55, bf16 optimization -0.5 to -0.9 after QAT, stream -0.35, QAT length -0.1, mixing -0.1, seeds -0.1:
about -1.7 to -2.2 MB of S.

## 8. Results tonight that change the ranking

- W64_base12: <= 0.915 halves #1 (640 epochs <= -0.47 MB) and puts #2 first; >= 0.922 raises #1 to -1.0 MB at 640.
- C64_6m final: <= 0.879 would revive continuation from 6m.tch (no need to start from scratch).
- b01 gate A: G >= 0.5 D makes the 320-epoch small-batch run the first long run; a16 within 0.003 of W32 makes data
  parallel training a safe way to buy wall time.
- b01 gate B: <= 0.8798 adds a tail to every recipe and is a free -0.2 MB candidate on the current stream.
- q06: <= 0.9050 moves #4 up (long QAT pays). a01 13 layers: a 3-seed mean <= -0.009 against base12 means the size
  frontier is not flat, and NAS winners should be retested at 64+ epochs with #1's schedule.
- Final replays: pass-through below 0.7 scales every code number down and raises the relative value of exact bytes
  (#3, free bytes).

## 9. Code added tonight

- scripts/train_scratch.py --accum N (default 8 = unchanged): micro batches per optimizer step; --pack is lowered to
  gcd(pack, accum). GPU smoke test on data-5, 1 epoch: accum 8 / 4 / 2 = 28 / 57 / 115 steps, runs and evaluates.
- scripts/dyneval.py: the prequential online-adaptation scorer of Sec. 3 (helpers CPU-tested; GPU runs above).
- sweeps/b01.txt (gates A and B, train_scratch.py), sweeps/b01d.txt (optional, dyneval.py), results/dyneval.jsonl.
- Nothing was submitted to slurm and nothing was committed. Scratch output of the probes is in /tmp/dyn_smoke on
  voyage-gpu-1 and can be deleted.

## Computational cost

- Tonight's probes: about 0.5 H100-h on voyage-gpu-1 (dyneval on 8 + 4 GPUs for 2 to 7 min each, three 1-epoch
  data-5 smoke runs). dyneval throughput: 0.23M tokens/s per H100 with all parameters adapting (two forwards and one
  backward per micro batch, not compiled).
- b01 gates: 4 x 32 epochs (3.3 to 6 h each) + 2 x 16 epochs (1.7 h) = about 19 H100-h = 2.4 node-hours.
- Long runs: W128 13 H100-h, W640 66 H100-h, a 320-epoch small-batch run 33 to 45 H100-h; QAT 272 epochs 39 H100-h.

## Reproducibility

Prompt: "In /data/chandan.singh/misc/ilogs/research/hutter_prize, redo the 2026-12-06 Fable brainstorm. Read
reports/01_runs_hutter.html (Sec. 3, 4.3, 4.4), notes/nas_plan.md, notes/fail_critique.md. (1) Fit L = c + a N^-b
through the whole-stream bf16 scores at 16 / 32 / 320 epochs (results/scratch.jsonl W16_base12_s0-s2 mean 0.9828,
W32_base12 0.94528; models/6m.tch 0.88284 from results/score.jsonl) and extrapolate to 640 / 1280 epochs at 0.0124
nats/token per MB. (2) Compare C64_6m and W64_base12 train.jsonl losses step by step
(/data20/chandan.singh/hutter/runs/scratch/). (3) From /data20/chandan.singh/hutter/train/fx2-cmix-T with
/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python run scripts/dyneval.py --data
/data20/chandan.singh/hutter/train_data --out DIR --skip-batches 100 --max-micro 800 --adapt . --lr 1e-6 [--decay
0.01] and the arms listed in sweeps/b01d.txt's header; compare gain_nats_per_token with results/dyneval.jsonl.
(4) Launch sweeps/b01.txt with the command in its header and apply its decision rules."
