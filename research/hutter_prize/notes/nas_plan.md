# Architecture search for the fx2-cmix-T transformer: plan (2026-12-06)

Summary. Round 1 is 16 runs (sweeps/n01.txt, about 33 H100 hours = 4.1 node hours): 7 probes of MLP width per layer
group, 2 trades of depth against width at the same parameter count, 6 changes to the attention layers that cost few
or no parameters, and 1 control seed. The earlier runs say the record already sits at the optimum of its two global
size knobs (Sec. 1), so the search is aimed at uneven layer sizes and at changes that add no weight bytes. Expected
gain is small (0 to about -0.4 MB of S); the round stops the search if no arm reaches -0.15 MB. Results are written
into report 01 by report_01.py, not here.

## 1. What the existing runs already say

Scoring: net MB of S = code MB + weight MB; code MB = d nats/token x 586.46M / ln 2 / 8 / 1e6 x 0.76 (1 MB = 0.0124
nats/token); weight MB = d params x 0.47 B x 2 copies. Break-even is 0.0117 nats/token per million parameters.

| run (s06, s07; 16 epochs, whole stream) | d params | d nats/token | nats per M params | net MB |
|---|---|---|---|---|
| 16 layers | +1.93M | -0.0197 | 0.0102 | +0.23 |
| MLP 1536 in every layer | +3.54M | -0.0284 | 0.0080 | +1.04 |

Both are below break-even on average. If the loss is linear in log(layers) and log(MLP width) (two points each, so an
assumption), the slope at the record's size is 0.0119 nats/M for depth and 0.0116 nats/M for MLP width: both equal to
break-even within noise, and the best MLP width for 12 layers at a fixed parameter count comes out at about 720
against the record's 768. So more or fewer layers, or a uniformly wider or narrower MLP, should net about 0 (13 layers:
predicted -0.0055 nats/token, -0.44 MB of code for +0.46 MB of weights). A gain has to come from (a) layers that
differ in how much they return per parameter, or (b) changes that cost no parameters.

## 2. Search space, ranked by promise

1. MLP width per layer (60% of the parameters, 384 parameters per hidden unit and layer). New flag --mlp-widths.
   Widths in multiples of 64 (the C++ kernels work on blocks of 16 to 64 units).
2. Free or cheap attention changes: softmax head size (3 x 64 against 6 x 32, no parameters), where the 3 softmax
   layers sit, PPMd prior embedding fed to every block (13 parameters), token value embeddings in the softmax layers
   (+0.12M), KDA head size (6 x 32: -0.22M parameters and 11% less CPU), 6 softmax layers (-0.16M, 1.22x CPU).
3. Depth against width at the same parameters: 16 layers with MLP 448; d_model 160 with 18 layers. Sec. 1 predicts
   +0.19 MB for the first, so it mainly tests whether the log model can be trusted to prune the space.
4. Not searched: embedding sizes (the vocabulary has 205 tokens, all embeddings together are 2% of the parameters);
   window size (2048 did not help in QAT, report 01 Sec. 3.4); weight sharing and loops (lost, Sec. 3.1); fewer weight
   levels (lost, Sec. 3.5); global depth or width (Sec. 1 above, and a01's 13 layers).

## 3. Proxy and its risks

Proxy: 16 epochs from scratch on the whole stream in bf16, one seed, nats/token on the whole stream, weight cost
from the parameter count. It is the only setting with a measured seed sd (0.0016 nats/token = 0.13 MB) and
baselines; data-5 does not transfer (report 01 Sec. 3), so no cheaper proxy is used.

- Length: the record trains 320 epochs. More capacity usually pays more with longer training, so the proxy favours
  smaller models and may misrank trades of parameters. Arms with equal parameters are the least exposed.
- Quantization: int4 weights and 8-bit activations cost 0.029 nats/token on the record; narrow layers or small heads
  may lose more. The weight cost assumes 3.79 bits for every new weight.
- Pass-through 0.76 is provisional; a lower value moves break-even toward fewer parameters.
- CPU: nas_arch.cpu_cost is calibrated on upstream's measured cycles per part, but the C++ code has constants for 12
  layers, d_model 192, MLP 768, 3 heads of 64 and softmax layers 3, 7, 11. Every winner needs C++ and exporter work:
  small for layer types, per-layer MLP widths and layer count; large for d_model and head sizes.
- 15 arms against one noise level: about 2 pass the round 1 rule by chance.

## 4. Rounds, decision rules, budget

- Round 1 (n01, 16 runs, about 33 H100 hours, 3.3 h wall on 2 nodes): one-factor probes. Rule: net <= -0.15 MB
  (one se of a single run against the mean of 4 baseline seeds) and CPU <= 1.33x sends an arm to round 2. The four
  half-size MLP probes also give d nats per million parameters for early and late layers on both sides of 768.
- Round 2 (at most 16 runs): 2 more seeds of every arm that passed (3 seeds against 4: se 0.10 MB), plus
  combinations: the MLP shape implied by the measured sensitivities (shrink where the loss per parameter is below
  0.0117, widen where the gain is above it, in steps of 64), stacked with the passing free changes. Accept at a 3-seed
  mean of net <= -0.20 MB. If KDA head size passes, per-layer KDA heads can use the same module swap as --mlp-widths.
- Round 3 (only for accepted changes, ask first): 32 or 64 epochs with 2 seeds to check that the ranking holds with
  longer training, then QAT (the int4 number), then the C++ work and a timing run.
- Stop rule: no arm at or below -0.15 MB in round 1, or none accepted in round 2, ends the search; the result then
  is that the record's architecture is at a local optimum for this proxy.

## 5. Code

- scripts/nas_arch.py: apply_mlp_widths (fresh upstream MLPs per width), cpu_cost. scripts/test_nas_arch.py: CPU test.
- scripts/train_scratch.py --mlp-widths, scripts/score_model.py --mlp-widths (SPEC or auto).
- scripts/nas_cost.py: parameters, weight MB and CPU of every arm of a sweep file before training (results/nas_cost.json).
- scripts/nas_table.py: net MB per arm against the base12 seed mean from results/scratch.jsonl.
- scripts/ilhp02_sweep.sbatch PART=k/n: split one sweep file over n nodes.
- sweeps/n01.txt (round 1), sweeps/n01_smoke.txt (GPU smoke test, data-5).
