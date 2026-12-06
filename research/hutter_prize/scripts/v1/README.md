# v1: best QAT checkpoint + the three changes that need no retraining

v1 = q02_e16_lrh, then (1) every fp32 tensor that is neither an int4 latent weight nor a quantization scale rounded to bf16,
(2) the exact symmetry rewrite (hidden units of the 12 MLPs and 18 KDA gate low-rank pairs sorted by scale, ties by codes),
(3) a weight coder whose int4 code model uses 16-bit probabilities and shift 9, plus a bf16 payload encoding for the
rounded fp32 tensors. Only (1) changes predictions (whole stream 0.907005 nats/token, q02_e16_lrh 0.90701).

**Start new experiments from these:**

| what | path |
|---|---|
| PyTorch checkpoint (cooldown recipe; `score_model.py --recipe training_recipes.cooldown`, `qat_train.py --init`) | `/data20/chandan.singh/hutter/runs/v1/model.tch` |
| build dir (source tree with the v1 decoder; `run/cmix` is the compressor) | `/data20/chandan.singh/hutter/build/v1/src_tree` |
| weights file embedded in the compressor | `/data20/chandan.singh/hutter/build/v1/weights/v1.tfwc2` |
| byte accounting and verification | `research/hutter_prize/results/v1.json` |

A checkpoint retrained from v1 keeps the v1 gains only if it is passed through `make_checkpoint.py` again (bf16 rounding
and unit sort are not preserved by training) and encoded with `wc4.py`.

## Files
- `make_checkpoint.py`: q02_e16_lrh -> `runs/v1/model.tch` (bf16 rounding, then the unit sort in the state dict).
- `wc4.py`: encoder and python decoder of the v1 container (wc3 stream + int4 model 16 bit / shift 9 + ENC_F32_BF16 = 8).
- `build_weights.py`: real export path (CPU port of upstream `pysrc/export_weights.py`, checked bit-identical on the
  shipped model), order checks, writes `build/v1/weights/` (`v1.tfwc2`, `v1_ref.bin`, baselines, `sizes.json`).
- `cpp/weights_io_compressed.cpp` (+ `.patch` against upstream): the C++ decoder, a copy of
  `build/v1/src_tree/cpp_infer/src/weights_io_compressed.cpp`. `cpp/Makefile`: check tools.
- `run_infer.sh`: bitwise C++ inference check. `account.py`: `results/v1.json`.

## Reproduce (CPU only; python = /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python; run python from /data20/chandan.singh/hutter/train/fx2-cmix-T)
1. `python $S/v1/make_checkpoint.py` (seconds). Checks the bf16 rounding equals `runs/freebytes/fp32bf16.tch` (the scored file).
2. `VARIANTS=1 python $S/v1/build_weights.py` (about 2 min, 16 processes). Asserts: int4 codes and scales unchanged by the
   bf16 rounding; export(v1 checkpoint) == export(fp32bf16) with units sorted, and un-permuting restores it bit for bit;
   only up codes, up scales and down codes of the 30 groups differ (no fp32 tensor is indexed by a hidden unit, so the
   rewrite stays exact with bf16 tensors in either order); python decode of `v1.tfwc2` == export.
3. Source tree: `rsync -a --exclude .git --exclude run --exclude pgo_data --exclude '*.o' build/fx2-cmix-T/ build/v1/src_tree/`,
   copy `cpp/weights_io_compressed.cpp` to `src_tree/cpp_infer/src/` (upstream file kept as `.orig.cpp`),
   `../weight_sym/rewrite/cpp_infer/src/opt/dump_probs.cpp` to `src_tree/cpp_infer/src/opt/`, `weights/v1.tfwc2` to `src_tree/models/`,
   and in `build_and_construct_comp.sh` replace `models/6m-q4-fp32.tfwc2` by `models/${TFWEIGHTS:-6m-q4-fp32.tfwc2}`.
   `build/v1/ref_tree` is the same tree with the upstream decoder (control: its `run/cmix` is md5-identical to the record build).
4. Build (about 4 min each): `cd build/v1/src_tree && PATH=/data20/chandan.singh/hutter/toolchain/bin:$PATH TFWEIGHTS=v1.tfwc2 bash ./build_and_construct_comp.sh > build.log 2>&1`; same in `ref_tree` without TFWEIGHTS.
5. `cd $S/v1/cpp && make -j16`, then `build/v1/check/bin/test_weights_compressed_v1 build/v1/weights/v1_ref.bin build/v1/weights/v1.tfwc2`.
6. `$S/v1/run_infer.sh` (about 5 min, 3 cores): PASS when the v1 decoder + `v1.tfwc2` gives the same SHA-256 over all
   probabilities and logits of 736,991 tokens as the upstream decoder + the stock-coded export of `fp32bf16.tch`.
7. `$S/v1/roundtrip_small.sh` (2 cores): `cmix -n` then `cmix -d` with `--transformer weights/v1.tfwc2` on 0.8 MB of the
   stream -e feeds the predictor (token indices as in enwik9, see the script header), output compared with the input; the record
   binary compresses the same input for the size comparison. `-e` cannot be tested on a prefix of enwik9 (segfault in
   the article reordering, record build too); the full `-e` + self-extraction round trip is `roundtrip.sh v1/src_tree 1000000000 ...` (about 57 h each way).
8. `python $S/v1/account.py` writes `results/v1.json`.

## Exact archive size (jobs to launch, from /data/chandan.singh/misc/ilogs)
1. GPU, about 1 h 10 min on 1 H100, writes 240 GB (resources of job 2653252, which wrote probs/6m.f16):
   `LIST=research/hutter_prize/sweeps/score_v1.txt sbatch --gres=gpu:1 --cpus-per-task=10 --mem=560G --job-name=ilhp01-score-v1 research/hutter_prize/scripts/ilhp01_score.sbatch`
   Expect `w_v1` nats/token = 0.907005 (fb_fp32bf16) in `results/score.jsonl`.
2. CPU, P4, about 21 h, after job 1 (replace JOBID):
   `PROBS=/data20/chandan.singh/hutter/probs/v1.f16 TAG=v1 sbatch --dependency=afterok:JOBID research/hutter_prize/scripts/ilhp01_replay.sbatch`
   Appends `archive_bytes` for tag `v1` to `results/replay.jsonl`. The replay uses the record binary for every tag, so
   archive(v1) - archive(6mq4_v2) is the change of the compressed stream alone; add `S_exact_part_bytes` of `results/v1.json`
   (weights and decoder code, two copies) for the change in S.

## Result (2026-12-05, `results/v1.json`)
- Compressor `run/cmix`: 3,324,077 B (record build 3,415,746 B: -91,669; q02_e16_lrh in the record build 3,418,509 B: -94,432).
- Weights per copy: 2,838,179 B (shipped 2,930,652: -92,473; q02_e16_lrh stock 2,933,415: -95,236 = bf16 -55,910, rewrite -9,757,
  int4 model 16 bit / shift 9 -27,966, ENC_F32_BF16 -1,603). Decoder code: +804 B per copy (upx-packed `cmix_orig` 184,744 vs 183,940).
- S, exact part (weights + decoder code, two copies): -183,338 B vs the record, -188,864 B vs q02_e16_lrh without the changes.
- S, estimate with the compressed stream at pass-through 1 (0.911606 -> 0.907005 nats/token = -486,385 B): -669,723 B (-0.67% of S).
  The pass-through and the exact archive size come from the replay jobs above.
- Checks passed: C++ decode == export (434 tensors); C++ inference SHA-256 over 736,991 tokens identical to the
  stock-coded export of the same checkpoint before the rewrite; `cmix -n` / `-d` round trip of 0.8 MB identical
  (60,920 B vs 61,223 B with the record binary and shipped weights); `-e` extracts the embedded weights byte-identical.
