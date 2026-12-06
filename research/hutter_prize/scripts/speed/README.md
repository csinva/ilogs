# Speed work on the full-data eval (fx2-cmix-T / v1), 2026-12-05

Everything here is exact: every archive compared below is byte-identical to the one the unmodified v1 binary writes.
Two tracks, kept apart:

- **Track A (submission candidate)**: `build/speed/src_tree`, patch `track_a.patch` (against `build/v1/src_tree`).
  Prefetches only; AVX2 baseline unchanged; no threads.
- **Track B (eval only, never part of a submission)**: `build/speed_eval/`, sources and scripts in `eval/`, patch
  `eval/track_b.patch` (against the track A tree). Uses many cores and more than 10 GB RAM.

All paths below are under `/data20/chandan.singh/hutter/` unless they start with `scripts/`.

## 1. Constraints that bind code changes (rules page fetched 2026-12-05)

| item | rule | consequence |
|---|---|---|
| time | each program < 70,000 / T hours, T = Geekbench5 score of the test machine | i7-1165G7 (Windows, T about 1427 single core): 49.1 h; AMD Ryzen 7 3.6 GHz (Linux, T = 1310 single core): 53.4 h |
| memory, disk | at most 10 GB RAM, 100 GB HDD for temporary files | the PPMd heap (14 GB) must stay a disk-backed mmap; no large new tables |
| hardware | no GPU; test machines "as of 2021, may change without notice" | CPU only |
| executable | Windows or Linux x86 32/64 bit, no input from other sources | our Linux ELF runs on the AMD machine |
| cores | the page lists 1-core and multi-core scores and does not say which T applies to a threaded program | the record and its writeup assume one core; track A adds no threads |
| instruction sets | not mentioned on the page | bound by the machines: Ryzen 7 at 3.6 GHz base is Zen 2 (AVX2, FMA, F16C, BMI2; no AVX-512, no VNNI); i7-1165G7 has AVX-512 with VNNI but not AVX-VNNI. A Linux binary must therefore stay at x86-64-v3, which is what the record's makefile enforces (objdump check in `build_and_construct_comp.sh`). An AVX-512 / VNNI path with runtime dispatch could only help on the Intel machine, costs code bytes, and cannot be timed here. Not done. |
| floating point | (ours) results must be identical on Intel and AMD | the record already forbids rcpps / rsqrtps; track A touches no arithmetic |
| size | S counts the compressor and the archive, which embeds the UPX-packed decoder | every byte of packed code costs about 2 B of S; packed sizes are reported per change |

Record's own time: `report_01.py` (REC) carries 37 h for the record; our Xeon 8468V nodes need about 57 h for the same
run, so they are about 1.5x slower than that machine. The writeup only says the run stays within the 50 h limit.

## 2. Where the time goes

Method: perf is not available (perf_event_paranoid = 4, no perf binary), so `pc_sampler.cpp` is linked into a profiling
build (`build_prof.sh`: the record's PGO + LTO flags plus `-g`, not stripped, no UPX; archive md5 equal to the v1
binary's). It samples the PC every 4 ms of CPU time; `symbolize.py` maps samples to functions and inlined frames.

Real `cmix -e enwik9` with v1 weights, samples from 0.4% to 0.8% of the stream (job 2656910, 211,075 samples),
353 us/token = 57.5 h for 586,459,020 tokens on a Xeon 8468V core:

| part | % | us/token | h of 57.5 |
|---|---|---|---|
| **transformer** | **67.2** | **237** | **38.6** |
| dense int8 matmuls (`qmat_dense`): mlp.up + relu2 + quant 17.2%, q/k/v projections + gate down + unembed (`qgemv_f32`) 15.2%, output projections (`qgemv_add`) 4.5%, gate up 2.0% | 38.9 | 137 | 22.4 |
| sliding-window attention: P·V 6.1%, fixed-window step incl. Q·K scan 3.6% + 1.3%, exp 0.8% | 12.3 | 43 | 7.1 |
| KDA: layer step 6.4%, state sweep 3.4% | 9.9 | 35 | 5.7 |
| sparse matmuls (mlp.down, prior embedding) | 3.5 | 12 | 2.0 |
| norms, activation quantize / dequantize, rope, softmax head | 2.0 | 7 | 1.2 |
| other transformer glue | 0.4 | 1 | 0.2 |
| **cmix without the transformer** | **32.8** | **116** | **18.9** |
| 23 + 1 mixers (461 inputs each): dot product, weight update, context lookup, input logit | 13.6 | 48 | 7.8 |
| fxcm (paq-like context maps, its own mixers and APMs) | 12.7 | 45 | 7.3 |
| PPMd | 2.6 | 9 | 1.5 |
| match / direct / indirect / bracket models | 1.3 | 5 | 0.7 |
| SSE / APM, predictor glue, context manager | 1.7 | 6 | 1.0 |
| libc, kernel, unknown | 1.2 | 4 | 0.7 |
| arithmetic coder, I/O, preprocessing (6 min once) | < 0.1 | | < 0.1 |

Notes.
- The transformer alone (`tfprobs_par`, 1 process) runs at 229 us/token on these nodes, against 155 us/token in the
  record's own report on an EPYC 7702 (Zen 2). On the Xeon the dense matmuls stream 4.4 MB of weights per token from
  L3 (2 MB L2 per core, slow shared L3), so they are bound by L3 bandwidth, not by the multiply-add ports. The kernels
  were tuned for Zen 2 (the Linux test machine's architecture) and reach 60 to 75% of that machine's bounds
  (`cpp_infer/REPORT.md`). On the test machine the split is therefore closer to half transformer, half cmix.
- A replay (`--load-transformer-probs`, no PPMd, no transformer) is the cmix part alone: 109 us/token at the start of
  the stream, 120 to 135 us/token from 5% on (elapsed times in `replay/6mq4_v2/log.txt`), about 21 h. Its profile on an
  8 MB prefix (`prof/replay_8M`): mixers 45%, fxcm 42%, other models 4%, SSE 2%, rest 7%.
- `progress.log` holds (percent, compressed bytes), not times; use the `elapsed:` fields of `log.txt`.
- Two runs on the two hyperthreads of one core are each about 40% slower. `ab.sh` and `eval/test_prefix.sh` pin every
  run to its own physical core; unpinned A/B numbers from this cluster are not usable.

## 3. Track A: exact changes for the submission

| change | where | idea | packed decoder code (v1: 184,744 B) |
|---|---|---|---|
| mixer weight prefetch + one lookup per bit | `src/mixer/mixer.{h,cpp}`, `src/predictor.cpp` | at the end of `Perceive`, look up (find only) the weight set each mixer will use for the next bit and prefetch its 29 cache lines; `Mix` re-checks the context and `Perceive` reuses the entry `Mix` used instead of hashing again | +584 B |
| fxcm slot prefetch | `src/models/fxcmv1.cpp` | the three context-map variants look up one hash slot per context at bit positions 0, 2 and 5, one after another; a pass at the top of `mix()` prefetches all of them first | +2,704 B total (above the 2 KB flag); the smaller variant in `build/speed/src_tree_fx2` (pass at the top of `mix()` only, also at bit 0) is +1,592 B total |

Measured (pinned, same node, 2 runs each; all archives identical):

| run | v1 | mixer change | mixer + fxcm prefetch |
|---|---|---|---|
| cmix only (replay mode, 8 MB prefix), us/token | 102.1 | 96.4 (-5.6%) | 91.5 (-10.4%); smaller variant: no valid measurement yet, see note below |
| full `-n` compress, 0.8 MB prefix, us/token | 393.7 | 376.4 (-4.4%) | 373.6 (-5.1%, first variant) |
| full `-d` decompress, 0.8 MB prefix, us/token | 430.3 | 407.0 (-5.4%) | 394.9 (-8.2%, first variant) |

"First variant" of the fxcm prefetch also prefetched at `set()` time; it measured 91.5 us/token in replay mode (-10.4%)
and +2,704 B packed. That variant is the one in `build/speed/src_tree`. The smaller variant (`src_tree_fx2`, binary `bin/cmix_mixfx2`,
+1,592 B) is slower: in `ab/replay8M_fx2b` (job 2657110, archives identical) v1 102.1, first variant 92.6 (-9.3%),
smaller variant 95.5 (-6.4%) us/token. So the extra 1,112 B packed buys about 3% of the cmix part (about 1% of the full
run). `ab/replay8M_fx2` is an earlier run of the same A/B that was corrupted by a read error (Sec. 4); ignore it.

Projection: about 5 to 8% of the full run, i.e. 57.5 h -> about 54 h on our Xeon. On the test machine the cmix share is
larger, so the relative gain should be at least as large, but it is not measured there.

Verification: `ab.sh ... dec` (compress with `-n`, decompress with `-d`, compare with the input and compare archive md5
across binaries) on 0.8 MB with the transformer in the loop, and `ab.sh ... replay` on 8 MB. A change in these files
could in principle change floating-point code generation under `-ffp-model=fast` + PGO + LTO; identical archives show
it did not. Before a submission, run the full `roundtrip.sh` on the new tree.

## 4. Track B: exact full-stream evaluation on our nodes

The compressed stream of a full `cmix -e` run, bit for bit, in two steps:

1. `eval/tfprobs_par.cpp` -> `build/speed_eval/bin/tfprobs_par`: the transformer's float16 output rows for every
   token, with the C++ `TransformerOpt` cmix links (same compiler flags, so the same machine code), on N worker
   processes. Exact because cmix resets the transformer at every piece (article separator or 2^17 tokens) and feeds it
   only the token and the float16-rounded PPMd prior; priors and tokens are data-only (already in `train_data/`).
   Worker processes, not threads: the attention kernel keeps score buffers in globals. The weights are loaded before
   `fork()`, so all workers share one copy.
2. `build/speed_eval/bin/cmix_eval` (`eval/track_b.patch`), env switches, all off by default:
   - `FX2_EVAL_REPLAY_PPMD=1`: with `--load-transformer-probs`, run the PPMd as well (the stock replay feeds a
     constant instead, which is why its archive sizes are only usable as differences).
   - `FX2_PPMD_RAM=1`: PPMd heap in RAM instead of the 14 GB file that is re-mapped every 20,000 bytes.
   - `FX2_EVAL_PIPE=1`: compression only. Three threads on three physical cores: side models + PPMd + byte mixer ->
     fxcm + mixer-input assembly -> mixers + SSE + coder, connected by two rings of per-bit records. All bits are
     known when compressing, the models never read the mixers, and the two couplings between fxcm and the rest
     (`lstmpr` / `lstmex` into fxcm, `wrtcxt` out of it) travel in the records.

| tool | result | exact? | time |
|---|---|---|---|
| `tfprobs_par` | transformer rows file (240 GB) | yes: byte-identical to `cmix --save-transformer-probs` on a prefix; identical for 1 and 16 processes on 2M tokens of the real stream | 229 us/token on 1 process; 354 us per token per logical CPU with 16 processes on 8 cores (45,221 tokens/s). Whole stream: 3.6 h on 16 CPUs, about 36 min on 96 CPUs if it keeps scaling (not measured beyond 16) |
| `cmix_eval`, rows loaded, PPMd live, 1 core | archive | yes: byte-identical to the sequential v1 binary with the transformer in the loop (0.8 MB prefix) | 103 us/token on the prefix (82 to 103 s for 800,000 tokens depending on the node), against 370 to 400 with the transformer in the loop |
| same with `FX2_EVAL_PIPE=1`, 3 cores | archive | yes: byte-identical to the sequential v1 binary (0.8 MB prefix, `speed_eval/test7_0p8M`) | 53.6 s for 800,000 tokens against 90.6 s on 1 core and 277 s sequential, same node (1.7x; the fxcm stage is the bottleneck). Projected whole stream: about 11 to 13 h instead of 15 to 21 h, not measured |

`eval/test_prefix.sh` runs all of this on a prefix and compares rows and archives; `eval/scale_test.sh` checks that the
rows do not depend on the process count; `eval/ilhp01_speed_exact_eval.sbatch` is the whole-stream job (not run yet).
End-to-end check worth doing once: run it with the record's weights (`build/fx2-cmix-T/models/6m-q4-fp32.tfwc2`);
the compressed stream must then have exactly the size it has inside the record's archive.

Caution (found 2026-12-05 22:36 ET): `HalfFileReader::Read` does not check `ferror`. A transient read error on NFS
makes `fread` return short, after which every row is misaligned and the run continues with garbage probabilities
(visible only as a jump of the "transformer loss" lines in the log, 0.6 -> 5 nats/token). This affects the stock
replay too. The track B tree now retries from the same offset and fails after 100 tries (in `track_b.patch`);
`bin/cmix_eval` is this build (3-stage pipeline + guard), verified exact in `speed_eval/test8_0p8M` (job 2657131:
1 core 70.6 s, 3 cores 42.8 s for 800,000 tokens); `bin/cmix_eval_2stage` is the older 2-stage build. Always check
the transformer loss line of a replay against the known value.

## 5. Remaining ideas (not done)

| idea | track | estimated gain | risk / cost |
|---|---|---|---|
| move the 461 input logit lookups from the fxcm stage to the mixer stage of the pipeline | B | about 10% of the pipelined replay (the fxcm stage is the bottleneck, the mixer stage idles about 30%) | small |
| transparent huge pages for the fxcm tables, mixer weights and PPMd heap (`madvise`) | A and B | unknown, typically 5 to 15% for table-bound code; our nodes have THP disabled (`never`), so it cannot be measured here, and it only works if the test machine allows it | exact; a few hundred bytes |
| packed int4 dense weights (2.2 MB instead of 4.4 MB per token) | B, maybe A | on the Xeon the dense matmuls are L3-bound, so up to about 60 us/token (of 237); the record measured it slower on Zen 2 | exact (integer), but a new kernel and arena format; for A it would need the test machine to measure |
| AVX-512 VNNI integer kernels with runtime dispatch | A (Intel machine only) | none on the AMD machine; unknown on Tiger Lake | integer part exact; +code size; cannot be timed here |
| fewer PPMd re-maps or `MADV_DONTNEED` instead of re-mapping | A | PPMd is 2.6% of the run plus kernel time (the PPMd-only pass spent 12,040 s of system time against 4,544 s user) | must keep RSS under 10 GB |
| prefetch for the indirect / match models' tables at byte boundaries | A | at most 1% (those models are 1.3% of the run) | exact |

Not possible exactly: `-march=native` / AVX-512 builds of the cmix models (the mixers are float code under
`-ffp-model=fast`; another vector width changes the summation order and so the archive); GPU transformer inference
(not bit-identical to the C++ kernels); chunked parallel replay.

## 6. Files

| file | purpose |
|---|---|
| `track_a.patch`, `eval/track_b.patch`, `make_patches.sh` | the source changes (v1 -> speed -> speed_eval) |
| `build.sh` | submission-flow build of a tree with the v1 weights; prints the packed sizes |
| `build_prof.sh`, `pc_sampler.cpp`, `run_prof.sh`, `symbolize.py` | profiling build, sampler, profile run on a prefix (`-n`), tables |
| `make_input.py` | prefix inputs for `cmix -n` (any size) and matching replay probability files |
| `ab.sh` | pinned A/B timing of binaries (full, replay, round trip) with archive comparison |
| `ilhp01_speed_job.sbatch`, `ilhp01_speed_longprof.sbatch` | slurm wrappers (P4); the second profiles the real `-e` run |
| `eval/tfprobs_par.cpp`, `eval/Makefile` | parallel exact transformer rows |
| `eval/test_prefix.sh`, `eval/scale_test.sh`, `eval/ilhp01_speed_exact_eval.sbatch` | exactness tests and the whole-stream job |

Build trees: `build/speed/src_tree` (track A), `build/speed/src_tree_fx2` (fxcm prefetch variant, see Sec. 3),
`build/speed/prof_tree` (unmodified v1 + profiling hooks), `build/speed_eval/src_tree` (track B). Binaries:
`build/speed/bin/cmix_{v1,mix,mixfx,mixfx2}`, `build/speed_eval/bin/{cmix_eval,tfprobs_par}`. Inputs:
`build/speed/bench/`. Results: `build/speed/ab/*/result.txt`, `build/speed/prof/`, `build/speed_eval/test*/`,
`build/speed_eval/scale16/result.txt`.

## 7. Reproduce

```
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/speed; B=/data20/chandan.singh/hutter/build
J="sbatch $S/ilhp01_speed_job.sbatch"          # generic P4 CPU job; add -c / -t / -J as needed
# inputs
python $S/make_input.py 800000 $B/speed/bench/in_0p8M --probs $B/speed/bench/in_0p8M.f16
python $S/make_input.py 8000000 $B/speed/bench/in_8M --probs $B/speed/bench/in_8M.f16
# profile of the unmodified code
$J -c 8 "$S/build_prof.sh $B/speed/prof_tree && $S/run_prof.sh $B/speed/prof_tree/cmix_dbg $B/speed/bench/in_0p8M $B/speed/prof/base_0p8M"
python $S/symbolize.py $B/speed/prof_tree/cmix_dbg $B/speed/prof/base_0p8M/samples.u64 --us-per-token 363
# track A: build, then A/B (2 CPUs per run)
$J -c 8 "$S/build.sh $B/speed/src_tree"
$J -c 12 "$S/ab.sh $B/speed/ab/replay8M_pinned $B/speed/bench/in_8M replay 2 v1=$B/speed/bin/cmix_v1 new=$B/speed/src_tree/run/cmix"
$J -c 12 "$S/ab.sh $B/speed/ab/dec0p8M_pinned $B/speed/bench/in_0p8M dec 2 v1=$B/speed/bin/cmix_v1 new=$B/speed/src_tree/run/cmix"
# track B
make -C $S/eval; $J -c 8 "$S/build.sh $B/speed_eval/src_tree && cp $B/speed_eval/src_tree/run/cmix $B/speed_eval/bin/cmix_eval"
$J -c 12 "$S/eval/test_prefix.sh $B/speed/bench/in_0p8M $B/speed_eval/test_0p8M 8"
$J -c 16 "$S/eval/scale_test.sh $B/speed_eval/scale16"
W=$B/v1/weights/v1.tfwc2 TAG=v1 sbatch $S/eval/ilhp01_speed_exact_eval.sbatch     # whole stream
```
python = `/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python`. Do not rebuild a tree while a job runs its
`run/cmix` (the build rewrites the file); copy binaries to `bin/` first.
