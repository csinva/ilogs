# cmix-neif 2.0 CPU track: time profile, size map, component knock-outs, tuning (2026-12-06)

Summary.
- **Time.** In the text body the transformer engine takes 71.4% of the CPU time, fast-weight head included (3.6%).
  fxcm takes 14.8%, SEMCACHE 3.7%, the mixers 3.1%, PPMd 1.8%, BITLSTM 1.0%, and the match, direct and indirect
  models together 0.9%.
- **Knock-outs.** On an article slice I zeroed each component's mixer input:
  - direct and indirect models: no effect (-0.002% and -0.001%, i.e. a tiny gain);
  - match models: +0.013%;
  - SSE stage: +0.004%.

  These four groups are near-redundant. Their CPU share is under 1%, so removing them frees little time.
- **What carries weight.** The transformer slot (+3.18%), BITLSTM (+0.89%), the fast-weight head (+0.80%), fxcm's
  per-context inputs (+0.39%), SEMCACHE (+0.26%) and PPMd as a mixer input (+0.12%).
- **Code size.** The decompressor holds no large block of code that could be cut. Code cuts are worth a few KB of S.
- **Harness.** `notes/neif2_fieldcost.md` Sec. 1.
- **Data.** `results/neif2_knockout.json`, `results/neif2_prof_body.txt`, `results/neif2_prof_head.txt`,
  `results/neif2_sizemap.json`.

## 1. Time profile

Method:
- **Build.** `scripts/neif2/cpu/ilhp01_cpu_prof.sbatch`: the release recipe (`make prof_use` with the shipped PGO
  profile and LTO) plus `-g`, unstripped and unpacked, with `scripts/speed/pc_sampler.cpp` linked in. The second
  link with the symbol order file only changes layout and was skipped.
- **Run.** Real `-e enwik9` on a Xeon 8468V node for 4 h, ending at 7.2% of the stream.
- **Analysis.** 3.57M PC samples, one per 4 ms of CPU time. `symbolize_neif2.py` groups them by inlined frame.
  Samples are cut by wall time using the progress lines of `prof/run/prog.tsv`.

Speed on our node:

| stretch | % of stream | time per 1% of stream |
|---|---:|---:|
| metadata block + census line | 0 to 2.6 | 1,467 s for all 2.6% (no transformer) |
| text start and redirect block | 3.1 to 4.0 | 3,020 s |
| articles | 4.0 to 7.2 | 2,537 s |

- Extrapolated: about 70 h for the whole file, against the published 49.18 h on Zen 3. The node is about 1.43x
  slower than the test machine.
- The free margin of 9.6% is 5.2 h on the test machine. Spread over the body, that is 0.10 of the current per-token
  cost.

Share of CPU time in the articles (4.0 to 7.2%, 2.01M samples):

| component | share |
|---|---:|
| transformer engine (qgemv 41%, KDA 9.5%, attention 9.5%, softmax and the rest) | 67.8% |
| fast-weight head (fw_apply 1.9%, fw_update 1.7%) | 3.6% |
| fxcm (ContextMap3::mix 5.4%, FXCM::Perceive 1.8%, Mixer1 1.6%, ...) | 14.8% |
| SEMCACHE (SemByteStart, the kNN lookup, 2.9%) | 3.7% |
| mixers (layer 0 bank, layer 1, final) | 3.1% |
| PPMd | 1.8% |
| predictor glue | 1.3% |
| BITLSTM | 1.0% |
| match, direct, indirect, bracket, grammar models | 0.9% |
| word label | 0.3% |
| SSE / floor | 0.04% |

In the metadata block (0.5 to 2.6%) fxcm takes 55.6%, the mixers 9.4% and PPMd 7.1%. That part is only 2.6% of the
stream, so it hardly matters for the total.

## 2. Size map of the decompressor

Source: `ref/out/.build/cmix.unpacked.map` (lld map of the image before packing; `scripts/neif2/cpu/sizemap.py`).

| section | bytes |
|---|---:|
| .text | 455,323 |
| .rodata | 72,768 |
| .encoder_only (dropped from the decompressor by the packer) | 81,038 |

The packed decompressor is 161,189 B: about 0.31 packed bytes per image byte. Every packed byte counts about twice in
S (comp9 and archive9).

Largest pieces:
- **BITLSTM weight blob** (`bit_head::kBlobW`): 49 KB, already counted as the BITLSTM weights.
- **fxcm:** `modelPrediction` 22 KB, `parseByte` 14 KB, `EnglishStemmer::Stem` 8.5 KB, `PredictorC2` 6.6 KB.
- **Predictor:** `Predict` and `Perceive` 14 KB each.
- **PPMd:** `UpdateByte` 7.9 KB.
- **Transformer:** about 90 KB, mostly in model_opt, glue, the qmat files, attn and kda.
- **runner.o** (census, page form, rules): 33 KB.

Candidates for cuts:
- **Duplicate kernel variants:** `attn_step_var` / `attn_step_fixed`, `head_softcap_softmax` /
  `head_plm_softcap_softmax`, and the `sparse4_accum` / `dense4_accum` pair. A few KB of image, about 1 KB packed,
  about 2 KB of S.
- **Near-redundant models (Sec. 3):** direct and indirect models are a few KB of code. Removing them saves about
  2 to 4 KB of S, together with a 0.2 to 0.5% time gain.

## 3. Component knock-outs in the text body

Method:
- **Build.** `build/neif2/cpu/ko` adds env switches to the cost-dump build:
  - `NEIF_KO=<mask>` with `NEIF_KO_FROM=<stream byte>`: sets a model group's layer-0 mixer input to 0 (layer 1 takes
    the transformer, FW and SEMCACHE columns from layer 0, so those go too);
  - BITLSTM, SEMCACHE end stages and SSE are skipped at the probability level instead.
- **Run.** Knock-out from stream byte 21.0M on. The redirect block ends near 20.5M, so the slice is articles.
- **Score.** Exact coded bytes of 21.0 to 24.75M: 3.75 MB of stream, control 522,252 B, 1.11 bits per byte. Below
  21.0M every arm codes bit for bit like the control.
- **Bytes-per-% mapping.** 1% of the stream is 5.01 MB. The full-file column multiplies the slice percentage by the
  82.55 MB of coded text body.

| knocked out | slice delta | % | full file, KB (rough) |
|---|---:|---:|---:|
| transformer slot (layer 0 and 1) | +16,601 | +3.18 | +2,624 |
| BITLSTM | +4,622 | +0.89 | +731 |
| fast-weight head input | +4,158 | +0.80 | +657 |
| fxcm per-context inputs (its own final mix stays in layer 1) | +2,009 | +0.39 | +318 |
| SEMCACHE input and end stages | +1,358 | +0.26 | +215 |
| PPMd mixer input (PPMd still feeds the transformer) | +633 | +0.12 | +100 |
| match and grammar-match models | +66 | +0.013 | +10 |
| SSE stage | +20 | +0.004 | +3 |
| indirect models | -6 | -0.001 | -1 |
| direct models | -9 | -0.002 | -1 |

How to read the table:
- A knock-out in a running model overstates the value of components the mixers lean on. The other weights were
  trained alongside them and only re-adapt during the slice. This is why the fast-weight head shows +0.8% while the
  author's ablation gave -71 KB.
- SEMCACHE fills over the run, so the early slice understates its value. The author measured -730 KB.
- The useful result is at the bottom of the table:
  - direct and indirect models carry nothing;
  - match models and SSE carry under 0.015%.

  Removing all four would save at most the 0.9% of CPU time they use (0.45 h on the test machine) and a few KB of
  code, at a cost of about 0 to 15 KB.

## 4. Parameter tuning (running)

Each arm is scored on both slices (21.0 to 24.75M and 24.75 to 28.5M) and on the head:

| knob | arms |
|---|---|
| layer-0 mixer gain | ×0.8, ×1.25 |
| layer-1 mixer gain | ×0.8, ×1.25 |
| end-learn lr | ×0.7, ×1.4 |
| the 0.3 decay step of the layer mixers | ×0.7, ×1.4 |
| learning-rate factor for the transformer column in the layer-0 bank mixers (`build/neif2/cpu/tflr`, `NEIF_TFLR`) | ×2, ×4 |

Caveat: the layer mixers stay on the 0.3 step until stream byte 50M (10% of the stream). Gains from the gain and decay
knobs measured here may not carry over to the final phase (0.1), which covers 90% of the file.
