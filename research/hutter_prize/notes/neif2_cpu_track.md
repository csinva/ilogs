# cmix-neif 2.0 CPU track: time profile, size map, knock-outs, tuning, fxcm removal (2026-12-06)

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
- **Tuning ([Sec. 4](#sec-4)).** Ten exact arms: layer-0/1 gain, end-learn lr, decay step, tf column lr. None gains on either
  article slice; each arm with any effect costs +3 to +105 KB over the full file (mean of the two slices). The current settings stay.
- **fxcm removal ([Sec. 5](#sec-5)).** Removing fxcm's 531 per-context mixer inputs costs about +230 KB over the full file
  (+250 KB if the direct, indirect and SSE stages are also dropped). It frees only 2 to 4% of CPU time, which is within
  timing noise and far from the 10% goal. Dropped.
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

## 3. Component knock-outs in the text body <a id="sec-3"></a>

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

## 4. Parameter tuning <a id="sec-4"></a>

All ten arms are worse than the control on both article slices, or have no effect. The current settings are a local optimum
for every knob tried, so there is no gain to claim. Data: `results/neif2_cpu_tuning.json`.

Delta coded bytes vs `ko_ctl` (exact coder cost; full file = slice % x 82.549 MB):

| knob | head 0-13.02M | slice 21-24.75M | slice 24.75-28.5M | full file (KB, slice 1 / 2) | verdict |
|---|---:|---:|---:|---:|---|
| layer-0 gain x0.8 | +162 | +41 | +23 | +6.4 / +2.9 | worse |
| layer-0 gain x1.25 | +232 | +84 | +89 | +13.3 / +11.3 | worse |
| layer-1 gain x0.8 | -2 | +38 | +21 | +6.0 / +2.6 | worse |
| layer-1 gain x1.25 | +351 | +35 | +79 | +5.5 / +10.1 | worse |
| end-learn lr x0.7 | +789 | +664 | +795 | +104.9 / +101.3 | worse |
| end-learn lr x1.4 | +106 | +26 | +6 | +4.1 / +0.8 | worse |
| 0.3 decay step x0.7 | 0 | 0 | 0 | 0 | no effect (step lies outside 0-28.5M) |
| 0.3 decay step x1.4 | 0 | 0 | 0 | 0 | no effect (same) |
| tf column lr x2 | +97 | +32 | +37 | +5.1 / +4.7 | worse |
| tf column lr x4 | +154 | +58 | +80 | +9.2 / +10.1 | worse |

The decay-step arms could only be scored past byte 50M. That needs a run of more than 7 h per arm, which this round did not include.

## 5. Removing fxcm's per-context mixer inputs <a id="sec-5"></a>

Builds (`build/neif2/cpu/rma`, `rmc`, from `ko` with `-DRM_FXCM`, `-DRM_EXTRA`). The inputs are removed, not zeroed:
- **rma**: the per-context fxcm inputs are removed from layer 0, which drops from 563 to 34 inputs (fxcm keeps 2 of its 531). fxcm's own final mix stays as a layer-0 input and as the layer-1 input.
- **rmc**: rma, plus the direct and indirect models removed and SSE removed (SSE keeps context updates only). Match was kept: it costs +0.013% and under 0.3% of CPU.
- **fxoff**: rma, plus fxcm's final mix taken out of layer 1 from byte 21M (`NEIF_KO=8194`).

The four arms ran at the same time on one node (voyage-gpu-17, job 2658390, 0-28.5M). Code bytes are unpacked; packed they are about 0.31x.

| arm | head | slice 1 | slice 2 | full file (KB) | user CPU vs m_ctl | code bytes |
|---|---:|---:|---:|---:|---:|---:|
| rma | +10,118 | +1,426 | +1,797 | +226 / +229 | -2.1% | -576 |
| rmc | +13,190 | +1,543 | +1,960 | +244 / +250 | -3.9% | -2,368 |
| fxoff | +10,118 | +5,272 | +4,783 | +833 / +609 | -2.5% | -576 |

- **Cost.** Removing fxcm's per-context inputs costs about 230 KB over the full file. The 0.39% zeroing knock-out ([Sec. 3](#sec-3)) gave about the same, so zeroing was a fair proxy.
- **Time.** The CPU saved is 2 to 4% of the 0-28.5M run. That is at the noise level: the tuning arms do the same work as `ko_ctl`, yet their user time varies from -4.1% to +0.3%. The goal of freeing at least 10% is not reached.
- **Why.** Most of fxcm's 14.8% CPU share goes to computing its context models. Those still have to run to feed fxcm's own final mix, which carries most of fxcm's value (fxoff: +0.74 to +1.0%).
- **Verdict.** Drop it. Variant (b), keeping the top 25% of inputs, was not built: removing all of the inputs frees under 4%, so keeping a quarter of them cannot reach 10%.

