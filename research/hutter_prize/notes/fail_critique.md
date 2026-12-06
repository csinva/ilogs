# Critique of the report 02 plan ("examples of failure"), 2026-12-06

Summary: merges cannot give a guaranteed gain (best case 'U.S' about 1.2 KB, ceiling 24 KB). The only exact
preprocessing win found is in the header block: recode the timestamps of the 155,612 "modern" revisions against their
revision id (about 0.10 MB, range 0.08 to 0.13). The `<id>` cost is mostly unavoidable.

All numbers are the shipped transformer's nats (nats.f32 of the phrase probe), KB = nats / (8000 ln 2). They are not
the final cmix mix. Checks were CPU only, inline python, no files written.

## 1. Merges
- The chain rule makes the B measure the right kind of bound: a merged code must still pay for the choice of the phrase,
  so only the model's excess on forced units can go away. B99 ignores units forced at < 99%, so the hard ceiling is
  `inner` (nats of units 2..n).
- 'U.S' (364k): inner 134,221 nats = 24 KB, but 127.7k of that is the 'u' after `<Cap>` (0.35 nats, a real choice among
  capitalised words that the merged code still has to make). What is left for '. <Cap> s' is 6,480 nats = 1.2 KB.
  B99 = 0.4 KB, B95 = 1.4 KB.
- Positions removed by 'U.S': 1.46M symbols = 0.25% of the stream. Any context-window benefit is a few KB at most.
- Retraining sd is about 130 KB, so no merge is measurable. A PPMd / cmix-without-transformer run would show a strict
  gain, but that gain does not transfer: low-order models gain from merges exactly where the transformer already pays
  0.006 nats per unit. Do not present such a run as evidence for the shipped model.

## 2. Header block (15.7M symbols, 8.59M nats = 1.55 MB), per field
| field | n | nats/line | KB |
|---|---|---|---|
| revision id | 243,425 | 10.88 | 477.8 |
| timestamp | 243,425 | 9.02 | 396.1 |
| page id delta | 243,425 | 5.73 | 251.4 |
| username, seen before | 185,891 | 5.14 | 172.4 |
| ip | 38,028 | 17.59 | 120.7 |
| username, first time | 19,506 | 23.29 | 81.9 |
| contributor id, first time | 19,506 | 13.48 | 47.4 |
| contributor id, user seen before | 185,891 | 0.01 | 0.2 |
| structure lines | 730,275 | 0.00 | 0.2 |

- Coding (`src/readalike_prepr/phda9_preprocess.h`, `encode_txt_wit`): headers are moved to a block after the body;
  page id = delta to the previous page in the reordered order; timestamp = `YYddd:secs`; revision and contributor ids
  are literal. The decompressor has no order file (`sort()` in `article_reorder.h` sorts pages by id), so the page ids
  carry the permutation.
- Page ids: 251 KB. The 172,277 reordered pages cost 224 KB; the order file itself compresses to 201 KB with cmix, and
  log2(n!) for them is 343 KB. The 71k appended pages cost 27.5 KB. At most about 20 KB to gain. Unavoidable.
- Revision ids split in two: 87,813 "legacy" ids (< 17M, assigned at the 2005 migration in page id order, rev - pid
  nearly constant) cost 2.32 nats = 36.8 KB, and the ideal (delta in page order) is about 30 KB: nothing to gain.
  155,612 "modern" ids cost 15.72 nats = 441 KB, which is their entropy (uniform over the range is 17.1). Unavoidable.
- Timestamps: legacy 11.79 nats = 186.7 KB (arbitrary 2002 to 2005 times, no structure found). Modern 7.46 nats =
  209.4 KB, but for modern ids the timestamp is monotone in the revision id (16 inversions in 143,791 above 25M).
  Sorted by revision id, the order-0 entropy of the time delta is 5.28 nats (148 KB); of `dt - round(rate * drev)` with
  the rate from the previous 64 pairs it is 3.79 nats (106 KB, 1.8% escapes add about 8 KB); two-sided interpolation
  gives about 2.9 nats (80 KB). Saving: 209 -> 80 to 114 KB, i.e. 0.095 to 0.13 MB, exact and lossless.
- Contributor ids are already free once the user name has been seen (0.01 nats). No dictionary needed.

## 3. Other
- Interlanguage block: 1.44 MB. Links whose text differs from the previous link: 427,270 at 13.77 nats = 1.06 MB
  (foreign titles, real information). Repeated text already costs 1.05 nats. Non-link text 345 KB. No exact win found.
- The trigram row "id > <rare digits>" (317k at 9.2 nats) mixes modern revision ids, legacy ids and first-time
  contributor ids. It should be replaced in the report by the per-field table above.

## Recommendations (expected MB, certainty)
1. Timestamp column for modern revisions: about 0.10 MB (0.08 to 0.13), high certainty. Measure it without retraining
   noise: (a) code the residual column with a small order-0 adaptive coder outside the transformer, cost known exactly
   on CPU; (b) evaluate the shipped weights on the edited header block only (body nats are unchanged since the block
   comes after the body). Gain = old tail nats - new tail nats - column bytes - code bytes.
2. Merges: do not implement for compression. If one is wanted as a demonstration, 'U.S' is the only candidate and its
   expected gain is about 1 KB, below anything measurable.
3. Legacy revision ids in page order, page ids: <= 20 KB each, low priority.

## 4. Follow-up: timestamp column implemented and measured (fx2 stream), and the neif 2.0 check

Summary: the transform is exact (whole text round trip byte-identical, 155,612 timestamps moved, side column
89,396 B = 4.60 bits each), but with frozen weights the edited tail is worse, not better: net -243 KB (shipped 6m-q4)
and -187 KB (v1). The frozen models pay 16 nats on every record without a timestamp line. A gain needs retraining;
the expected value then is about +105 KB in transformer nats (about +58 KB at the 0.76 pass-through). cmix-neif 2.0
already has this transform in causal form, and the two-sided column does not beat it (89.4 vs 88.9 KB).

Files: `scripts/fail/ts_transform.py` (forward, inverse, coder, `test` and `build`), `scripts/fail/ts_column.cpp`
(C++ decoder, 93 lines, restores the header block byte-identically from the Python column), `scripts/fail/ts_tail_data.py`,
`scripts/ilhp01_ts_ppmd.sbatch`, `sweeps/s_ts.txt`, data in `/data20/chandan.singh/hutter/fail/ts/{true,none,del,const}`
(13 GB each), rows `ts_*` of `results/score.jsonl`.

Tail piece (header + interlanguage blocks, 31.59M symbols), transformer bytes = nats / (8 ln 2):

| arm | priors | 6m-q4 | v1 |
|---|---|---|---|
| true: unedited | full history (train_data) | 2,990,146 | 2,972,078 |
| none: unedited | PPMd started 60M symbols before the tail | 3,094,551 | 3,076,669 |
| del: timestamp lines deleted | same | 3,243,918 | 3,170,424 |
| const: lines replaced by a fixed legacy time | same | 3,398,283 | 3,374,257 |

Net with frozen weights (del): none - del - 89,396 (column) - about 3,900 (decoder code, UPX -9 delta of a static test
binary, an upper bound) = -242,663 B (6m-q4), -187,051 B (v1).

By field, KB (6m-q4; none / del): modern timestamps 209.8 / 0; the line after a modern revision id 0 / 346.8;
contributor lines of modern records 357.7 / 368.8; everything else within 0.6. So after retraining the old cost of
209.8 KB goes away, up to 11 KB may stay (contributor lines lose the time as context), and the column costs 89.4 KB.

The full-stream PPMd rerun was not done: it takes about 7 h per stream (14.7 GB page file on NFS). `none` vs `true`
shows what the short history costs (+3.5%), equally for all arms.

cmix-neif 2.0 (`/data20/chandan.singh/hutter/ext/neif2/src`, `src/readalike_prepr/header_sort.h`, `src/metablock.h`,
`src/timestamp_algebra.h`, README 4.7): part A keeps page id delta and revision id in stream order (legacy ids as a
remainder against an interpolation over page ids); part B (timestamp, contributor) is sorted by revision id; a modern
timestamp is written as the decimal delta to the previous one, with a forecast (slope of the last 9 records) fed to
the models as known bytes. With my coder, causal prediction costs: plain delta 139.1 KB, delta with the revision step
as context 109.1 KB, slope of the last 9 records as predictor 88.9 KB, two-sided 89.4 KB. So the residual idea is
already in neif 2.0 and the two-sided variant adds nothing. What neif 2.0 actually pays for these deltas was not
measured (no build yet); if it is well above 89 KB, a dedicated coder for the delta would be the remaining lever.

## Reproducibility
Parse the tail of `/data20/chandan.singh/hutter/train_data/ppmd_run/.ready4cmix` from `make_lbpe_data.MAIN`: two
length lines, header block, interlanguage block. Encode each line with `make_lbpe_data.Codec(english(), 'wrt')`,
check that the concatenation equals the end of `/data20/chandan.singh/hutter/fail/wrt_full.bin`, and sum
`/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32` (offset +6) per line type. Page id = cumulative
sum of the `>N` lines; revision id = first `id>` after it; timestamp `YYddd:secs` -> seconds (year YY+2001, month
ddd//31+1, day ddd%31+1). Legacy = revision id < 17,000,000. Python: `/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python`.
