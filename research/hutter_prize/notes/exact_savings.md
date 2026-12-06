# Exact (lossless, no-training) byte savings ledger, 2026-12-06

Summary: on fx2-cmix-T / v1 the packed program can shrink from 184,744 B to 134,448 B per copy (-50,296 B, counted
twice = -100.6 KB of S) with packer, linker and compiler flags plus three small source patches, each checked to write
byte-identical output on a stream prefix. Stream-side exact wins are small: interlanguage links equal to the page
title (36 to 53 KB, estimated) and a custom coder for the article order (-15.0 KB, verified). The weights hold nothing
more except tensor names (-11 KB). **The base has since changed to cmix-neif 2.0; Sec. B retargets the hunt, Sec. A
is kept because most binary items are methods that transfer.**

Scripts: `research/hutter_prize/scripts/exact/`. Work dirs: `/data20/chandan.singh/hutter/build/exact/` (fx2 / v1) and
`/data20/chandan.singh/hutter/build/exact_neif2/` (neif2). Nothing in `build/fx2-cmix-T`, `build/v1` or `build/neif2`
was modified. Status words: verified = built and byte-identical output or exact round trip on CPU; computed = exact
number from a script, not built into the program; estimated = from the shipped transformer's nats or a prefix.

## A. fx2-cmix-T / v1 (S counts the program twice; v1 program 184,744 B, compressor 3,324,077 B)

| # | item | net bytes of S | status | touches | transfers to neif2? |
|---|---|---|---|---|---|
| A1 | upx 5.1.1 `--ultra-brute` (LZMA) instead of `upx-ucl -9` | -35,384 (184,744 -> 167,052 per copy) | verified (dict, stream prefix, round trip identical) | packer only | see B |
| A2 | link flags `-no-pie -Wl,--no-eh-frame-hdr -Wl,-O2 -Wl,-z,norelro` | -11,672 (-> 161,216) | verified | link | see B |
| A3 | `-fno-asynchronous-unwind-tables -fno-unwind-tables` (+ `-fno-exceptions` for the transformer objects): drops .eh_frame | -16,264 (-> 153,084) | verified | compile flags | see B |
| A4 | no LSTM: without the transformer the byte mixer carries the PPMd distribution (`patches/nolstm.patch`); the LSTM only served the dictionary and order files | -25,704 (-> 140,232 on top of A3) | verified (stream prefix, round trip) | predictor.cpp, byte-mixer | n/a if neif2 has no LSTM |
| A5 | dictionary coded with the transformer (`cmix -n english.dic.tfin --transformer`, `patches/dict_tf.patch`) | -2,216 (100,096 -> 98,988 per copy) | computed (size measured; self-extraction test not finished) | self_extract.h, build script | no (dictionary built in) |
| A6 | load-time transformer code at `-Oz` (`patches/cold_oz.patch`) | -5,880 (-> 150,144 on top of A3) | verified | makefile | method transfers |
| A7 | usage text and option cross-checks removed (`patches/quiet.patch`) | -4,168 (-> 151,000 on top of A3) | verified | runner.cpp | method transfers |
| A8 | `-DNDEBUG` | -856 | verified | compile flags | method transfers |
| A1-A8 without A5 | all together (`var/all`) | **-100,592** (-> 134,448 per copy) | verified (stream prefix + round trip; dictionary differs by design, 100,802 B with `-c`) | | |
| A9 | article order: run / rank-gap coder (`order_coder.py`, C++ decoder `order_decode.cpp`, 2.8 KB object) | -15.0 KB (201,042 -> 185,964 + 114 B; minus about 1.4 KB of decoder code) | verified (python and C++ round trip) | compressor only | check B |
| A10 | interlanguage link text equal to the page title written empty (`lang_title_transform.py`, an involution) | -36 to -53 KB | estimated from transformer nats; text round trip verified (244,184 lines, text -2,125,809 B) | tail only; needs C++ in phda9_preprocess.h and one tail scoring | check B |
| A11 | tensor names and shapes by reference to the same tensor of an earlier block | -11.0 KB (6,706 -> about 935 B per copy) | computed (`wcost.py`: names 5,037 B, meta 1,669 B, 56 templates of 434 tensors) | weight container | owner: weights agent |
| A12 | calibration of extreme probabilities (p within 16/65536 of 0 or 1 is too cautious) | about -10 to -20 KB | estimated on an 8 MB replay prefix (`enc_hist.py`); needs one whole-stream replay; changes predictions | predictor | check B |
| A13 | ISBN-10 check digit | <= 11.0 KB | computed ceiling (29,701 digits, 2.06 nats each); body change, needs retraining | body | low |

Checked, nothing to gain (fx2): int4 codes by row, column, row scale, tensor (`wprobe_ctx.py`, `wprobe_scale.py`:
all under 3 KB before side information); fp32-as-bf16 and row scales (`wprobe_float.py`: under 1 KB); dictionary
rewrites for cmix (front coding, reversal: 100,096 is the best) and unused dictionary words (0 of 44,515); coder
floor itself (clamped decisions cost about 110 B per 8 MB); header block user names (adaptive order-1 models cost
220 to 258 KB against the transformer's 172 KB), revision ids against a page-id envelope (480 KB against 441 KB),
legacy timestamps per user (196 KB against 187 KB); article order through the transformer (203,879 B).

## B. cmix-neif 2.0 (S = 93,388,956 B = comp9 4,042,564 + archive9 89,346,392)

Read: `/data20/chandan.singh/hutter/ext/neif2/src` (README.md Sec. 3.9, 4.6 to 4.9, 6; CHANGES.md; makefile;
build_and_construct_comp.sh; src/bit_head_weights.h; src/readalike_prepr/order_codec.h). No neif2 build was made by me
(`build/exact_neif2/` is unused); the numbers below are from the package's own tables and from its source files.

Result: **no item of Sec. A transfers as a new saving.** neif2 already contains each of them, usually in a stronger form.

| fx2 item | state in neif2 | evidence | left to gain |
|---|---|---|---|
| A1 packer | own two-stage context-mixing packer for x86-64 code; 183,885 B decompressor against 313,852 B with upx 5.1.1 `--ultra-brute` | README Sec. 4.9 | none from packer options |
| A2, A3, A8 flags | `-no-pie`, `--icf=all`, `-z norelro`, `--build-id=none`, `-fno-unwind-tables -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -DNDEBUG`, .eh_frame removed, section headers stripped, symbol ordering for the packer | makefile lines 20 to 66, build script lines 60 to 105 | none |
| A4 no LSTM | the online byte LSTM is removed; BITLSTM has no backward pass | CHANGES.md group 6 and 5 | none |
| A5 dictionary | not shipped at all: the compressor derives it from enwik9 plus a 47,166 B hint package, the decompressor reads it from the first article of the stream | build script lines 165 to 180 | none |
| A6 cold code at -Oz | cold group at -Oz, load-time transformer sources at -Oz, compressor-only code (81,038 B) cut out of the decompressor | makefile lines 36, 63, 82 | none |
| A7 messages | error codes `E<n>` in place of messages | README Sec. 3.9 | none |
| A9 article order | rule plus residual: the order is predicted from page features, the residual is 40,694 B (mine: 185,964 B for the full order) | order_codec.h, data/new_article_order | none |
| A10 title in interlanguage links | done, and also for the first bold text and category sort keys | CHANGES.md group 4 | none |
| A11 tensor names | container FX2TFWP5 is entropy coded end to end (byte entropy 7.9999 bits, no strings, xz gives +247 B) with bits-back permutation coding | measured on the .c5 file | owner: weights agent; nothing visible from outside |
| A12 extreme probabilities | floor stage with a 32-bit probability behind BITLSTM, SSE and mixer output blended | CHANGES.md group 6 | none |
| A13 ISBN | check digit leaves the stream | CHANGES.md group 4 | none |
| timestamps / revision ids (item 1 of the brief) | legacy revision ids as remainders against an interpolation over the page id; timestamp forecast along the slope of the last records | README Sec. 4.7 | check whether the forecast uses the revision id of the same record, as our transform does: if it only uses the previous records, the two-sided interpolation (2.9 nats against 3.8) may still give 20 to 30 KB; needs their metadata coder's per-field costs, which only a full run prints |

Checked on neif2 itself, nothing to gain:
- BITLSTM weights (49,158 B in .rodata, exponent plane then sign + 4-bit mantissa plane; packed 22,697 B per copy):
  order-0 entropy of the two planes is 10,367 + 14,463 = 24,830 B, so the packer is already 2.1 KB under order 0.
  A dedicated coder could gain at most a few hundred bytes per copy.
- comp9 fixed blocks other than the weights: 86,497 B for hints (47,166 B raw) + order residual (40,694 B raw) +
  header. Both inputs are already coded data; the helper coder removes about 1.5 KB.

Where a further exact saving in neif2 could still be (not measured; each needs a neif2 build and a full or replay run,
49 h, since no per-symbol cost file of neif2 exists yet):
1. Per-field cost table of the metadata block (3.74 MB, 2.39 bits per byte, the most expensive part) and of the census
   metadata block (9.3 MB), as `notes/fail_critique.md` did for fx2. First thing to produce once a neif2 run exists.
2. The packed program is 395,323 B over both files, now larger than every other non-weight part. Function-level size
   map of `cmix.unpacked.map` (the build keeps it) to rank what SEMCACHE, the census transform and the text rules cost.
3. Weight container: left to the weights agent.

Note for the agent building neif2: `scripts/exact/build_variant.sh` (flags / patch variant, pack, check that a stream
prefix and a round trip are byte-identical) and `enc_hist.py` (cost by probability band) are written for the fx2 tree
but are small enough to adapt; `cmix.unpacked.map` and `cmix.unpacked` from your build are the inputs for item 2.

## Reproducibility

<details><summary>Prompt</summary>

Reproduce `research/hutter_prize/notes/exact_savings.md`. Python: `/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python`;
toolchain `/data20/chandan.singh/hutter/toolchain/bin` (clang 17, upx 5.1.1 as `upx`, upx 3.96 as `upx-ucl`). All scripts
in `research/hutter_prize/scripts/exact/`, outputs in `/data20/chandan.singh/hutter/build/exact/`. CPU only.
1. Binary (Sec. A1 to A8): `build_variant.sh <name> [-c cmix cflags] [-t transformer cflags] [-l link flags] [-p patch]`
   copies `/data20/chandan.singh/hutter/build/v1/src_tree`, builds with PGO, packs with `upx --ultra-brute` and
   `upx-ucl -9`, then checks `cmix -c english.dic` against v1's `comp_dict` and `cmix -n` / `-d` on
   `build/v1/roundtrip_small/in` with `--transformer build/v1/weights/v1.tfwc2` against v1's `out.cmix`. Variants run:
   base; link (`-l "-no-pie -Wl,--no-eh-frame-hdr -Wl,-O2 -Wl,-z,norelro"`); noeh (link + `-c "-fno-asynchronous-unwind-tables
   -fno-unwind-tables" -t "... -fno-exceptions"`); noeh_ndebug; nolstm, coldoz, quiet (noeh + one patch of `patches/`);
   all (noeh_ndebug + the three patches); final (all + `patches/dict_tf.patch`; `assemble.sh final` then builds run/cmix
   and tests both self-extraction paths; that test was not run). About 4 min build + 12 min check each, 2 cores.
2. Article order: `order_coder.py` (python round trip, size), `order_decode.cpp` (C++ decoder, compare with the file).
3. Tail: `tail_lib.py` (lines of the header / interlanguage blocks with the nats of
   `/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32`, offset +6), `hdr_parse.py`, `lang_title.py`
   (estimate), `lang_title_transform.py test` (round trip) and `build --out DIR` (stream for the tail scoring of
   `scripts/fail/ts_tail_data.py`), `isbn_probe.py`.
4. Weights: `wcost.py` (cost by part of `v1.tfwc2`, re-encodes it byte-identically), `wprobe_ctx.py`, `wprobe_scale.py`,
   `wprobe_float.py`. Dictionary: `dict_unused.py`, `make_dict_tfin.py`.
5. Coder floor: `patches/enc_hist.patch` build, `ENC_HIST=hist.bin cmix -n build/speed/bench/in_8M out
   --load-transformer-probs in_8M.f16 --transformer v1.tfwc2`, then `enc_hist.py hist.bin`.
6. neif2 (Sec. B): read the files named there; BITLSTM plane entropies from `src/bit_head_weights.h` (first 24,579
   bytes of kBlobW are exponents, the rest sign + mantissa); byte entropy and xz size of the `.c5` container.
</details>
