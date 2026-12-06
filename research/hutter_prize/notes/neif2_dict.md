# cmix-neif 2.0: regrouped word dictionary (2026-12-06)

Summary. The fx2 dictionary regrouping (`scripts/lbpe/dict_cluster.py`, wcl2: -0.0028 nats/symbol on fx2) is ported to
neif2's 54,857-word dictionary. On enwik9 word pairs, held-out mutual information of the first code byte rises from 0.824 to
1.030 (+0.206). For first byte plus 3-byte sub-block it rises from 1.062 to 1.204 (+0.142). The gain is about as large as on
fx2 (0.819 -> 1.009), so the gate passed. Same words, same code length per word.
- A dev harness runs every decoder stage after the model on an encoder-side coder stream. On the original stream it
  gives back enwik9 byte for byte (ROUNDTRIP OK).
- The regrouped training package (job 2660646) and the single GPU arm dict_e8 (8 epochs of continued QAT, control
  t1a_e8) are pending.
- Handicap: 54,718 of 54,857 words change code. No token permutation can carry the shipped weights over. The change in
  hint bytes is not measured.

## 1. Feasibility (from the source)

- **Dictionary derivation.** The compressor derives the dictionary at run time
  (`src/preprocess/dict_derive.cpp`, `BuildDictFromInput`). It counts words in enwik9, then applies the 47,166 B hint
  package:
  - H1: deletions;
  - H2: insertions;
  - H3: band per word;
  - Perm codes: order of bands 1 and 2;
  - bands 3 and 4: an online clustering whose choices the hints code (`DeriveRuns`).

  The result equals `dictionary/english.dic`. NOTICE.md says bands 3+4 were ordered offline with embedding models.
  They are alphabetical inside each 80-word sub-block: 637 alphabetical runs = 637 sub-blocks.
- **Code plan** (`dictionary.cpp` CodeWord), by rank r:

  | ranks | code |
  |---|---|
  | r < 80 | 1 byte |
  | 80 to 3,919 | 2 bytes: 48 first-byte blocks of 80 |
  | 3,920 to 44,879 | 3 bytes: 16 classes x 32 sub-blocks of 80 |
  | from 44,880 | 3 bytes: 16 classes x 16 sub-blocks; 9,977 words used |

- **The decoder never sees the hints.** It rebuilds the dictionary from slot 1, the dictionary article
  (`text_start_pack.h` `Dekodieren` / `DateiAusSlot`). Slot 1 accepts any word order, so a regrouped dictionary stays a
  valid stream.
- **Training package.** The package tools read `.dict` directly; no derivation runs. `build_package.sh` takes
  `DICT=<file>` and `DICT_SHA=<sha256>`, so a regrouped package needs no tool change.
- **Hint bytes are not measured.** A real entry needs a hint package that derives the new order, and the hint writer
  is not in the source (it is in the author's development tree). The cheap path is to run the deterministic regrouping
  inside the compressor on enwik9 statistics, as neif2 already does for `DeriveRuns`, with integer arithmetic. Then the
  hint bytes stay as they are, and the cost is an estimated few KB of program and minutes of compression time.
  Not built.
- **No warm-start permutation.** Regrouping changes the byte sequence of each word. It is not a relabelling of the 208
  token ids, so no permutation of embedding/unembedding rows preserves the shipped function. dict_e8 starts from the
  shipped weights and must relearn the moved codes.

## 2. Method

`scripts/neif2/dict/dict_regroup.py` uses the exchange and MI functions of `dict_cluster.py`. Job:
`ilhp01_dict_regroup.sbatch` (2660631, P4, 16 CPUs, about 3 min).
- **Pairs.** (word, space, word) pairs over raw enwik9 in 24 MB chunks. Every 10th chunk is held out: 68.0M training
  pairs, 7.7M held-out pairs.
- **wcl1.** Learns the first byte inside each band by balanced exchange. Capacities are kept, the 1-byte words are fixed,
  12 rounds, and the round with the best held-out MI is kept.
- **wcl2.** Learns the 3-byte sub-blocks inside each first-byte class: 8 rounds, alphabetical inside a sub-block (neif2's
  convention).
- **Output.** `/data20/chandan.singh/hutter/build/neif2/dict/english_wcl2.dic`, log `dict_regroup_log.json`.

## 3. Gate: held-out mutual information (bits)

| class definition | neif2 english.dic | wcl1 | wcl2 |
|---|---:|---:|---:|
| first code byte | 0.824 | 1.030 (+0.206) | 1.030 (+0.206) |
| first byte + 3-byte sub-block | 1.062 | 1.165 (+0.103) | 1.204 (+0.142) |

The gate needed a gain of at least 0.02; the measured gain is 0.14 to 0.21.

Handicap for a warm start (wcl2 against english.dic):

| measure | value |
|---|---:|
| words whose code changes | 54,718 of 54,857 (56% of word-pair mass) |
| words whose first byte changes | 43,940 (32% of pair mass) |
| alphabetical runs after word 3,921 | 636, vs 637 in english.dic (article run marks unchanged) |

## 4. Round-trip harness

- **Build.** `build/neif2/dict/cbase` is a copy of the costdump build source (`cpu/base`) with two dev switches in
  `runner.cpp`. Built with `ilhp01_cpu_build.sbatch` (job 2660632); cmix sha256 df2bba47.
  - `NEIF_DICT_OVERRIDE=<file>`: the `-e` path copies the file to `.dict` instead of deriving it.
  - `NEIF_RT_STREAM=<coder stream>`: runs, in this order:
    1. text start unpack;
    2. dictionary from slot 1;
    3. rule stages;
    4. ip / metablock / census unpack;
    5. dictionary decode;
    6. phda9, census, comment and order inverses.

    It writes `enwik9_uncompressed`.
- **What it covers.** The release binary only runs on the whole enwik9 (E178 on a prefix), so a real compress plus
  decompress round trip on a prefix is not possible. The model runs the same way in both directions. The harness
  therefore covers every stage a dictionary change touches.
- **Script.** `scripts/neif2/dict/ilhp01_dict_rt.sbatch` (STREAM, DICT, TAG).
- **Original stream** (`trainwork/pkg_full/runs/bed/censpruef_strom.bin`, job 2660633): `rt rc=0`, `SLOT1 DICT OK`,
  **ROUNDTRIP OK**. 1 min 33 s, 1.2 GB peak memory.
- **Regrouped stream:** pending (run after the package job's bed step).

## 5. Result

dict_e8 is pending. The plan:
- **Package.** `ilhp01_dict_package.sbatch` (job 2660646, P4, `--time 07:10:00` = 1.5 x the 4:46 of the original
  package job) writes `build/neif2/dict/pkg`.
- **Arm.** dict_e8 is continued QAT from the shipped weights (no permutation possible), 8 epochs, cosine 0.2 -> 0.025,
  base qat_cont, strict full-stream score. Sweep: `sweeps/nt_dict.txt`.
- **Comparison.** Against t1a_e8 (1.403258 bits/token, 0.9726640 nats x 487,298,491 positions), on total nats, since
  the positions differ between the two streams.
- **dS.** dS = delta total bits / 8 x 0.75, plus 2 x the change in order-0 code bytes (shipped 3,673,329). The
  hint-byte change is not counted.

## 6. Cost

- CPU so far: regroup about 3 min x 16 CPUs, build 1 min x 8, round trip 1.5 min x 2. In all, well under 1 node-hour.
- Pending: the package (about 5 h x 8 CPUs) and dict_e8 (about 4 H100-hours, 1 GPU on P3).

## Pinning hard-coded words (2026-12-06)
- First package (job 2660646) failed with "NO ANCHOR": the neif2 source hard-codes word codes (e.g. "page" = `df 98` in anchor `20204c2fdf984e0a`).
- `find_hardcoded.py` found 327 words whose code bytes appear in the source; `dict_regroup.py --pin pin_v1.json` keeps them at their original codes -> `english_wcl2_pin1.dic`.
- First-byte MI (held-out word pairs, bits): original 0.824, unpinned 1.030, pinned 1.015 (first byte + 3-byte sub-block: 1.062 / 1.204 / 1.193).
- Still 54,407 words change code (52.7% of pair mass), 43,721 change first byte (29.4%).
- Dry check (job 2660675): all 243,425 anchors found; canonical stream 508,139,578 B (unchanged); coder stream 501,059,505 B vs 501,062,281 B (-2,776 B, so a few code-dependent rules still fire differently). Package with the pinned dictionary resubmitted; its round-trip acceptance is the correctness gate.
