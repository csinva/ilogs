# cmix-neif 2.0: what each field of the stream head costs (2026-12-06)

Summary. I measured the exact coder cost of every byte in the first 15,282,095 bytes of the coder stream: the metadata
block, the census line and the text start (3.05% of the stream). The total is 2,870,138 B. This equals the coder's own
output at that point to the byte, and it agrees with the published curve (2,515,381 B at the end of the census line
against 2.517 MB at 2.6%). The three parts:

| part | coded |
|---|---:|
| metadata block | 1,120,577 B |
| census line | 1,394,804 B |
| text start | 354,757 B |

The cost is close to what the obvious structures allow:
- Revision ids written in full cost 23.07 bits each. An order-0 bound on their value is 23.5 bits.
- The modern timestamp deltas cost 88.8 KB. A standalone coder using the same forecast gets 88.9 KB.
- On each census field, the coder beats an adaptive order-0 token coder by 30 to 40%.
- On repeated contributor names, it beats move-to-front and frequency rank coding: 5.1 bits per line in the first
  half of the article, 6.4 over the whole of it.

Conclusion: T5 and T6 are worth tens of KB at most, below the plan's estimates (-0.1 and -0.03 MB). Data:
`results/neif2_fieldcost.json`.

## 1. Method

- **Instrumented build (dev only).** `build/neif2/cpu/base` is a plain build of the neif2 source (`make cmix`,
  clang 18, no PGO, LTO or packing) with a small patch (`src/costdump.h`, `coder/encoder.cpp`, `runner.cpp`):
  - Every coded bit adds log2(old range / new range) of the arithmetic coder interval to a counter.
  - `NEIF_COSTDUMP=<prefix>` writes the stream byte and its bits for each stream byte.
  - `NEIF_COSTSTOP=<n>` prints the total after n stream bytes and exits.
- **Validation.** The dumped stream equals the canonical coder stream, and the summed bits equal the coder output
  bytes. This is the replacement for the readat harness (H2), which samples archive9 in 1 MiB steps and whose `tr`
  pipe buffered all progress lines.
- **Running it.**
  - Job script: `scripts/neif2/cpu/ilhp01_cpu_cost.sbatch` (`BIN, TAG, STOP, DUMP`).
  - A plain build carries no payload. The script appends the self-path mark that `self_extract.h` reads, pointing at
    a copy of the release comp9 for hints, article order and weights.
  - Cost: 1 core, RSS 10.2 GB, 54 min to byte 15.28M.
- **Field labels.** `scripts/neif2/cpu/fieldparse.py` labels each byte from the stream form:
  - parts A and B: `metablock_form.h`;
  - census line: `censblock_seite.h`; the token labels come from `censpruef_skala.tsv` of the bed run (field per
    token in token order);
  - text start: slots 1 to 3.
- **Analysis scripts.** `fieldcost.py` (tables), `census_tokent.py` (order-0 token bound), `census_resid.py`
  (parametric residual coder), `slot2_cost.py` (contributor article).

## 2. Metadata block (1.12 MB)

| field | stream bytes | coded KB | bits per byte | note |
|---|---:|---:|---:|---|
| revid written in full (>= 17M, 4 base-100 digits) | 622,448 | 448.8 | 5.77 | 155,612 pages, 23.07 bits per revid |
| page id delta | 679,975 | 192.6 | 2.27 | 6.3 bits per page |
| timestamp, rank < 87,813, seconds | 263,439 | 139.4 | 4.23 | old pages, last edit before the 1.5 conversion |
| timestamp, rank < 87,813, day/month | 175,626 | 39.6 | 1.81 | |
| timestamp, rank < 87,813, year | 87,813 | 13.6 | 1.24 | 17.6 bits per old timestamp in total |
| IPv4 contributors (0x04 + 8 base-100 digits) | 320,535 | 117.1 | 2.92 | 35,615 records, 26,258 distinct, 26.3 bits each |
| timestamp delta, rank >= 87,813 | 305,947 | 88.8 | 2.32 | 155,612 records, 4.57 bits each |
| user id | 131,915 | 45.4 | 2.75 | 19,506 new names, 18.6 bits each |
| revid interpolation residual (< 17M) | 192,252 | 16.3 | 0.68 | |
| name marks: new 7.9 KB, repeat 8.3 KB; line ends, tabs, restrictions | | 18.8 | | |

Why there is no room:
- **Revision ids.** For the ids written in full:
  - order-0 value bound (buckets of 2^14 plus uniform inside): 23.5 bits;
  - lower bound from page id: no help (24.5 bits);
  - sorted gaps plus a random permutation: 8.1 + 15.8 = 23.9 bits.

  The coder pays 23.07 bits.
- **Old timestamps.**
  - Records within 60 s of the previous rank cost 7.7 bits. They are 17% of the old records.
  - Records more than a week apart cost 21.6 bits.
  - This is near what a delta-or-absolute code would pay.
- **Modern timestamps.** 88.8 KB, the same as the standalone coders of the fx2 study (88.9 / 89.4 KB).

## 3. Census line (1.39 MB)

- **Overall.**
  - Values with their closing tabs: 1.328 MB.
  - Variant flags: 44.0 KB.
  - Gaps, states, title codes, page symbols and the head: the rest.
- **Field order matters.** The first field of a record that carries a piece of information pays for it. For example,
  in the records where DENS_MI precedes DENS_KM and the land areas, it costs 12.3 bits per token, and DENS_KM behind
  it costs 0.48 bits.

| field | tokens | coded KB | bits per token |
|---|---:|---:|---:|
| INC_PC | 35,536 | 61.7 | 13.9 |
| DENS_MI | 35,945 | 55.3 | 12.3 |
| LON | 20,079 | 54.5 | 21.7 |
| INC_HH | 35,637 | 54.3 | 12.2 |
| LAT | 20,079 | 53.8 | 21.4 |
| INC_M | 35,798 | 53.8 | 12.0 |
| INC_FAM | 35,637 | 52.1 | 11.7 |
| INC_F | 35,798 | 51.8 | 11.6 |
| POP_I | 31,790 | 51.3 | 12.9 |
| R0, HH, HU | | 36 to 38 each | about 8.5 |
| about 50 other fields | | under 34 each | |

Headroom checks against the coder's real cost:
- **Adaptive order-0 cost of the token strings per field:** 1.84 MB for the values, against 1.27 MB coded.
- **Adaptive two-sided geometric residual model per field:** worse than the coder on every field.

The CM with its injected contexts (field label, scale byte, kNN and ridge estimates) is already far ahead of both. A
gain needs better estimators, not better token coding. Each 0.1 bit per token is 25 KB over the 2.0M tokens.

## 4. Text start (355 KB)

| slot | stream bytes | coded KB | note |
|---|---:|---:|---|
| 1 dictionary article (54,857 words, semantic order) | 490,362 | 121.5 | 17.7 bits per word; a sorted list plus the permutation would cost about 24 |
| 2 contributor names (one line per named record) | 1,685,372 | 231.0 | 185,891 repeated names 149.4 KB (6.43 bits per line); 19,506 new names 81.6 KB (33.5 bits per line) |
| 3 census pseudo article | | 2.3 | |

Repeated names, measured on the first 127k lines:

| coder | bits per line |
|---|---:|
| the coder | 5.1 |
| move-to-front rank with adaptive log buckets | 6.8 |
| frequency rank | 9.2 |
| mix of the two | 6.8 |

The day-number context of each line already captures the recency structure.

## 5. Candidates (task 2), assessed

| candidate | est. delta S | method | code bytes | confidence |
|---|---:|---|---:|---|
| dedicated coder for modern timestamp deltas | 0 | equal to the standalone coders (88.8 against 88.9 KB) | | high: drop |
| revid / page id transforms | 0 to -5 KB | bounds in Sec. 2 | | medium: drop |
| contributor recency rank | > 0 | MTF and frequency rank cost more than the CM (Sec. 4) | | high: drop |
| IPv4 model (recency plus octet structure) | -5 to -10 KB | ideal estimate: new IPs at 28 bits, repeats at 12 | about 1 KB packed | low |
| better census estimators (income relations, kNN) | -10 to -60 KB | 0.05 to 0.25 bits per token on 2.0M tokens | 2 to 5 KB | low; needs a Python replica of the number coder first |
