# fable_prep: where fx2-cmix-T's loss goes, and room in its preprocessing (CPU only, 2026-12-05)

Inputs (read only): `/data20/chandan.singh/hutter/train_data/ppmd_run/.ready4cmix` (text after article reorder + phda9, before the
dictionary), `build/fx2-cmix-T/dictionary/english.dic`, `train_data/ppmd-bytes.uint8`, `article-boundaries.int32`, and the per-symbol
nats of the shipped model `../fable_phrase/nats.f32` (made by `../fable_phrase/01_nats.py` from `probs/6mq4.v2.f16`).
Python: `/data/chandan.singh/misc/ilogs/.venv/bin/python`.

Order:
1. `annotate.cpp` (g++ -O2 -std=c++17): port of upstream `Dictionary::Encode` that also writes one label per output symbol.
   `./annotate .ready4cmix english.dic <main bytes=894937174> 24698753 14573306 . 1404` writes `wrt.u8` (stream before the byte
   permutation), `perm.u8` (after), `lex.u8` (symbol kind), `ctx.u8` (wiki context of the source byte), `src.u32` (source offset).
2. `01_attrib.py`: checks `perm.u8` against `ppmd-bytes.uint8[6:]` (exact, 204 byte values + 6 header symbols) and sums nats by
   kind x context into `attrib.npz`; `02_tables.py` prints the tables.
3. `words.cpp` + `03_words.py`: per-word nats for dictionary words (`dictwords.tsv`) and spelled-out words (`oovwords.tsv`).
4. `04_position.py`: nats by position in the article and by article length.
5. `05_tail.py`: header stream (timestamp given revision id) and interlanguage-link stream (title equal to page title).
6. `06_numbers.py`: digit runs, years, derivable numbers of the census-bot town articles.
7. `07_spaces.py`: spaces directly before a word (space stuffing).
Stream layout: 6 header symbols, main body, 2 size lines, header stream, interlanguage stream, .intro, .coda.
The tail (header + interlanguage streams) is one "article" of 31.6M symbols in article-boundaries.int32.
8. `05b_ts.py`, `05c_hdr.py`: header stream in detail (revision ids above 16,192,995 are in time order; older ids were reassigned in page-id order).
9. `make_spacestuff_data.py`: builds a space-stuffed proxy data dir (priors reused by row selection, vocabulary 206) for a data-5 test.
   Whole stream: 96.76M spaces dropped, 4.11M NOSPACE marks, length -15.8%. The built-in check counts implied spaces; it is not a full round trip.
Logs: `05_tail.log`, `06_numbers.log`. `perm.u8` was deleted after the check (re-run annotate to get it back).

Key numbers (shipped model, 534.39M nats over 586.46M symbols): dictionary codes 64.7% of nats (37.0% of symbols), spelled-out
words 12.0%, digits 6.7%, punctuation/markup 9.1%, spaces 2.9% (21.8% of symbols), capital flags 2.9%, header stream 1.6%,
interlanguage stream 1.5%. Measured savings: timestamp|rev id 105 KB, old rev id|page id 22 KB, interlanguage title = page title
<= 96 KB, census-bot derivable numbers <= 142 KB (all in coded bytes before the 0.76 pass-through).
