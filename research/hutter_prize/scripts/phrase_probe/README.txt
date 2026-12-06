Phrase-code probe for fx2-cmix-T (whole stream, CPU only). 2026-12-05.
Question: how much could invertible replace-all of frequent substrings by short codes save, measured with the shipped
model's per-position distributions (/data20/chandan.singh/hutter/probs/6mq4.v2.f16) on the whole preprocessed stream
(/data20/chandan.singh/hutter/train_data/ppmd-bytes.uint8)?

PY=/data/chandan.singh/misc/ilogs/.venv/bin/python; S=/data20/chandan.singh/hutter/train_data/ppmd-bytes.uint8
1. $PY 01_nats.py                       -> nats.f32 (nats of symbol i; 0 at article starts; mean 0.91159 per predicted token)
2. g++ -O2 -fopenmp -D_GLIBCXX_PARALLEL 02_candidates.cpp -o 02_candidates; ./02_candidates $S nats.f32 .
                                        -> sa.i32 (suffixes sorted on 200 symbols), cands.bin (25.7M repeated substrings,
                                           len 2..200, count >= 4, with U and B nats). Optional 4th arg = identity-clear
                                           threshold (default 1.01; thr1.10/ and thr2.00/ hold the 1.10 and 2.00 variants)
3. g++ -O2 -fopenmp 03_greedy.cpp -o 03_greedy; ./03_greedy $S nats.f32 <dir> <U|B> <Lmin> 100000 <dir>/sel_<mode>_L<Lmin>
                                        -> .tsv (per phrase: len, jstar, occurrences, U, B, F) and .phr (phrase symbols)
4. $PY 04_table.py sel_U_L4 ...         -> table at K = 100, 1k, 10k, 100k (dictionary = xz -9e of the phrase list, once)
U = nats on symbols 2..len of every replaced occurrence (upper bound). B = nats on symbols after the phrase identity is
clear (prefix followed by this phrase in >= 1/thr of its corpus occurrences). MB of S = nats * 0.76 / (8e6 ln 2).
Absent code sequences: 18,824 of 42,025 bigrams and 7,914,182 of 8,615,125 trigrams never occur (bigram_counts.npy).
third_party/ is an unused libsais clone (not compiled, not used; removal was blocked): safe to delete.
