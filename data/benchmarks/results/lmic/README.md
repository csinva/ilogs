# Deletang et al. 2023, "Language Modeling Is Compression" (arXiv 2309.10668, ICLR 2024)

- **Code**: official, github.com/google-deepmind/language_modeling_is_compression @ b5c8f8a (Apache-2.0), cloned to /data20/chandan.singh/baselines/lmic/src and imported unmodified as the package `language_modeling_is_compression` (symlink). Wrapper: `data/benchmarks/lmic_bench.py`. JAX 0.12.1 + dm-haiku 0.0.17 on one H100.
- **Method**: a byte-level decoder-only Transformer (alphabet 256) trained from scratch with their `train_transformer_decoder` (Adam 1e-4, random 2,048-byte chunks). Each input is cut into 2,048-byte chunks, coded independently by their 32-bit binary arithmetic coder (pure Python) with their `normalize_pdf_for_arithmetic_coding`.
- **Model size (authors' best that fits)**: **6.4M parameters** (embedding 256, 8 layers, 8 heads, widening 4).
  - The repo's default `TransformerConfig` is their smallest model (200K: d 64, 4 layers).
  - Paper Table 1 lists 200K / 800K / 3.2M and Table 2 200K / 6.4M / 38M, with rates improving with size.
  - The 38M model ran out of memory at batch 32 on one 80 GB H100 (2,048 x 2,048 attention, job 2680109), so 6.4M is the largest that trains here.
  - Width and depth are set by rebinding `transformer.TransformerConfig` to the same class with other defaults (their train.py and language_model.py both build `TransformerConfig(vocab_size=256)`); no source change. Size-to-shape mapping (12 x layers x d^2 params): 3.2M = d 256 x 4, 6.4M = d 256 x 8, 38M = d 512 x 12.
- **Training data (adjustment, main-session decision)**: their loader reads the first 100 MB of `./enwik9`, i.e. enwik8, which contains Table 1's enwik8 slices. We run it in a work dir whose `./enwik9` is the real enwik9 from byte 100,000,000 on, so the model trains on enwik9 bytes 100M-200M. The wrapper asserts that no eval file's first 256 bytes occur in that slice.
- **Training length**: their train.py `main()` runs 100 steps, a placeholder, and the paper gives no step count. We train 18,000 steps at batch 32 x 2,048 bytes = 1.18 GB of bytes (about 12 passes over the 100 MB slice), about 55 min on one H100. Their default batch 128 ran out of memory (JAX 0.12).
- **No ASCII masking**: their compress.py zeroes the top bit of non-ASCII bytes before coding (lossy) and rescales the size. The model has all 256 symbols, so we code the raw bytes and the round trip stays exact.
- **Zip / unzip**:
  - Zip: every chunk of every file uses their fast path (all pdfs from one forward of the chunk), which is what their compress.py uses for the paper's numbers.
  - Unzip: their `decompress()` makes one forward per decoded byte (no cache, eager), so a full decode would take days. The first chunk of the first file of each part is zipped with their slow path (`use_slow_lossless_compression=True`, one forward per prefix, the decoder's computation) and decoded exactly (byte-compare). We also check whether the fast-path archive of that chunk decodes (`fast_archives_decode`). Unzip per byte is extrapolated from those chunks (labelled `times_from`).
- **Archive**: per chunk, the coded bytes + 1 byte (padding-bit count); the chunk length is implied.
- **Ratio**: input bytes / archive bytes over all files of each set.
- **Hardware / timing**: one H100 80GB. load_s = loading the parameters and building the predict function. The training time is reported separately, in `train` inside each JSON.
