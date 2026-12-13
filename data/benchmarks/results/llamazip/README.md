# llama-zip baseline (AlexBuz, github.com/AlexBuz/llama-zip)

- **Code**: official, github.com/AlexBuz/llama-zip @ d682e5e (MIT), cloned to /data20/chandan.singh/baselines/llamazip/src and imported unmodified (`LlamaZip.compress` / `decompress`; the CLI calls the same functions on stdin bytes). Wrapper: `data/benchmarks/llamazip_bench.py`.
- **Method**: the input bytes are mapped to UTF-8, with invalid bytes sent to private-use code points, then tokenized, with EOS appended. llama.cpp's `generate()` runs the model one token at a time on both sides. A logits processor turns the next-token distribution into integer frequencies (`round(p * 2^32)`, floor 1) for a 64-bit arithmetic coder in pure Python, then forces the true token. When the context fills, a new window starts from BOS + the last `window_overlap` tokens.
- **Settings (the README's best)**:
  - Model: Qwen3.5-35B-A3B-Base, Q8_0 GGUF (mradermacher/Qwen3.5-35B-A3B-Base-GGUF, 36.9 GB, in /data20/chandan.singh/models/Qwen3.5-35B-A3B-Base-GGUF). It is the best model in the README's benchmark table.
  - Context and overlap: `n_ctx 32768` with window overlap 25% (8,191 tokens), the README's "qwen-32k" column, its best ratio on every file. Overlap = `int(0.25 * (n_ctx - 1))`, as the CLI computes it.
  - Other: `n_gpu_layers -1` (all layers on the GPU); llama-cpp-python 0.3.29 (the version requirements.txt pins), built with CUDA for sm_90 (`/data20/chandan.singh/baselines/llamazip/build.sh`, job 2680013).
- **Subset**: llama-zip decodes one token per forward at batch 1 (about 130 tok/s for zip and for unzip on one H100 in the smoke tests), so a full run of our sets would take about 25 GPU-h. We run the same 2 files per part as the LLMZip baseline, and only each file's first 256 KB (cut at a newline; `--prefix-bytes 262144`):
  - enwik8_2 / enwik8_7
  - PairLogs 9eb0 / e389
  - Loghub Mac / HPC

  Each prefix is zipped and really unzipped (byte-compare). The ratio covers these prefixes only; per GB = load_s + per byte x 1e9 over them.
- **Results** (one H100 80GB, each prefix zipped and unzipped exactly; ratio = geometric mean over the 2 prefixes; per GB = load_s + per byte x 1e9):

  | Set (file) | Ratio | Zip / unzip per GB | Exact | Jobs |
  |---|---|---|---|---|
  | enwik8 (`enwik8.json`) | 14.77 | 652 / 651 GPU-h | y | 2680246, 2680491 |
  | PairLogs (`pairlogs.json`) | 19.02 | 622 / 625 GPU-h | y | 2680374 |
  | Loghub (`t1_loghub.json`) | 51.36 | 1,126 / 1,095 GPU-h | y | 2680375 |

  About 113-132 tokens/s on both sides. Loghub is slower per byte because Qwen3.5 tokens are shorter there (2.1-2.3 bytes per token on HPC and Mac, vs 3.8 on enwik8). enwik8_2 failed its round trip in job 2680246 before the detokenize fix (the record is kept in `old_detok_bug/`) and was rerun exactly in job 2680491 (same ratio). Each JSON states the subset (`subset`, `prefix_bytes`, `files_per_part`) and how the times were extrapolated (`extrapolation`); `done` is false because only 2 files per set were run, `subset_complete` is true.
- **Hardware / timing**: one H100 80GB per job (Xeon 8468V host). Wall clock per file. load_s = model load + one 2 KB warm-up round trip, once per job. Single run.
- **Smoke tests** (first 20 KB, job 2680050): enwik8_2 ratio 13.5 at 8K and at 32K context (same speed, 131 tok/s), Loghub Mac ratio 41.3; exact round trips (`*_smoke8k`, `*_smoke32k` record dirs).
- **Command**: `sbatch -J il01-llmb-llamazip ... --export=ALL,METHOD=llamazip,ARGS="--part enwik8 --names enwik8_2.xml+enwik8_7.xml --ctx 32768 --prefix-bytes 262144" reports/slurm_scripts/il01_llmbase.sh`. Use "+" between names, because sbatch --export splits on commas.
