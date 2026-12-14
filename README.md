<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/logo_dark.svg">
  <img src=".github/logo.svg" width="239" alt="ilogs">
</picture>
</p>
<p align="center">
  <a href="https://voyage-ai.github.io/ilogs/research/compress_v1/reports/index.html">📊 reports</a> •
  <a href="#quickstart">🚀 quickstart</a> •
  <a href="#research-side-projects">🧪 research</a>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/license-Apache--2.0-00a35c">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.11-00a35c">
  <img src="https://img.shields.io/badge/torch-%E2%89%A52.5-00a35c">
  <img src="https://img.shields.io/badge/status-Early%20research-00a35c">
</p>

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, like agent traces recording how swarms coded/secured our software or the mistakes they made along the way (ex. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project aims to help (1) store, (2) screen, and (3) monitor those logs. We're pretty early in this project, so we're still on step 1: compressing massive text logs!

# Step 1: Compression
<!-- user-written:end -->

ilogs codes text losslessly by letting a small language model predict each next token: an arithmetic coder spends few bits
on likely tokens, so the more predictable the logs, the smaller the file. Results so far ([report 01](https://voyage-ai.github.io/ilogs/research/compress_v1/reports/01_runs.html)):

- **Ratio:** on eight 10 KB inputs (four [Loghub](https://github.com/logpai/loghub) logs and four stored agent sessions from
  SWE-chat and PairLogs), the best ilogs ratio is 1.16x to 2.54x that of the best classical compressor (paq8px, zstd with a
  trained dictionary, PPMd, xz, brotli, gzip), 1.68x on geometric mean.
- **Speed:** on one H100, Qwen3-0.6B with vLLM zips 1 GB in 2.0 h and unzips it in 27 h; on the whole Loghub files it reaches
  ratio 20.8, 1.4x to 2.7x zstd -22's. On CPU ilogs takes days per GB, so speed is the main open problem.
- **How it works:** [report 00](https://voyage-ai.github.io/ilogs/research/compress_v1/) describes the coding loop and what ilogs changes from
  [gptzip](https://github.com/jxmorris12/gptzip).

## Quickstart

Needs Linux, Python 3.11+ and an NVIDIA GPU with about 12 GB free (an H100 runs the benchmarks).

```bash
pip install .                 # from a clone; builds three small C extensions
ilogs large_text.txt          # writes large_text.txt.ilog and keeps large_text.txt
ilogs -d large_text.txt.ilog  # restores large_text.txt byte for byte
ilogs --long large_text.txt   # the long-window model: higher ratio (14.6 vs 12.7), about 6x slower
ilogs -l large_text.txt.ilog  # coder, sizes and ratio
cat large_text.txt | ilogs > large_text.txt.ilog
```

```python
import ilogs
blob = ilogs.compress(open("large_text.txt", "rb").read())
assert ilogs.decompress(blob) == open("large_text.txt", "rb").read()
ilogs.compress_file("large_text.txt")        # large_text.txt.ilog; any size, streamed in 1 GB frames
ilogs.decompress_file("large_text.txt.ilog", progress=lambda done, total: print(done, total))
```

The CLI draws a progress bar on stderr when it is a terminal (`-q` turns it off); in Python, pass `progress=`.

- **Lossless and checked.** Every frame stores its length and CRC32, and decompress verifies both. Text with a few bytes that are not
  UTF-8 (up to 5%: stray binary, Latin-1, database files of text) is coded by the model with those bytes written as
  private-use characters; mostly binary input (executables, compressed data, UTF-16, legacy CJK encodings) and tiny inputs
  go to xz, which codes them better.
- **Safe on new machines.** `ilogs --doctor` checks versions, the C compiler Triton needs, the GPU, the weights, and runs a
  self-test: the coder must reproduce a known archive on first load on each machine setup, or ilogs refuses to run.
  `verify=True` / `--verify` decodes each archive before writing it (it costs a decode; always on with `--rm`). Archives
  record the weight and tokenizer hashes and the writer's environment (`ilogs -l -v`), so a mismatched install fails at once. `ILOGS_*` research flags, which can change archive bytes, are refused unless
  `ILOGS_RESEARCH=1`. Several processes can share one GPU (each needs about 8 GB; `multiprocessing` workers take a
  smaller share by default); `ILOGS_GPU_GB` caps one process's KV cache (same bytes). Zipping 1 GB uses about 33 GB of host
  memory, unzipping about 40 GB.
- **Two models.** `ilogs-gpu-v21.1` (the default; weights [imodels/ilogs-lm](https://huggingface.co/imodels/ilogs-lm),
  405 MB) and `ilogs-gpu-v21-long-window` (`--long`; [imodels/ilogs-lm-long](https://huggingface.co/imodels/ilogs-lm-long),
  508 MB). An archive names the model that wrote it, and decompress loads that one. Archives of ilogs before 1.0 are not read
  (use `pip install "ilogs<1.0"` for them).
- **Weights.** Downloaded from the Hugging Face Hub on first use (pinned revision, sha256 checked), or found in a bundle under
  `$ILOGS_HOME` (default `~/.cache/ilogs`; `python -m ilogs.bundle ilogs-gpu-v21.1 DIR` writes one from a machine that has
  them); archives are byte-identical either way.
- **Speed.** On one H100, 1.2 x zip time + unzip time is about 23 min per GB at ratio 12.75; a 1 MB file zips in under
  1 s and unzips in about 3 s, a 40 MB file in 17 s and 42 s ([report 01](https://voyage-ai.github.io/ilogs/research/compress_v1/reports/01_runs.html)).

**CPU coder** (in the package): `ilogs.ArithmeticCoder(lm, tok, parallel_zip=True)` codes text with any Hugging Face causal
LM on the CPU (fp32; `parallel_zip` needs AVX-512 and gcc, and compiles its kernels on first use). It is much slower than the
GPU engine and its archives are not `.ilog` files.

**Research code** (`research/compress_v1/`, package `ilogs_research`): everything behind the results, not needed to use
ilogs: training sets and finetuning, evaluation data ([how to rebuild it](research/compress_v1/data/benchmarks/eval_data/README.md)),
baselines and benchmarks, the reports and their generators, the slurm jobs, and the research coders
(`ilogs_research/versions.py`; the API runs one only with `ILOGS_RESEARCH=1`). Install it next to the package with
`pip install -e . -e research/compress_v1` and run its scripts from `research/compress_v1`. Package tests:
`python -m pytest` (research tests: `cd research/compress_v1 && python -m pytest tests`).

## Research side projects

- **Congruent decoding** (`research/congruent_decoding/`): while an agent generates, a small model with the same tokenizer picks
  among the tokens the large model's nucleus allows, so the logs come out cheap to code. At GPT-2 scale it cuts the coding cost
  from 2.79 to 0.30-0.57 bits per token, but mostly by making the text repeat
  ([report](https://voyage-ai.github.io/ilogs/research/congruent_decoding/reports/01_congruent_gpt2.html), [plan](research/congruent_decoding/README.md)).
- **Hutter Prize** (`research/hutter_prize/`): a reproduction of the record fx2-cmix-T on one H100, with faster training and looped
  transformers ([report](https://voyage-ai.github.io/ilogs/research/hutter_prize/reports/01_runs_hutter.html)).

# ⏳ Step 2 & 3 (Screening & Monitoring) coming soon!

# Reference

## Repository layout

| path | what |
|---|---|
| `ilogs/` | the package, only what runs ilogs: `api.py`, `cli.py`, `bundle.py` and the released coders (`versions.py`) at the top; `engine/` (the GPU coder: integer Qwen3 engine, coding loop, speculative unzip), `archive/` (the container and its reversible text transforms), `tok/` (tokenizers), `cpu/` (the CPU coder `ilogs.ArithmeticCoder`), `native/` (C extensions); `_research.py` is the one hook research options load their code through |
| `tests/` | pytest suite of the package (`test_api.py` covers the public API without a GPU) |
| `research/compress_v1/` | the research behind ilogs 1.0: `ilogs_research/` (finetuning, research coders, report generators), `data/` (benchmark inputs, scripts and results), `reports/` (HTML reports, [rendered](https://voyage-ai.github.io/ilogs/research/compress_v1/reports/index.html)), `slurm_scripts/`, `tests/` |
| `research/hutter_prize/`, `research/congruent_decoding/` | side projects, each with its code, `results/`, `scripts/` and numbered `reports/` |

## Acknowledgements

- ilogs builds on [gptzip](https://github.com/jxmorris12/gptzip) by Jack Morris (Apache-2.0 license)

## Citation

Please cite ilogs if you use it in an academic work :)

```r
@software{
	singh2026ilogs,
	title        = {ilogs: A package for interpreting enormous AI logs},
	year         = {2026},
	author       = {Singh, Chandan and Verma, Sahil},
	organization = {Voyage AI},
	url          = {https://github.com/voyage-ai/ilogs},
}
```
