<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/logo_dark.svg">
  <img src="https://raw.githubusercontent.com/voyage-ai/ilogs/main/.github/logo.svg" width="239" alt="ilogs">
</picture>
</p>
<p align="center">
  <a href="https://voyage-ai.github.io/ilogs/research/compress_v1/">📝 blog post</a> •
  <a href="https://voyage-ai.github.io/ilogs/docs/">📖 docs</a> •
  <a href="#quickstart">🚀 quickstart</a> •
  <a href="#research-side-projects">🧪 research</a>
</p>
<p align="center">
  <a href="https://pypi.org/project/ilogs/"><img src="https://img.shields.io/pypi/v/ilogs?include_prereleases&color=blue"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.11-blue">
  <img src="https://img.shields.io/badge/torch-%E2%89%A52.5-blue">
  <img src="https://img.shields.io/badge/status-Early%20research-023430">
</p>

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, like agent traces recording how swarms built our software or did something sketchy (ex. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project aims to help [(1) store](#step-1-compression), [(2) screen](#steps-2-3), and [(3) monitor](#steps-2-3) those logs. We're pretty early in this project, so we're still focusing on step 1: compressing massive text logs!

# Step 1: Compression
<!-- user-written:end -->

LLMs are great at compressing text but slow. ilogs makes that **way faster** ([blog post](https://voyage-ai.github.io/ilogs/research/compress_v1/)).

- **Faster & smaller than the best classical compressor.** On coding-agent logs & Wikipedia, ilogs is 29x faster than
  paq8px -8 at a 1.2x higher compression ratio; other LLM-based compressors take hours to weeks per GB.
- **Minutes per GB on one GPU.** On one H100, the default model zips 1 GB in about 8 min & unzips it in about 12 min at
  ratio 12.7; the long-window model reaches 14.6 at about 7x the time.
- **Exact on any machine.** The model runs in integer arithmetic, so a Mac unzips archives written on an H100 byte for byte.

<p align="center"><img src="https://raw.githubusercontent.com/voyage-ai/ilogs/main/.github/fig1.png" width="800" alt="Compression ratio against zip + unzip time for 1 GB"></p>

## Quickstart

Needs Linux, Python 3.11+ and an NVIDIA GPU with about 12 GB free (an H100 runs the benchmarks).

```bash
pip install --pre ilogs       # 0.1.0rc1 from PyPI; builds three small C extensions (needs a C compiler)
ilogs large_text.txt          # writes large_text.txt.ilog and keeps large_text.txt
ilogs -d large_text.txt.ilog  # restores large_text.txt byte for byte
ilogs --long large_text.txt   # the long-window model: higher ratio (14.6 vs 12.7), about 7x slower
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
- **Two models.** [imodels/ilogs-lm](https://huggingface.co/imodels/ilogs-lm) (the default, 405 MB) and
  [imodels/ilogs-lm-long](https://huggingface.co/imodels/ilogs-lm-long) (`--long`, 508 MB). An archive names the model that
  wrote it, and decompress loads that one.
- **Weights.** Downloaded from the Hugging Face Hub on first use (pinned revision, sha256 checked), or found in a bundle under
  `$ILOGS_HOME` (default `~/.cache/ilogs`; `python -m ilogs.bundle default DIR` writes one on a machine that has them); archives are
  byte-identical either way.
- **Speed.** On one H100, 1 GB zips in about 8 min and unzips in about 12 min at ratio 12.7; a 10 MB file zips in about 8 s
  and unzips in about 27 s, counting the model load ([blog post](https://voyage-ai.github.io/ilogs/research/compress_v1/)).

**CPU coder** (in the package): `ilogs.ArithmeticCoder(lm, tok, parallel_zip=True)` codes text with any Hugging Face causal
LM on the CPU (fp32; `parallel_zip` needs AVX-512 and gcc, and compiles its kernels on first use). It is much slower than the
GPU engine and its archives are not `.ilog` files.

## Ongoing research projects

- **Compression speedups** (`research/compress_v1/`, package `ilogs_research`): everything behind the results, not needed to use
ilogs: training sets and finetuning, evaluation data ([how to rebuild it](https://github.com/voyage-ai/ilogs/blob/main/research/compress_v1/data/benchmarks/eval_data/README.md)),
baselines and benchmarks, the reports and their generators, the slurm jobs, and the research coders
(`ilogs_research/versions.py`; the API runs one only with `ILOGS_RESEARCH=1`). Install it next to the package with
`pip install -e . -e research/compress_v1` and run its scripts from `research/compress_v1`. Package tests:
`python -m pytest` (research tests: `cd research/compress_v1 && python -m pytest tests`).
- **Congruent decoding** (`research/congruent_decoding/`): while an agent generates, a small model with the same tokenizer picks
  among the tokens the large model's nucleus allows, so the logs come out cheap to code. At GPT-2 scale it cuts the coding cost
  from 2.79 to 0.30-0.57 bits per token, but mostly by making the text repeat ([plan](https://github.com/voyage-ai/ilogs/blob/main/research/congruent_decoding/README.md)).
- **Hutter Prize** (`research/hutter_prize/`): a reproduction of the record fx2-cmix-T on one H100, with faster training and looped
  transformers.

<a id="steps-2-3"></a>

# ⏳ Step 2 & 3 (Screening & Monitoring) coming soon!

# Reference

## Repository layout

| path | what |
|---|---|
| `ilogs/` | the package, only what runs ilogs: `api.py`, `cli.py`, `bundle.py` and the released coders (`versions.py`) at the top; `engine/` (the GPU coder: integer Qwen3 engine, coding loop, speculative unzip), `archive/` (the container and its reversible text transforms), `tok/` (tokenizers), `cpu/` (the CPU coder `ilogs.ArithmeticCoder`), `native/` (C extensions); `_research.py` is the one hook research options load their code through |
| `tests/` | pytest suite of the package (`test_api.py` covers the public API without a GPU) |
| `research/compress_v1/` | the research behind ilogs' compression: `ilogs_research/` (finetuning, research coders, report generators), `data/` (benchmark inputs, scripts and results), `reports/` (research reports & the blog post's source), `slurm_scripts/`, `tests/` |
| `research/hutter_prize/`, `research/congruent_decoding/` | side projects, each with its code, `results/`, `scripts/` and numbered `reports/` |

## Acknowledgements

- ilogs builds on [gptzip](https://github.com/jxmorris12/gptzip) by Jack Morris (Apache-2.0 license)

## Citation

Please cite ilogs if you use it in an academic work :)

```bibtex
@software{
	singh2026ilogs,
	title        = {ilogs: A package for interpreting enormous AI logs},
	year         = {2026},
	author       = {Singh, Chandan and Verma, Sahil},
	organization = {Voyage AI},
	url          = {https://github.com/voyage-ai/ilogs},
}
```
