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

Needs Linux, Python 3.11+, a C compiler and an NVIDIA GPU with about 12 GB free.

```bash
pip install --pre ilogs
ilogs app.log                 # writes app.log.ilog, keeps app.log
ilogs -d app.log.ilog         # restores app.log byte for byte
ilogs --long app.log          # higher ratio (14.6 vs 12.7), about 7x slower
ilogs -l app.log.ilog         # model, sizes and ratio
```

```python
import ilogs
blob = ilogs.compress(open("app.log", "rb").read())
assert ilogs.decompress(blob) == open("app.log", "rb").read()
ilogs.compress_file("app.log")              # any size, streamed
```

- **Models:** [imodels/ilogs-lm](https://huggingface.co/imodels/ilogs-lm) (default) and
  [imodels/ilogs-lm-long](https://huggingface.co/imodels/ilogs-lm-long) (`--long`), downloaded on first use. Archives
  record their model, so decompression needs no flags.
- **Safe:** every frame is checked by length and CRC32. `--verify` (always on with `--rm`) decodes each archive before
  writing it, and `ilogs --doctor` checks that a machine reproduces archives exactly.
- **Any input:** text goes to the model; binary or tiny inputs fall back to xz.

The [docs](https://voyage-ai.github.io/ilogs/docs/) cover every option, the Python API, memory use, offline installs and
troubleshooting.

## Research side projects

- **Compression** ([`research/compress_v1/`](https://github.com/voyage-ai/ilogs/tree/main/research/compress_v1/)): the finetuning, benchmarks and reports behind ilogs
  (see the [blog post](https://voyage-ai.github.io/ilogs/research/compress_v1/)).
- **Congruent decoding** ([`research/congruent_decoding/`](https://github.com/voyage-ai/ilogs/tree/main/research/congruent_decoding)): steering an agent's
  generation so its logs come out cheaper to compress.
- **Hutter Prize** ([`research/hutter_prize/`](https://github.com/voyage-ai/ilogs/tree/main/research/hutter_prize/)): a reproduction of the record fx2-cmix-T on one
  H100, with faster training and looped transformers.

<a id="steps-2-3"></a>

# ⏳ Step 2 & 3 (Screening & Monitoring) coming soon!

# Acknowledgements

- ilogs builds on [gptzip](https://github.com/jxmorris12/gptzip) by Jack Morris (Apache-2.0 license)

# Citation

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
