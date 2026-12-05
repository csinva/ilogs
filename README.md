<p align="center">
  <img src="docs/logo.svg" width="46%" alt="logpile"><br/>
  Lossless storage for large-scale AI-agent logs: a small language model plus an arithmetic coder.
</p>
<p align="center">
  <a href="https://csinva.io/logpile/reports/index.html">📊 reports</a> •
  <a href="#quickstart">🚀 quickstart</a> •
  <a href="#research-side-projects">🧪 research</a>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg">
  <img src="https://img.shields.io/badge/python-%E2%89%A53.11-blue">
  <img src="https://img.shields.io/badge/torch-%E2%89%A52.5-blue">
  <img src="https://img.shields.io/badge/GPU-vLLM%200.31-orange">
  <img src="https://img.shields.io/badge/status-early%20research-orange">
</p>

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, e.g. agent traces recording how swarms coded & secured our software or the mistakes they made along the way (e.g. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project aims to help (1) store, (2) screen, and (3) monitor those logs. We are pretty early in this project, so far we have focused on step 1: compressing massive text logs.

# Step 1: Compression
<!-- user-written:end -->

logpile codes text losslessly by letting a small language model predict each next token: an arithmetic coder spends few bits
on likely tokens, so the more predictable the logs, the smaller the file. Results so far ([report 01](https://csinva.io/logpile/reports/01_runs.html)):

- **Ratio:** on eight 10 KB inputs (four [Loghub](https://github.com/logpai/loghub) logs and four stored agent sessions from
  SWE-chat and PairLogs), the best logpile ratio is 1.16x to 2.54x that of the best classical compressor (paq8px, zstd with a
  trained dictionary, PPMd, xz, brotli, gzip), 1.68x on geometric mean.
- **Speed:** on one H100, Qwen3-0.6B with vLLM zips 1 GB in 2.0 h and unzips it in 27 h; on the whole Loghub files it reaches
  ratio 20.8, 1.4x to 2.7x zstd -22's. On CPU logpile takes days per GB, so speed is the main open problem.
- **How it works:** [report 00](https://csinva.io/logpile/reports/00_overview.html) describes the coding loop and what logpile changes from
  [gptzip](https://github.com/jxmorris12/gptzip).

## Quickstart

Install with `uv pip install -e .` (the C range coder builds with it) and run the tests with `python -m pytest`.

```python
import logpile, transformers
lm = transformers.AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").eval()
tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
coder = logpile.ArithmeticCoder(lm, tok, parallel_zip=True)
data = coder.compress(open("agent.log").read())
assert coder.decompress(data) == open("agent.log").read()
```

- `compress()` returns self-describing bytes: token count, padding, window and flags travel with the data.
- Inputs of any length: the context is rebuilt deterministically when it fills (`window`, `keep`).
- `parallel_zip=True`: zip scores each context window in one forward; unzip decodes token by token.
- Decoding needs the same model, software and hardware type as encoding, since it must reproduce the encoder's probabilities
  bit for bit.

**GPU.** `logpile.vllm_coder.VllmCoder(model_dir).compress_many(texts)` (needs vLLM with `VLLM_BATCH_INVARIANT=1`) scores each
segment in one prefill and unzips at normal decoding speed ([report 01, Sec. 3](https://csinva.io/logpile/reports/01_runs.html#sec-3)).

**Other options**, all ablations in [report 01, Sec. 1](https://csinva.io/logpile/reports/01_runs.html#sec-1): `induction_lookup=K` (guess the next
tokens from earlier repeats), `chunk=C` (fixed-shape parallel zip), `sink=S` and `shift=True` (attention sinks, KV cache shift),
`match=True` (token match model), and `streams=N` in `compress_tokens` (faster but larger, since each stream starts cold).

## Repository layout

| path | what |
|---|---|
| `logpile/` | the package: coder (`codec.py`, `prefill.py`, `induction_lookup.py`, `vllm_coder.py`, `native/` C range coder) |
| `tests/` | pytest suite, plus `roundtrip_cli.py` (`python tests/roundtrip_cli.py "text" --model gpt2`) |
| `data/` | benchmark inputs (`sample_texts/`) and benchmark scripts with their results (`benchmarks/`; run from the repo root) |
| `reports/` | HTML reports and their index ([rendered](https://csinva.io/logpile/reports/index.html)); `slurm_scripts/` holds the slurm jobs |
| `research/` | side projects, each with its code, `results/`, `scripts/` and numbered `reports/` |

## Research side projects

- **Congruent decoding** (`research/congruent_decoding/`): while an agent generates, a small model with the same tokenizer picks
  among the tokens the large model's nucleus allows, so the logs come out cheap to code. At GPT-2 scale it cuts the coding cost
  from 2.79 to 0.30-0.57 bits per token, but mostly by making the text repeat
  ([report](https://csinva.io/logpile/research/congruent_decoding/reports/01_congruent_gpt2.html), [plan](research/congruent_decoding/README.md)).
- **Hutter Prize** (`research/hutter/`): a reproduction of the record fx2-cmix-T on one H100, with faster training and looped
  transformers ([report](https://csinva.io/logpile/research/hutter/reports/01_fx2_cmix_t.html)).

# ⏳ Step 2 & 3 (Screening & Monitoring) coming soon!

# Acknowledgements

- logpile started from [gptzip](https://github.com/jxmorris12/gptzip) by John X. Morris (Apache-2.0 license), which first paired
  Hugging Face models with arithmetic coding; logpile builds on its coder.
