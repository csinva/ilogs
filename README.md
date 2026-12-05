# logpile

<!-- user-written:start (the user's own text: agents must not edit, reword, move or delete anything up to user-written:end) -->
We will soon be swamped with agent logs, e.g. agent traces recording how swarms coded & secured our software or the mistakes they made along the way (e.g. the HF incident produced [petabytes](https://x.com/sama/status/2103567198690349362) of logs). This project aims to help (1) store, (2) screen, and (3) monitor those logs. We are pretty early in this project, so far we have focused on step 1: compressing massive text logs.

## Step 1: Compression
<!-- user-written:end -->
Storage for large-scale LLM agent logs. When a swarm of open-source agents runs at scale, the trajectories it writes (prompts,
reasoning, tool calls, observations) quickly outgrow ordinary log storage. logpile keeps them lossless and much smaller in two ways:

- **logpile compression**: a small language model's next-token probabilities drive an arithmetic coder, so text the model finds
  likely costs few bits. On 8 KB log samples, SmolLM2-135M output is 2x to 4.4x smaller than gzip -9 and 1.67x smaller (geometric mean over the five samples)
  than the best classical compressor (paq8px, zstd with a trained dictionary, PPMd, xz, brotli); see [report 01](reports/01_runs.html).
- **Congruent decoding**: while the agent (a large model) generates, a small model with the same tokenizer chooses among the tokens
  the large model's nucleus already allows, so the logs come out cheap to code with the small model. At GPT-2 scale this cuts the
  coding cost from 2.79 to 0.30-0.57 bits per token, but mostly by making text repeat; see [congruent decoding report 01](research/congruent_decoding/reports/01_congruent_gpt2.html).
  The next step runs it with Qwen3.8-2.4T-A95B (FP8, 5 H100 nodes under vLLM) as the agent and Qwen3.5-0.8B as the small model
  ([plan](research/congruent_decoding/README.md)).

## Use

```python
import logpile, transformers
lm = transformers.AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M").eval()
tok = transformers.AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
coder = logpile.ArithmeticCoder(lm, tok, induction_lookup=16)
data = coder.compress(open("agent.log").read())
assert coder.decompress(data) == open("agent.log").read()
```

- `compress()` returns self-describing bytes (token count, padding, window and flags travel with the data).
- Inputs of any length: the KV cache is rebuilt deterministically when it fills (`window`, `keep`).
- `induction_lookup=16` (induction lookup coding): guesses the next tokens by looking up earlier repeats and checks them in one model
  forward, up to 4.8x faster on repetitive logs and provably lossless (`logpile/induction_lookup.py`).
- GPU, parallel-forward zip (`logpile/vllm_coder.py`, needs vLLM with `VLLM_BATCH_INVARIANT=1`): `VllmCoder(model_dir).compress_many(texts)`
  scores each segment in one prefill; unzip decodes at normal decoding speed. Qwen3-0.6B on one H100 zips the Loghub files at
  52,000 tokens/s, 1.4x to 2.7x smaller than zstd -22 ([report 01, Sec. 3](reports/01_runs.html#sec-3)).
- `chunk=C` (experimental): parallel zip with fixed-shape chunks; GPT-2 zip is 7x to 14x faster but unzip pays per wrong guess
  ([report 01, Sec. 1.3](reports/01_runs.html#sec-1-3)). The main line is a single-forward zip with
  bit-identical prefill and decode ([Sec. 3](reports/01_runs.html#sec-3)).
- `streams=N` codes N segments in lockstep batches: faster, but larger, since each segment starts with no context.
- `match=True` mixes in a long-range token match model (helps short-context models on repetitive logs).
- Decoding needs the same model, software and hardware type as encoding, since it must reproduce the encoder's probabilities bit for bit.

Install with `uv pip install -e .` (the C range coder builds with it); run the tests with `python -m pytest`.

## Layout

| path | what |
|---|---|
| `logpile/` | the package: coder (`codec.py`, `induction_lookup.py`, `native/` C range coder) |
| `tests/` | pytest suite, plus `roundtrip_cli.py` (`python tests/roundtrip_cli.py "text" --model gpt2`) |
| `data/sample_texts/` | benchmark inputs: Loghub log samples and stored agent chat-session samples |
| `data/benchmarks/` | benchmark scripts (run from the repo root, e.g. `python data/benchmarks/timing.py`) and their `results/` |
| `reports/` | HTML reports and their index (`reports/index.html`); `reports/slurm_scripts/` holds the slurm jobs |
| `research/` | side projects, each with its own code, `results/`, `scripts/` (slurm) and numbered `reports/` (listed on the index under their own heading): `hutter/` (Hutter Prize), `congruent_decoding/` (congruent decoding; run its scripts from the repo root, e.g. `python research/congruent_decoding/report_01.py`) |

## Acknowledgements

- logpile started from [gptzip](https://github.com/jxmorris12/gptzip) by John X. Morris (commit `1c3a8e7`, Apache-2.0 license), which
  first paired Hugging Face models with arithmetic coding; logpile builds on its coder.
