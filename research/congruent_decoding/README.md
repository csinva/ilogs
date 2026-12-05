# Congruent decoding: notes and plan

Working notes for the first logpile feature beyond the gptzip fork. Status: **planning**. Nothing here has been run yet. The "Findings so far" section records what was checked on this machine (2026-12-03).

## Goal

Store large-scale text logs from AI agents efficiently. The first question: can we cheaply compress the trajectories that open-source agents produce when they run at scale (a swarm)?

## Idea

logpile already compresses text with a language model plus arithmetic coding (forked from gptzip, see `reports/01_basic_benchmarking.html`). The cost of a token is about `-log2 p_small(token | context)` bits under the coding model. A small model makes coding cheap, so the target is text the small model finds likely.

**Congruent decoding** shapes the text when it is generated, so the logs are cheap to compress later:

1. A **large model** (the agent) and a **small model** (the regularizer / coding model) use exactly the same tokenizer.
2. At every decoding step, the large model's usual sampler settings (temperature, top-p, top-k) are kept and define the allowed set:
   `S = top-k ∩ top-p nucleus of p_large`.
3. Instead of sampling from `p_large` restricted to `S`, the small model, running at the same step, decides which token in `S` to prefer.
4. The token always comes from the large model's nucleus, so quality should barely change. But the trajectory drifts toward text that the small model rates as likely, so it costs fewer bits when coded with the small model.

Variants to compare (α is the strength of the small model's pull):

| variant | choice within `S` | notes |
|---|---|---|
| baseline | sample `p_large` restricted to `S` | standard nucleus sampling |
| product of experts | sample `∝ p_large · p_small^α` within `S` | α = 0 is the baseline. Grows smoothly toward the next row |
| small-argmax | `argmax_{t∈S} p_small(t)` | deterministic given the context. Strongest compression, least diversity |

The coding model for compression is the small model, because decoding must stay cheap. (A decoder that also ran the large model could code the choice inside `S` almost for free, but that defeats the purpose.)

## Experiment plan

1. **Models and tokenizer check.** Large: see the open questions. Small: Qwen3.5-0.8B. Confirm that the tokenizers match id for id.
2. **Benchmark: SWE-bench Verified** (`princeton-nlp/SWE-bench_Verified`, 500 human-validated GitHub issues; chosen 2026-12-03, replacing "CWE-bench"). Sample a couple of tasks and run an agent scaffold on them with the large model, using standard nucleus sampling. Save the full trajectories (prompts, tool calls, observations, model outputs).
3. **Baseline compression.** Compress the trajectories with logpile/gptzip arithmetic coding under several coders: Qwen3.5-0.8B, plus reference points (gzip, xz, zstd, brotli, PPMd, paq8px, SmolLM2-135M, and the large model itself as an upper bound). Report bytes, bits per token and the compression ratio. Separate model-generated text from environment observations: congruent decoding can only change the former. **Expectation:** Qwen3.5-0.8B arithmetic coding should do very well. Flag it if it does not.
4. **Congruent decoding.** Regenerate trajectories on the same tasks under each variant above (and a sweep of α), then repeat step 3.
5. **Performance.** Score every run with the SWE-bench Verified harness (resolved or not: the patch must pass the FAIL_TO_PASS and PASS_TO_PASS tests in the task's Docker image) and track trajectory length, the number of turns, and the per-token KL / acceptance statistics between the large and small models.

## Implementation notes

- **Use vLLM for all GPU work, and keep MFU high.** Generation: run the large model with tensor and expert parallelism and batch many agent rollouts at once. Scoring for compression: use vLLM `prompt_logprobs` for fast bits-per-token estimates.
- **Running the small model in step with the large one inside vLLM.** Plain logits processors only see the large model's logits. Options:
  (a) Reuse vLLM's speculative-decoding plumbing: the draft model already runs on the same tokens in the same engine, and we replace the sampler / rejection step with the congruent rule.
  (b) A custom model wrapper that runs both models and returns combined logits.
  Avoid (c), a second engine queried every token: one round trip per token kills throughput.
- **Determinism.** Bit estimates can come from vLLM logprobs. An actual lossless round trip needs bit-reproducible small-model logits on both sides. Use the logpile deterministic path (or vLLM batch-invariant mode) for the verified sizes.
- **Mask the extra special tokens.** Qwen3.8 has 7 extra audio/TTS special tokens (see below). Mask them out of `S` so every chosen token is valid for the small model.

## Findings so far (2026-12-03)

**Hardware:** 8× H100 80GB, but another user's job already holds about 15 GB per GPU, leaving about 520 GB of GPU memory. Also 944 GB of RAM and 176 cores.

**Disk:**
- `/data` is 100% full (about 29 GB free), which blocks large downloads there.
- The shared model cache `/data19/shared/llm_model` has about 540 GB free.
- `/` has about 79 GB free.

**Qwen3.8 2.4T A95B (the large model; user chose FP8, 2026-12-03):**
- On the HF Hub as `Qwen/Qwen3.8-2.4T-A95B` (BF16, 4.89 TB) and `Qwen/Qwen3.8-2.4T-A95B-FP8` (2.50 TB). Not downloaded on any of our disks.
- Architecture: `Qwen3_5MoeForCausalLM` with 92 layers (69 linear attention, 23 full attention, 4 KV heads, head_dim 256), 512 experts with 10 active, and 1 MTP layer.
- The vLLM 0.31.0 image (`/data19/chengchengpei/vllm-openai-v0.31.0.sqsh`) ships `qwen3_5.py` and `qwen3_5_mtp.py`.
- Its `tokenizer.json` is byte-identical (same md5) to Qwen3.8-27B's, so the tokenizer check below covers it.
- Nodes needed (90% GPU memory, about 4 GB per GPU reserved for activations and graphs):

| precision | nodes | weights per GPU | KV room per GPU | KV cache |
|---|---|---|---|---|
| FP8 | 5 (minimum) | 62.4 GB | 5.6 GB | about 1.2M tokens |
| FP8 | 6 (comfortable) | 52.0 GB | 16.0 GB | about 4.1M tokens |
| BF16 | 10 | 61.2 GB | 6.8 GB | about 2.9M tokens |

- Status (2026-12-03): job 2646303 failed at startup (no KV room on the 19-layer stages; 1 node-hour). The fixed job 2647166 (GPU memory 0.95, 8,192 batched tokens, fp8-KV fallback) was cancelled before it started, at the user's request. Resubmit from the repo root with `sbatch research/congruent_decoding/scripts/lpcd01_a95b_smoke.sbatch`.
- Plan: FP8 on 5 nodes, TP8 x PP5 with EP8 inside each stage. This follows the tested Kimi-K3 4-node recipe (`/data/agaut/perf-study/configs/kimi-k3/`: holder job plus an overlapping `srun`, vLLM `--nnodes/--node-rank`, NCCL over IB). For MFU, keep hundreds of sequences in flight so the 5 pipeline stages stay full, then compare against DP+EP across nodes.
- Download: a single HTTP stream from the login node got about 1 MB/s, so the 2.5 TB checkpoint needs a parallel downloader (hf_xet / many connections). `/data2` has 3.3 TB free; `/data`, `/data18` and `/data19` are each about 100% full.

**Qwen models available locally (same tokenizer family):**
- `Qwen3.8-Flash-Next`: 125B total, 6B active, plus 51B n-gram embedding and 4B MTP. 336 GB on disk. Qwen3.8 tokenizer.
- `Qwen3.8-27B` (also FP8 and NVFP4): dense.
- `Qwen3.5-122B-A10B` and `Qwen3.6-35B-A3B`: MoE models with the Qwen3.5 tokenizer.

**Small model:** `Qwen/Qwen3.5-0.8B` is listed in the HF cache, but its snapshot is empty, so the weights must be downloaded (about 2 GB).

**Tokenizer check, Qwen3.5 vs Qwen3.8** (Qwen3.5-122B-A10B against Qwen3.8-27B `tokenizer.json`):
- The BPE vocabulary (248,044 entries) and merges are identical.
- Pre-tokenizer, normalizer and decoder settings are identical.
- Qwen3.8 adds 7 special tokens (`<|audio_start|>`, `<|audio_end|>`, `<|audio_pad|>`, `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>`) at ids 248070 to 248076.
- Every shared token has the same id, and the embedding / vocab size is 248,320 in both.
- **Verdict: compatible for text.** Re-check against the real Qwen3.5-0.8B files once downloaded, (the A95B tokenizer is identical to Qwen3.8-27B's).

## Open questions

1. ~~A95B FP8 download~~ resolved: in `/data20/chandan.singh/models/Qwen3.8-2.4T-A95B-FP8` (2,496 GB, 224 files verified, 2026-12-03).
2. **Agent scaffold** for the trajectories, for example mini-swe-agent or OpenHands. The SWE-bench harness expects Docker, but this user is not in the `docker` group (`/var/run/docker.sock` permission denied, 2026-12-03). apptainer and enroot are installed, so the plan is to convert the per-task SWE-bench Verified images (`swebench/sweb.eval.x86_64.*`) with enroot/apptainer and run the tests there, or ask for docker group access.
3. **Sample size.** A couple of tasks is enough to measure compression, but not to show that performance is unchanged. That claim needs dozens of tasks with several seeds each.

## Results

Reported in HTML under `reports/` (index: `reports/index.html`):
- [Report 01](reports/01_congruent_gpt2.html): congruent decoding at GPT-2 scale (GPT-2-XL large, GPT-2 small), 2026-12-03. Congruent decoding codes 5x to 9x smaller, but 89% to 96% of its continuations collapse into repetition loops. A repetition guard is needed before the large runs.
