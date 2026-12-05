"""Diagnostic for report 01 Table 1: what one vLLM decode step of Qwen3-0.6B costs with and without batch-invariant mode,
with no logpile coder attached. Greedy decoding of --seqs sequences of --tokens tokens each from the start token (the unzip
workload of 512-token segments: 414 segments for enwik8), ignore_eos, same engine settings as vllm_long_bench.py.
Writes data/benchmarks/results/vllm_step_cost/bi<0|1>_seqs<N>_tok<T>.json. Run in the vLLM container with
VLLM_BATCH_INVARIANT=0 or 1 (reports/slurm_scripts/lp01_vllm_long.sbatch with SCRIPT=vllm_step_cost.py BI=0|1).
"""
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/vllm_step_cost"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seqs", type=int, default=414)
    ap.add_argument("--tokens", type=int, default=512); ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--max-seqs", type=int, default=1024)
    a, _ = ap.parse_known_args()
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=a.model, enable_prefix_caching=False, max_model_len=a.tokens + 2, max_num_batched_tokens=a.budget,
              gpu_memory_utilization=0.7, seed=0, max_num_seqs=a.max_seqs)
    start = llm.get_tokenizer().convert_tokens_to_ids("<|endoftext|>")
    sp = SamplingParams(max_tokens=a.tokens, temperature=0.0, ignore_eos=True, detokenize=False)
    llm.generate([TokensPrompt(prompt_token_ids=[start])] * 8, SamplingParams(max_tokens=16, ignore_eos=True), use_tqdm=False)
    t = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=[start, i % 1000 + 100]) for i in range(a.seqs)], sp, use_tqdm=False)
    s = time.time() - t
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    bi = os.environ.get("VLLM_BATCH_INVARIANT", "0")
    res = dict(batch_invariant=bi, seqs=a.seqs, tokens=a.tokens, generated=n, seconds=s, tok_per_s=n / s,
               ms_per_step=1000 * s / a.tokens, slurm_job=os.environ.get("SLURM_JOB_ID"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bi{bi}_seqs{a.seqs}_tok{a.tokens}.json").write_text(json.dumps(res, indent=1))
    print("wrote", res, flush=True)


if __name__ == "__main__":
    main()
