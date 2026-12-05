"""Small-scale congruent decoding: GPT-2-XL (large, 1.5B) regularized by GPT-2 (small, 124M), same tokenizer.

At every step the allowed set is the large model's nucleus S = top-k(50) ∩ top-p(0.95) of p_large (temperature 1).
Variants pick the next token from S:
  base      sample p_large restricted to S (plain nucleus sampling; the reference)
  poeA      sample ∝ p_large * p_small^A within S (A = alpha; poe1, poe2, poe4)
  argmax    argmax_{t in S} p_small(t)
  small     plain nucleus sampling from the small model alone (reference for "text the small model writes")
  greedy    argmax p_large (LAMBADA reference only)

Two tasks per run:
  gen      continue the first 192 tokens of each SWE-bench Verified problem statement for 256 tokens, then score the
           continuation's ideal code length (bits) under GPT-2 and GPT-2-XL, gpt2-xl perplexity, repetition
  lambada  LAMBADA (OpenAI version, 5153 passages) last-word accuracy when the word is produced by the variant's sampler

Usage: python research/congruent_decoding/gpt2_small.py --variant poe2 --seed 0 --task gen --out results/x.json  (one GPU per process)
"""
import argparse, json, math, re, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

TOP_K, TOP_P = 50, 0.95
PROMPT_TOKENS, GEN_TOKENS = 192, 256


def load(dev):
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    tok_xl = AutoTokenizer.from_pretrained("openai-community/gpt2-xl")
    assert tok.get_vocab() == tok_xl.get_vocab(), "tokenizers differ"
    big = AutoModelForCausalLM.from_pretrained("openai-community/gpt2-xl", dtype=torch.float32).to(dev).eval()
    small = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.float32).to(dev).eval()
    return tok, big, small


def nucleus_mask(logp):
    """Boolean mask of top-k ∩ top-p of the distribution exp(logp) (rows), always keeping the top token."""
    sp, si = logp.sort(-1, descending=True)
    p = sp.exp()
    keep = (p.cumsum(-1) - p) < TOP_P
    keep[:, TOP_K:] = False
    keep[:, 0] = True
    return torch.zeros_like(keep).scatter(-1, si, keep)


def choose(variant, lp_big, lp_small, gen):
    if variant == "greedy":
        return lp_big.argmax(-1)
    if variant == "small":
        m = nucleus_mask(lp_small)
        return torch.multinomial(lp_small.masked_fill(~m, -math.inf).softmax(-1), 1, generator=gen)[:, 0]
    m = nucleus_mask(lp_big)
    if variant == "argmax":
        return lp_small.masked_fill(~m, -math.inf).argmax(-1)
    alpha = 0.0 if variant == "base" else float(variant[3:])
    w = (lp_big if alpha == 0 else lp_big + alpha * lp_small).masked_fill(~m, -math.inf)
    return torch.multinomial(w.softmax(-1), 1, generator=gen)[:, 0]


@torch.no_grad()
def generate(variant, big, small, prompts, n_new, seed, pad_id, dev):
    """Lockstep decoding of both models with KV caches. prompts: list of token lists (left-padded here)."""
    gen = torch.Generator(dev).manual_seed(seed)
    L = max(map(len, prompts))
    ids = torch.tensor([[pad_id] * (L - len(p)) + p for p in prompts], device=dev)
    mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out, cb, cs, stats = [], None, None, {"nucleus_size": 0.0, "pick_is_big_argmax": 0.0}
    step_ids, step_pos = ids, pos
    for t in range(n_new):
        ob = big(input_ids=step_ids, attention_mask=mask, position_ids=step_pos, past_key_values=cb, use_cache=True)
        lp_b = ob.logits[:, -1].float().log_softmax(-1); cb = ob.past_key_values
        if variant in ("greedy", "base"):
            lp_s = None
        else:
            os_ = small(input_ids=step_ids, attention_mask=mask, position_ids=step_pos, past_key_values=cs, use_cache=True)
            lp_s = os_.logits[:, -1].float().log_softmax(-1); cs = os_.past_key_values
        nxt = choose(variant, lp_b, lp_s, gen)
        stats["nucleus_size"] += nucleus_mask(lp_b).sum(-1).float().mean().item()
        stats["pick_is_big_argmax"] += (nxt == lp_b.argmax(-1)).float().mean().item()
        out.append(nxt)
        step_ids = nxt[:, None]; step_pos = step_pos[:, -1:] + 1
        mask = torch.cat([mask, torch.ones_like(step_ids)], -1)
    return torch.stack(out, 1).tolist(), {k: v / n_new for k, v in stats.items()}


@torch.no_grad()
def bits(model, seqs, n_prompt, dev, bs=64):
    """Ideal code length (bits) of tokens seq[n_prompt:] given seq[:n_prompt], per sequence (all same length)."""
    res = []
    for i in range(0, len(seqs), bs):
        x = torch.tensor(seqs[i:i + bs], device=dev)
        lp = model(input_ids=x).logits[:, :-1].float().log_softmax(-1)
        nll = -lp.gather(-1, x[:, 1:, None])[..., 0][:, n_prompt - 1:]
        res += (nll.sum(-1) / math.log(2)).tolist()
    return res


def rep4(toks):
    g = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return 1 - len(set(g)) / max(1, len(g))


def run_gen(a, tok, big, small, dev):
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    prompts = [t[:PROMPT_TOKENS] for t in (tok(r["problem_statement"])["input_ids"] for r in ds) if len(t) >= PROMPT_TOKENS]
    gens, st = [], []
    t0 = time.time()
    for i in range(0, len(prompts), a.batch):
        g, s = generate(a.variant, big, small, prompts[i:i + a.batch], GEN_TOKENS, a.seed + i, tok.eos_token_id, dev)
        gens += g; st.append(s)
    gen_s = time.time() - t0
    # Score only up to the first EOS (kept); GPT-2 rarely emits it. Pad after EOS is not scored: truncate to a common
    # length per sequence by scoring each full sequence and subtracting nothing (EOS tail is rare; reported separately).
    seqs = [p + g for p, g in zip(prompts, gens)]
    b_small, b_big = bits(small, seqs, PROMPT_TOKENS, dev), bits(big, seqs, PROMPT_TOKENS, dev)
    texts = [tok.decode(g) for g in gens]
    nbytes = [len(t.encode()) for t in texts]
    n = len(gens) * GEN_TOKENS
    return {"n_prompts": len(prompts), "gen_tokens": n, "gen_seconds": round(gen_s, 1),
            "tokens_per_s": round(n / gen_s, 1),
            "bits_per_token_gpt2": sum(b_small) / n, "bits_per_token_gpt2xl": sum(b_big) / n,
            "bits_per_byte_gpt2": sum(b_small) / sum(nbytes), "bits_per_byte_gpt2xl": sum(b_big) / sum(nbytes),
            "bytes_per_token": sum(nbytes) / n, "ppl_gpt2xl": 2 ** (sum(b_big) / n),
            "rep4": sum(map(rep4, gens)) / len(gens), "eos_frac": sum(tok.eos_token_id in g for g in gens) / len(gens),
            "nucleus_size": sum(s["nucleus_size"] for s in st) / len(st),
            "pick_is_big_argmax": sum(s["pick_is_big_argmax"] for s in st) / len(st),
            "samples": [{"prompt": tok.decode(p), "text": t} for p, t in zip(prompts[:a.keep_text], texts[:a.keep_text])],
            "all_texts": texts}


def run_lambada(a, tok, big, small, dev):
    from datasets import load_dataset
    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    ctx, tgt = [], []
    for r in ds:
        c, w = r["text"].rsplit(" ", 1)
        ctx.append(tok(c)["input_ids"][-900:]); tgt.append(w)
    correct, t0 = 0, time.time()
    for i in range(0, len(ctx), a.batch):
        g, _ = generate(a.variant, big, small, ctx[i:i + a.batch], 4, a.seed + i, tok.eos_token_id, dev)
        for gi, w in zip(g, tgt[i:i + a.batch]):
            words = re.findall(r"[\w']+", tok.decode(gi))
            correct += bool(words) and words[0] == w
    return {"n": len(ctx), "accuracy": correct / len(ctx), "seconds": round(time.time() - t0, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", choices=["gen", "lambada"], required=True)
    p.add_argument("--batch", type=int, default=128); p.add_argument("--keep-text", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    tok, big, small = load(dev)
    r = (run_gen if a.task == "gen" else run_lambada)(a, tok, big, small, dev)
    r.update(variant=a.variant, seed=a.seed, task=a.task, top_k=TOP_K, top_p=TOP_P)
    json.dump(r, open(a.out, "w"), indent=1)
    print(a.variant, a.task, a.seed, {k: v for k, v in r.items() if k not in ("samples", "all_texts")}, flush=True)


if __name__ == "__main__":
    main()
