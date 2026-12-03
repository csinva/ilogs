"""Smoke test and throughput / MFU probe for a vLLM OpenAI-compatible server (stdlib only, runs with system python3).

1. Smoke: one chat request with top-20 logprobs (congruent decoding needs the large model's nucleus at every step).
2. Sweep: for each concurrency C, send 2*C requests with distinct ~2k-token prompts (no prefix-cache reuse) and
   max_tokens output with ignore_eos, and record tokens/s and MFU.

MFU = 2 * active_params * (prompt + completion tokens) / wall time / (nodes * 8 * peak). Attention FLOPs are ignored, so it is
a slight underestimate. Reported against both H100 SXM dense peaks: BF16 989.4 TFLOPS and FP8 1978.9 TFLOPS.
"""
import argparse, json, random, statistics, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PEAK = {"bf16": 989.4e12, "fp8": 1978.9e12}


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prompt(i, n_words):
    rng = random.Random(i)
    words = ["def", "return", "self", "error", "log", "request", "file", "value", "index", "config", "parse", "test",
             "path", "token", "assert", "import", "class", "None", "True", "list", "dict", "raise", "for", "in"]
    body = " ".join(rng.choice(words) for _ in range(n_words))
    return f"[{i}] Below is a noisy trace from a coding agent. Summarize what it was trying to do, then continue the work.\n{body}"


def smoke(a):
    t = time.time()
    r = post(a.url + "/v1/chat/completions", {
        "model": a.model, "max_tokens": 256, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "logprobs": True, "top_logprobs": 20,
        "messages": [{"role": "user", "content": "Write a short Python function that reverses a singly linked list."}],
        "chat_template_kwargs": {"enable_thinking": False}})
    c = r["choices"][0]
    lp = (c.get("logprobs") or {}).get("content") or []
    return {"seconds": round(time.time() - t, 2), "text": (c["message"].get("content") or "")[:600],
            "completion_tokens": r["usage"]["completion_tokens"], "steps_with_top_logprobs": len(lp),
            "top20_mass_first10": [round(sum(2.718281828 ** x["logprob"] for x in s["top_logprobs"]), 4) for s in lp[:10]]}


def level(a, conc):
    n = 2 * conc
    lat, usage, lock = [], [0, 0], threading.Lock()

    def one(i):
        t = time.time()
        r = post(a.url + "/v1/completions", {"model": a.model, "prompt": prompt(conc * 100000 + i, a.prompt_words),
                                              "max_tokens": a.max_tokens, "ignore_eos": True,
                                              "temperature": 0.7, "top_p": 0.8, "top_k": 20})
        with lock:
            lat.append(time.time() - t)
            usage[0] += r["usage"]["prompt_tokens"]
            usage[1] += r["usage"]["completion_tokens"]

    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(one, range(n)))
    wall = time.time() - t0
    gpus = a.nodes * 8
    flops = 2 * a.active_params * (usage[0] + usage[1]) / wall
    return {"concurrency": conc, "requests": n, "wall_s": round(wall, 1), "prompt_tokens": usage[0],
            "completion_tokens": usage[1], "output_tok_s": round(usage[1] / wall, 1),
            "total_tok_s": round((usage[0] + usage[1]) / wall, 1),
            "output_tok_s_per_node": round(usage[1] / wall / a.nodes, 1),
            "per_seq_decode_tok_s": round(a.max_tokens / statistics.median(lat), 1),
            "mfu_vs_bf16_peak_pct": round(100 * flops / (gpus * PEAK["bf16"]), 2),
            "mfu_vs_fp8_peak_pct": round(100 * flops / (gpus * PEAK["fp8"]), 2),
            "latency_p50_s": round(statistics.median(lat), 1), "latency_max_s": round(max(lat), 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True); p.add_argument("--model", required=True)
    p.add_argument("--nodes", type=int, required=True); p.add_argument("--active-params", type=float, required=True)
    p.add_argument("--concurrency", type=int, nargs="+", default=[32, 128, 256])
    p.add_argument("--prompt-words", type=int, default=1500); p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {"args": vars(a), "smoke": smoke(a), "sweep": []}
    print(json.dumps(res["smoke"], indent=1), flush=True)
    for c in a.concurrency:
        res["sweep"].append(level(a, c))
        print(json.dumps(res["sweep"][-1]), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
