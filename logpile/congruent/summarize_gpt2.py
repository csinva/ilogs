"""Aggregate gpt2_small.py runs (+ code_check.py) into data/congruent/results/gpt2_small_summary.{json,md}."""
import glob, json, os, statistics as st, sys

RUNS = sys.argv[1] if len(sys.argv) > 1 else "/data20/chandan.singh/runs/gpt2_small"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "congruent", "results")
V = ["base", "poe1", "poe2", "poe4", "argmax", "small"]
KEYS = ["bits_per_token_gpt2", "bits_per_token_gpt2xl", "bits_per_byte_gpt2", "ppl_gpt2xl", "rep4", "nucleus_size",
        "pick_is_big_argmax", "tokens_per_s"]
summ = {}
for v in V:
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/gen_{v}_s*.json"))]
    if not runs:
        continue
    summ[v] = {k: st.mean(r[k] for r in runs) for k in KEYS}
    summ[v]["seeds"] = len(runs)
    summ[v]["bits_per_token_gpt2_seed_range"] = [min(r["bits_per_token_gpt2"] for r in runs), max(r["bits_per_token_gpt2"] for r in runs)]
for v in V + ["greedy"]:
    f = f"{RUNS}/lambada_{v}_s0.json"
    if os.path.exists(f):
        summ.setdefault(v, {})["lambada_acc"] = json.load(open(f))["accuracy"]
cc = f"{RUNS}/code_check.json"
if os.path.exists(cc):
    for v, r in json.load(open(cc)).items():
        summ.setdefault(v, {}).update({f"cc_{k}": x for k, x in r.items()})
json.dump(summ, open(f"{OUT}/gpt2_small_summary.json", "w"), indent=1)
base = summ.get("base", {})
rows = ["| variant | bits/token (GPT-2 coder) | vs base | bits/token (GPT-2-XL coder) | bits/byte (GPT-2) | GPT-2-XL ppl | repeated 4-grams | LAMBADA acc | real LM bytes / gzip bytes |",
        "|---|---|---|---|---|---|---|---|---|"]
for v in ["greedy"] + V:
    s = summ.get(v)
    if not s:
        continue
    f = lambda k, fmt="{:.3f}": fmt.format(s[k]) if k in s else "n/a"
    rel = f"{s['bits_per_token_gpt2'] / base['bits_per_token_gpt2']:.2f}x" if "bits_per_token_gpt2" in s and base else "n/a"
    real = (f"{s['cc_lm_gpt2_continuation_bytes_mean']:.0f} / {s['cc_gzip9'] / 389:.0f}" if "cc_gzip9" in s else "n/a")
    rows.append(f"| {v} | {f('bits_per_token_gpt2')} | {rel} | {f('bits_per_token_gpt2xl')} | {f('bits_per_byte_gpt2')} | "
                f"{f('ppl_gpt2xl', '{:.2f}')} | {f('rep4', '{:.1%}')} | {f('lambada_acc', '{:.1%}')} | {real} |")
open(f"{OUT}/gpt2_small_summary.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
