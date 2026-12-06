#!/usr/bin/env python3
"""Append a container-proxy row to results/neif2_container.jsonl for every full-stream QAT run in results/neif2_runs.jsonl
that has none yet. Proxy = order-0 entropy of the int codes (step0_entropy.py with the run's own qrow from cfg.json 'mixed',
else the shipped one); it matches the shipped container (3.180 vs 3.18 bits/weight). dS = loss part at pass-through 0.75
+ 2 x code-byte change (weights sit in the compressor and count again in S).
usage: $NT_PY container_rows.py
"""
import json, os, subprocess, sys

HP = "/data/chandan.singh/misc/ilogs/research/hutter_prize"
RUNS = "/data20/chandan.singh/hutter/neif2/runs"
SHIP_Q = "/data20/chandan.singh/hutter/neif2/ckpt/shipped_qrow.npz"
SHIP_CODE = 3_673_329
H1, TOK, PT = 1.405072, 487_298_491, 0.75
TMP = "/home/chandan.singh/.claude/jobs/d590bc58/tmp"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


runs = {r["run"]: r for r in jl(f"{HP}/results/neif2_runs.jsonl")}
have = {r["run"] for r in jl(f"{HP}/results/neif2_container.jsonl")}
for name, r in runs.items():
    if name in have or r.get("subset", "all") != "all" or r.get("score_phase") != "fp32":
        continue
    rd = f"{RUNS}/{name}"
    if not os.path.exists(f"{rd}/model.tch"):
        continue
    try:
        q = json.load(open(f"{rd}/cfg.json")).get("mixed") or SHIP_Q
    except Exception:
        q = SHIP_Q
    out = f"{TMP}/ent_{name}.json"
    subprocess.run([sys.executable, f"{HP}/scripts/neif2/nt/step0_entropy.py", f"{rd}/model.tch", q, "-", out],
                   check=True, stdout=subprocess.DEVNULL)
    code = round(json.load(open(out))["code_bytes_order0"])
    bits = r["bits_per_tok"] if "bits_per_tok" in r else r["nats_per_tok"] / 0.6931471805599453
    loss = round((bits - H1) * TOK / 8 * PT)
    row = {"run": name, "code_bytes_order0": code, "shipped_code_bytes_order0": SHIP_CODE, "d_code_bytes": code - SHIP_CODE,
           "dS_container_x2": 2 * (code - SHIP_CODE), "dS_loss_pt075": loss, "dS_total_est": loss + 2 * (code - SHIP_CODE),
           "qrow": os.path.basename(q)}
    print(json.dumps(row))
    with open(f"{HP}/results/neif2_container.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
