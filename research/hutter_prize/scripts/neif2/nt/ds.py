#!/usr/bin/env python3
"""Estimated change of S (bytes, vs 93,388,956) from a change of transformer bits/token on the full stream:
dS = d(bits/token) x 487,298,491 tokens / 8 x pass-through 0.75.
  ds.py <bits/token> [ref bits/token, default the H1 measurement in scores/full_shipped_fp32.json]
  ds.py --jsonl   (all full-stream rows of results/neif2_runs.jsonl)"""
import json, math, sys
N, PT, S0 = 487_298_491, 0.75, 93_388_956
H1 = "/data20/chandan.singh/hutter/neif2/scores/full_shipped_fp32.json"
RUNS = "/data/chandan.singh/misc/ilogs/research/hutter_prize/results/neif2_runs.jsonl"


def ref():
    try:
        return json.load(open(H1))["scored"]["bits_per_tok"]
    except Exception:
        return 1.4051


def ds(bits, r):
    return (bits - r) * N / 8 * PT


if __name__ == "__main__":
    if sys.argv[1] == "--jsonl":
        r = ref()
        for l in open(RUNS):
            d = json.loads(l)
            if d.get("subset") != "all":
                continue
            b = d["nats_per_tok"] / math.log(2)
            print("%-16s %-6s %.5f bits/token  d %+.5f  dS %+10.0f B  (%.3f %% of S)" % (d["run"], d["score_phase"], b, b - r, ds(b, r), 100 * ds(b, r) / S0))
    else:
        b = float(sys.argv[1]); r = float(sys.argv[2]) if len(sys.argv) > 2 else ref()
        print("d %+.5f bits/token -> dS %+.0f B (%.3f %% of S)" % (b - r, ds(b, r), 100 * ds(b, r) / S0))
