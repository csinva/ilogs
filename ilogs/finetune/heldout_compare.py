"""Held-out results against a reference (heldout_eval.py JSONs): % change of bits per byte per set, at S = 8,192 (main bpb)
and S = 32,768 (by_position bpb_copies), for the sets both files have (main and secondary).
  python -m ilogs.finetune.heldout_compare --ref data/agent_logs/results/v11/v14_probes/zz15h_v15b_off.json data/agent_logs/results/heldout/X.json ...
Prints a markdown table; --out writes the numbers as JSON."""
import argparse
import json
from pathlib import Path


def rows(d):
    out = {}
    for grp in ("sets", "secondary"):
        for k, v in (d.get(grp) or {}).items():
            if isinstance(v, dict) and "bpb" in v:
                out[k] = (v["bpb"], (v.get("by_position") or {}).get("bpb_copies"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ref = rows(json.load(open(a.ref)))
    res = {}
    for f in a.models:
        d = json.load(open(f))
        r = rows(d)
        res[d.get("name", Path(f).stem)] = {k: dict(bpb8k=v[0], pct8k=round(100 * (v[0] / ref[k][0] - 1), 2),
                                                    pct32k=round(100 * (v[1] / ref[k][1] - 1), 2) if v[1] and ref[k][1] else None)
                                            for k, v in r.items() if k in ref}
    sets = [k for k in ref if all(k in v for v in res.values())]
    print("| model | " + " | ".join(sets) + " |\n|---|" + "---|" * len(sets))
    for n, v in res.items():
        print(f"| {n} (8K) | " + " | ".join(f"{v[k]['pct8k']:+.2f}" for k in sets) + " |")
        print(f"| {n} (32K) | " + " | ".join(f"{v[k]['pct32k']:+.2f}" if v[k]["pct32k"] is not None else "-" for k in sets) + " |")
    if a.out:
        json.dump(dict(ref=a.ref, results=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
