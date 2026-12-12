"""v28q heal evals: per merge, quality_diag score (Fig. 2a-weighted: geometric 3/4 PairLogs + 1/4 enwik8 bpb) at 4K and 8K events and
the four sets, % vs v27g and vs pair_v26p4096 (negative = fewer bits), plus pair_eval ev4096 per set (results/pair_pack/<tag>).
Writes data/benchmarks/results/quality_diag/v28q_table.json. Run: .venv/bin/python data/benchmarks/v28q_table.py [tags ...]"""
import json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QD, PP = ROOT / "data/benchmarks/results/quality_diag/score", ROOT / "data/benchmarks/results/pair_pack"
SETS = ["agent", "syslog", "pairlogs", "enwik8"]
REFS = {"v27g": ("v27g", "v27g_merged"), "pair_v26p4096": ("pair_v26p4096", "pair_v26p4096")}  # quality_diag name, pair_pack tag
# il02-kvw (2026-12-12): head-split arms kvw_A / kvw_B (and their _step<N>) are also compared with v28q and the native control kvw_C
KVW_REFS = {"v28q": ("v28q", "v28q"), "kvw_C": ("kvw_C", "kvw_C")}


def load(d, suffix):
    return {s: json.loads((d / f"{s}_{suffix}.json").read_text())["bpb"] for s in SETS if (d / f"{s}_{suffix}.json").exists()}


def fig2a(b):
    return math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"])) if "pairlogs" in b and "enwik8" in b else None


def pct(x, y):
    return None if x is None or y is None else round(100 * (x / y - 1), 3)


def main():
    tags = sys.argv[1:] or sorted(p.name for p in QD.glob("v28q*")) + sorted(p.name for p in QD.glob("kvw_*"))
    out = {}
    for t in tags:
        row = {}
        refs = dict(REFS, **KVW_REFS) if t.startswith("kvw_") else REFS
        for seg in (4096, 8192):
            b = load(QD / t, f"ev{seg}")
            if not b:
                continue
            row[f"qd{seg}"] = dict(bpb=b, fig2a_bpb=fig2a(b), vs={r: dict({s: pct(b[s], rb[s]) for s in b if s in rb}, fig2a=pct(fig2a(b), fig2a(rb)))
                                                                  for r, (q, _) in refs.items() for rb in [load(QD / q, f"ev{seg}")]})
        pe = load(PP / t, "ev4096")
        if pe:
            row["pair_eval_ev4096"] = dict(bpb=pe, vs={r: dict({s: pct(pe[s], rb[s]) for s in pe if s in rb}, fig2a=pct(fig2a(pe), fig2a(rb)))
                                                       for r, (_, p) in refs.items() for rb in [load(PP / p, "ev4096")]})
        out[t] = row
        for k, v in row.items():
            for r, d in v["vs"].items():
                print(f"{t:22s} {k:17s} vs {r:14s} " + " ".join(f"{s}={x:+.2f}%" for s, x in d.items() if x is not None))
    f = ROOT / "data/benchmarks/results/quality_diag/v28q_table.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps(dict(old, **out), indent=1) + "\n")


if __name__ == "__main__":
    main()
