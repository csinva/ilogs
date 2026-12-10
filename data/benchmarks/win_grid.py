"""v20l14 KV-read cuts by window (2026-12-10): untrained (unhealed) per-layer window overrides of v20l14, GB-stream bits
(splice_damage.py, marker B, heldout_agent + heldout_syslog) against v20l14 unmodified at the same segment length S.

P (KV positions read per slot-step) = sum over stored layers of mean_{p=1..S} min(W, p), with W = S for full layers
(so a full layer reads (S+1)/2 ~ S/2 on average; the 4 sinks of windowed layers are left out).
Bits % = mean over the two held-out sets of the % change in GB-stream bpb (bpb_gb_llm) vs the reference at the same S.

  python data/benchmarks/win_grid.py submit 1     # ref, Grid A (a-d), single-layer probes, Grid B (global 2048 / 1024)
  python data/benchmarks/win_grid.py submit 2     # (e) from the probes, Grid B on the best 256 variant
  python data/benchmarks/win_grid.py table        # results/v20_win/table.json + printed tables
Each cell: one 1-GPU P4 job (reports/slurm_scripts/il02_v15_splice_damage.sbatch, --out results/v20_win).
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/benchmarks/results/v20_win"
MODEL = "/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged"
BASE = [256, 1024, 256, 0, 256, 1024, 256, 1024, 1024, 1024, 0, 1024, 1024, 1024]
UPPER, ALL8, FULL = [7, 8, 9, 11, 12, 13], [1, 5, 7, 8, 9, 11, 12, 13], [3, 10]
P_TARGET = 8500  # (e): about this P at 4K


def P(wins, S):
    p = np.arange(1, S + 1)
    return float(sum(np.minimum(w or S, p).mean() for w in wins))


def apply(over):
    w = list(BASE)
    for i, v in over.items():
        w[i] = v
    return w


def spec(over):  # --windows 'I,J:W;K:W'
    by = {}
    for i, v in over.items():
        by.setdefault(v, []).append(i)
    return ";".join(",".join(map(str, sorted(ix))) + f":{v}" for v, ix in by.items())


def cells1():
    c = {"ref": ({}, [2048, 4096, 8192])}
    c.update({"a_up512": ({i: 512 for i in UPPER}, [4096, 8192]), "b_up256": ({i: 256 for i in UPPER}, [4096, 8192]),
              "c_all512": ({i: 512 for i in ALL8}, [4096, 8192]), "d_all256": ({i: 256 for i in ALL8}, [4096, 8192])})
    c.update({f"probe{i}": ({i: 256}, [4096]) for i in ALL8})
    c.update({f"g{g}": ({i: g for i in FULL}, [2048, 4096, 8192]) for g in (2048, 1024)})
    return c


def bits(name):
    """{S: {set: bpb_gb_llm}} of one cell, None if not run yet"""
    f = OUT / f"damage_{name}_B.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {S: {s: d["sets"][s][S]["bpb_gb_llm"] for s in d["sets"]} for S in d["sets"]["heldout_agent"]}


def pct(name, S):
    """bits % vs ref at the same S: the mean of the two sets' % changes in GB-stream bpb; also per set"""
    b, r = bits(name)[S], bits("ref")[S]
    per = {s: (b[s] / r[s] - 1) * 100 for s in b}
    return float(np.mean(list(per.values()))), per


def probes():
    return {i: pct(f"probe{i}", "4096")[0] for i in ALL8 if bits(f"probe{i}")}


def cell_e():
    """the greedy pure-256 rule (cut the cheapest probes 1024 -> 256 until P(4K) <= P_TARGET) picks stored 13, 9, 11, 8, 12, 7,
    i.e. exactly (b). So (e) mixes: the 4 cheapest probes at 256, then the next cheapest at 512 until P(4K) <= P_TARGET."""
    pr = [i for i, _ in sorted(probes().items(), key=lambda kv: kv[1])]
    over = {i: 256 for i in pr[:4]}
    for i in pr[4:]:
        if P(apply(over), 4096) <= P_TARGET:
            break
        over[i] = 512
    return over


def best256():
    """the Grid A 256 variant (b or d) with the lowest bits % per % P saved at 4K"""
    r = {}
    p0 = P(BASE, 4096)
    for n, over in (("b_up256", {i: 256 for i in UPPER}), ("d_all256", {i: 256 for i in ALL8})):
        if bits(n):
            r[n] = (pct(n, "4096")[0] / ((1 - P(apply(over), 4096) / p0) * 100), over)
    n = min(r, key=lambda k: r[k][0])
    return n, r[n][1]


def cells2():
    c = {"e_mix": (cell_e(), [4096, 8192])}
    n, over = best256()
    print("best 256 variant", n, over)
    c[f"{n}+full"] = (over, [2048, 4096, 8192])
    for g in (2048, 1024):
        c[f"{n}+g{g}"] = ({**over, **{i: g for i in FULL}}, [2048, 4096, 8192])
    return c


def submit(cells):
    (OUT / "cells.json").write_text(json.dumps({**(json.loads((OUT / "cells.json").read_text()) if (OUT / "cells.json").exists() else {}),
                                                **{k: dict(over={str(i): v for i, v in o.items()}, S=s, windows=apply(o)) for k, (o, s) in cells.items()}}, indent=1) + "\n")
    for name, (over, S) in cells.items():
        if (OUT / f"damage_{name}_B.json").exists():
            continue
        extra = f"--S {' '.join(map(str, S))} --out {OUT}" + (f" --windows {spec(over)}" if over else "")
        env = dict(__import__("os").environ, MODEL=MODEL, NAME=name, MARKER="B", EXTRA=extra)
        j = subprocess.run(["sbatch", "--parsable", "--time=00:30:00", f"--job-name=il02-win-{name}",
                            str(ROOT / "reports/slurm_scripts/il02_v15_splice_damage.sbatch")], env=env, cwd=ROOT, capture_output=True, text=True)
        print(name, extra, "->", j.stdout.strip() or j.stderr.strip())


def table():
    cells = json.loads((OUT / "cells.json").read_text())
    rows = []
    for name, c in cells.items():
        b = bits(name)
        if not b:
            continue
        for S in b:
            p, p0 = P(c["windows"], int(S)), P(BASE, int(S))
            (db, per), dp = pct(name, S), (1 - p / p0) * 100
            rows.append(dict(cell=name, S=int(S), windows=c["windows"], P=round(p), P_ref=round(p0), P_saved_pct=round(dp, 2),
                             bits_pct=round(db, 3), bits_pct_agent=round(per["heldout_agent"], 3), bits_pct_syslog=round(per["heldout_syslog"], 3), bits_per_pct_P=round(db / dp, 4) if dp > 0 else None))
    pr = {i: round(v, 3) for i, v in probes().items()}
    res = dict(model=MODEL, base_windows=BASE, P_formula="sum over stored layers of mean_{p=1..S} min(W, p), W = S for full layers; sinks left out",
               bits="GB-stream bits (splice_damage marker B), heldout_agent + heldout_syslog, mean of the two sets' % change in bpb_gb_llm vs ref at the same S",
               probes_4k_1024to256_bits_pct=pr, rows=rows)
    for S in {r["S"] for r in rows}:  # Pareto frontier per S: no other cell has both lower P and lower bits
        rs = [r for r in rows if r["S"] == S]
        for r in rs:
            r["frontier"] = not any(o["P"] < r["P"] and o["bits_pct"] < r["bits_pct"] for o in rs)
    res["rows"] = rows
    (OUT / "table.json").write_text(json.dumps(res, indent=1) + "\n")
    print("probes (4K, one layer 1024->256, bits %):", pr)
    for S in sorted({r["S"] for r in rows}):
        print(f"\nS={S}  {'cell':<18}{'P':>7}{'P saved%':>10}{'bits%':>9}{'bits/%P':>9}  frontier")
        for r in sorted((r for r in rows if r["S"] == S), key=lambda r: r["P"]):
            print(f"      {r['cell']:<18}{r['P']:>7}{r['P_saved_pct']:>10.1f}{r['bits_pct']:>9.3f}{(r['bits_per_pct_P'] or 0):>9.4f}  {'*' if r['frontier'] else ''}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        submit(cells1() if sys.argv[2] == "1" else cells2())
    elif cmd == "table":
        table()
