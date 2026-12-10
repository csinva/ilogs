"""Group model pilot: bits ratio vs v18wd_long per run / step / set, and the position-in-group profile
(data/benchmarks/results/group/<run>/<set>_step<N>.json from ilogs/finetune/group_model.py eval).
Run: .venv/bin/python data/benchmarks/group/summary.py [--profile RUN STEP]"""
import glob, json, sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results/group"
rows = {}
for f in glob.glob(str(RES / "*/heldout_*_step*.json")) + glob.glob(str(RES / "*/zbench_*_step*.json")):
    d = json.loads(Path(f).read_text())
    rows.setdefault((d["run"], d["step"]), {})[d["set"]] = d
print(f"{'run':24s} {'step':>5s} {'agent':>7s} {'syslog':>7s}")
for (run, st), s in sorted(rows.items()):
    print(f"{run:24s} {st:5d} " + " ".join(f"{s[k]['bits_ratio']:7.3f}" if k in s else "      -" for k in ("heldout_agent", "heldout_syslog")))
if "--profile" in sys.argv:
    run, st = sys.argv[sys.argv.index("--profile") + 1], int(sys.argv[sys.argv.index("--profile") + 2])
    for k, d in rows[(run, st)].items():
        print(k, "j: group/base bits ratio")
        print(" ".join(f"{j}:{v['bits_group'] / max(v['bits_base'], 1e-9):.2f}" for j, v in d["by_j"].items()))
