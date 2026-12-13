"""Per-GB table of the pruned-model candidates (ilogs-gpu-v20-p13-cand / -p12-cand) against the ilogs-gpu-v19.10 control run in
the same jobs (reports/slurm_scripts/il01b_prn_gb.sh). Uses data/benchmarks/long_bench_table.py's gb_points / wmean on
bench.jsonl restricted, for these three versions, to the given jobs; each job ran the 64 MB rate sets twice, so the table is
computed once per rate replicate (A = first run, B = second; A of the first version in a job includes cold JIT) and\nthe times of B are used (A shown for reference). J = 1.2 x zip + unzip (min per GB).
Run: .venv/bin/python data/benchmarks/prn_gb_table.py JOB [JOB ...]"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_bench_table as L  # noqa: E402

VERS = {"ilogs-gpu-v19.10": "v19.10", "ilogs-gpu-v20-p13-cand": "P13", "ilogs-gpu-v20-p12-cand": "P12"}
jobs = set(sys.argv[1:])
def _rows(f):  # skip a line another running job is still writing
    for l in open(f):
        try:
            yield json.loads(l)
        except json.JSONDecodeError:
            pass
R = list(_rows(L.GBRES))
keep = [r for r in R if r.get("version") not in VERS]
mine = [r for r in R if r.get("version") in VERS and r.get("job") in jobs]
res = {}
for rep, (ver, name) in ((rep, vn) for rep in (0, 1) for vn in VERS.items()):
    # one version at a time: gb_points takes a t1 row's rate run as the first row of the same job and arm, whatever the version.
    # rep 0: the first rate row of (job, version, set) (cold JIT for the job's first version); rep 1: the last readable one
    # (warm; the second run, or the first when the second's line in bench.jsonl was garbled by a concurrent append)
    rows, last = [], {}
    for r in (x for x in mine if x["version"] == ver):
        k = (r["job"], r["set"])
        if r["set"].startswith("t1_"):
            last.setdefault(k, r)
        elif rep == 1 or k not in last:
            last[k] = r
    rows = list(last.values())
    tmp = Path(tempfile.mkdtemp()) / "bench.jsonl"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in keep + rows))
    L.GBRES = tmp
    L.NEWGB = [("prn", "GB archive", name, "#000", [ver])]
    for (kind, lab), d in L.gb_points(L.load_v15()).items():
        if kind != "prn" or len(d) < 2:
            continue
        seg = int(lab.split()[-1][:-1]) * 1024
        r, z, u = L.wmean(d)
        res.setdefault((name, seg), []).append((r, z / 60, u / 60, all(x[3] for x in d.values())))
print(f"{'model':7} {'seg':>6} {'ratio':>16} {'zip min':>15} {'unzip min':>15} {'J':>15} exact  (A/B zip; A/B unzip)")
out = []
for seg in sorted({s for _, s in res}):
    ref = res.get(("v19.10", seg))
    for name in VERS.values():
        x = res.get((name, seg))
        if not x:
            continue
        r = x[0][0]; z, u = x[-1][1], x[-1][2]; J = 1.2 * z + u
        ok = all(a[3] for a in x)
        line = f"{name:7} {seg:>6} {r:7.3f}"
        if ref and name != "v19.10":
            r0 = ref[0][0]; z0, u0 = ref[-1][1], ref[-1][2]; J0 = 1.2 * z0 + u0
            line += f" ({100 * (r / r0 - 1):+5.2f}%) {z:6.2f} ({100 * (z / z0 - 1):+5.1f}%) {u:6.2f} ({100 * (u / u0 - 1):+5.1f}%) {J:6.2f} ({J - J0:+5.2f})"
        else:
            line += f" {'':9} {z:6.2f} {'':9} {u:6.2f} {'':9} {J:6.2f} {'':8}"
        print(line + f" {ok}  ({'/'.join(f'{a[1]:.2f}' for a in x)}; {'/'.join(f'{a[2]:.2f}' for a in x)})")
        out.append(dict(model=name, segment=seg, ratio=r, zip_min=z, unzip_min=u, J=J, exact=ok, reps=x))
Path("data/benchmarks/results/v15_gb/prn_gb_table.json").write_text(json.dumps(dict(jobs=sorted(jobs), rows=out), indent=1))
