"""Merge the shard result files of N processes run at once on one GPU (audit tweak "procsN", data/benchmarks/results/baseline_audit.md).
Each shard file <dir>/<part>_<tag>_s<k>of<N>.json holds its own inputs (same schema as the tool's normal result file, with each
file's t0 / t1 wall-clock stamps). Writes <dir>/<part>_<tag>.json: the union of files, ratio_gm over all, and
per GB = load + (sum of per-file zip or unzip seconds) / bytes x 1e9 / N  (the N processes ran in lockstep on inputs of about the
same size, as for cmix's 8 workers). Check: wall_per_GB_both = (last t1 - first t0) / bytes x 1e9, which should be close to
(zip + unzip per GB - 2 load) when the processes overlapped fully.
Run: python data/benchmarks/concurrent_merge.py DIR PART TAG N [--tweak ID] [--note TEXT]"""
import argparse, glob, json, math
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("part"); ap.add_argument("tag"); ap.add_argument("n", type=int)
ap.add_argument("--tweak", default=""); ap.add_argument("--note", default="")
a = ap.parse_args()
d = Path(a.dir)
shards = [json.loads((d / f"{a.part}_{a.tag}_s{k}of{a.n}.json").read_text()) for k in range(a.n)]
res = {k: v for k, v in shards[0].items() if k not in ("files", "done")}
res["files"] = {n: f for s in shards for n, f in s["files"].items()}
fs = list(res["files"].values())
nb = sum(f["bytes"] for f in fs)
loads = [s["load_s"] for s in shards if "load_s" in s]
res["load_s"] = sorted(loads)[len(loads) // 2]
res["procs"] = a.n
res["slurm_job"] = sorted({str(f["slurm_job"]) for f in fs})
res["ratio_gm"] = math.exp(sum(math.log(f["ratio"]) for f in fs) / len(fs))
res["ratio_pooled"] = nb / sum(f["size"] for f in fs)
res["zip_s_per_MB"] = sum(f["zip_s"] for f in fs) / nb * 1e6 / a.n
res["unzip_s_per_MB"] = sum(f["unzip_s"] for f in fs) / nb * 1e6 / a.n
res["zip_s_per_GB"] = res["load_s"] + sum(f["zip_s"] for f in fs) / nb * 1e9 / a.n
res["unzip_s_per_GB"] = res["load_s"] + sum(f["unzip_s"] for f in fs) / nb * 1e9 / a.n
res["zip_s_per_GB_1proc_equiv"] = res["load_s"] + sum(f["zip_s"] for f in fs) / nb * 1e9
if all("t0" in f for f in fs):
    res["wall_per_GB_both"] = (max(f["t1"] for f in fs) - min(f["t0"] for f in fs)) / nb * 1e9
res["roundtrip"] = all(f["roundtrip"] for f in fs)
res["n_files"] = len(fs)
res["tweak"], res["note"] = a.tweak, a.note
res["done"] = True
(d / f"{a.part}_{a.tag}.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
