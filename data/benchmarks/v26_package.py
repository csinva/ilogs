"""v26s10 post-heal steps (2026-12-11): v24w healed 5K steps on mix_s10's windows (data/benchmarks/v26_probe.py) with K4 keys on
stored 3 and 10 (QAT g=k4, K4_LAYERS=3,10). The flow of v25k4_package.py:

  1. bits: splice_damage.py marker B at 4K on the final merge -> results/v26_probe/damage_v26s10_s5000_B.json (if the driver's eval
     is missing), v26_probe.py table (vs v24w unmodified, damage_ref_B there)
  2. int: intv3_ref build (--vocab 151669 --input-rows 151669); meta "k4_layers" = [3, 10] and the windows from the config
  3. vector: intv3_ref vector, cpu + cuda (short, long, wrap 8,192 on cuda: the 64 / 128 / 1,024 / 2,048 rings wrap many times),
     annotated with k4_layers, windows, spec hashes and git HEAD
  4. ring check: intv3_check.py --vec (engine_intv3.IntV3Fast with the K4 ring caches) -> results/v14_int/intv3_check_v26s10.json;
     a failure is recorded, not fatal

  python data/benchmarks/v26_package.py --merged <run>/merged [--steps eval,build,vector,ring]
Job: reports/slurm_scripts/il02_v26_post.sbatch (MERGED=...).
"""
import argparse, hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/bin/python")
TAG = "v26s10"
INT = Path(f"/data20/chandan.singh/models/ilogs-int-v3-{TAG}")
VEC = ROOT / f"data/agent_logs/results/v11/int_v3_{TAG}_test_vector.json"
CHECK = ROOT / f"data/benchmarks/results/v14_int/intv3_check_{TAG}.json"
OUT = ROOT / "data/benchmarks/results/v26_probe"
WINDOWS = [64, 128, 64, 1024, 64, 128, 64, 64, 64, 64, 2048, 64, 128, 64]


def sh(*cmd):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"  exit {r.returncode}", flush=True)
    return r.returncode


def fsha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--steps", default="eval,build,vector,ring")
    a = ap.parse_args()
    steps = a.steps.split(",")
    cfg = json.loads((Path(a.merged) / "config.json").read_text())
    assert cfg.get("ilogs_k4_layers") == [3, 10] and cfg["ilogs_qat"].get("g") == "k4", (cfg.get("ilogs_k4_layers"), cfg.get("ilogs_qat"))
    assert cfg.get("ilogs_windows") == WINDOWS, cfg.get("ilogs_windows")
    if "eval" in steps:
        if not (OUT / f"damage_{TAG}_s5000_B.json").exists():
            sh(PY, "data/benchmarks/splice_damage.py", "--model", a.merged, "--name", f"{TAG}_s5000", "--marker", "B", "--S", "4096", "--out", str(OUT))
        sh(PY, "data/benchmarks/v26_probe.py", "table")
    if "build" in steps:
        assert sh(PY, "-m", "ilogs.finetune.intv3_ref", "build", "--src", a.merged, "--out", str(INT), "--vocab", "151669", "--input-rows", "151669",
                  "--note", f"{TAG}: v24w + 5K-step heal on windows {WINDOWS} (mix_s10, data/benchmarks/v26_probe.py) with K4 keys on stored 3, 10") == 0
    if "vector" in steps:
        assert sh(PY, "-m", "ilogs.finetune.intv3_ref", "vector", "--model", str(INT / "model.safetensors"), "--out", str(VEC), "--devices", "cpu", "cuda") == 0
        v = json.loads(VEC.read_text())
        from safetensors import safe_open
        with safe_open(str(INT / "model.safetensors"), "pt") as f:
            meta = json.loads(f.metadata()["ilogs"])
        v["k4_layers"] = meta.get("k4_layers")
        v["windows"] = WINDOWS
        v["k4_note"] = ("layers k4_layers keep K4 keys (ilogs/finetune/intv4_k4_draft.py items 1-4) on their windowed ring caches "
                        "(stored 3 at 1,024 + 4 sinks, stored 10 at 2,048 + 4 sinks); wrap (8,192 tokens) wraps every ring several times")
        v["spec_sha256"] = {p: fsha(ROOT / p) for p in ("ilogs/finetune/intv3_ref.py", "ilogs/finetune/intv4_k4_draft.py", "ilogs/finetune/intv2_ref.py", "ilogs/engine_intv3.py")}
        v["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        v["rows_T"] = {k: len(v[k]["tokens"][0]) for k in ("short", "long", "wrap") if k in v}
        VEC.write_text(json.dumps(v, indent=1))
        print("vector", VEC, "k4_layers", v["k4_layers"], "devices_agree", v.get("devices_agree"), flush=True)
    if "ring" in steps:
        rc = sh(PY, "data/benchmarks/intv3_check.py", "--vec", str(VEC), "--out", str(CHECK))
        if rc:
            CHECK.write_text(json.dumps(dict(vector=VEC.name, error=f"intv3_check.py exit {rc} (engine K4 ring path, ilogs-main's)"), indent=1))


if __name__ == "__main__":
    main()
