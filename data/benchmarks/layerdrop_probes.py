"""Untrained layer-drop probes on v18wc (ilogs-main, 2026-12-10): which stored layers can go (fewer weight reads and FLOPs per
token, after the KV-read cuts of kv_probes.py), ranked by GB-stream bits lost (splice_damage.py, marker B, deduped GB stream,
bpb_gb_llm) at S 16K and 32K, vs v18wc with all 20 layers.

v18wc: 20 stored layers; globals stored 6, 14 (full) and 1, 8 (windowed at 2,048); lower 8 windowed layers (0,2,3,4,5,7,9,10)
at 256, upper 8 (11,12,13,15..19) at 1,024 (+4 sinks); 8 KV heads everywhere. An arm removes stored layers after loading
(the remaining layers keep their own windows, static QAT steps and norms; the residual stream skips the dropped blocks):
  ref       no drop (the same forward as the arms)
  d<i>      drop stored layer i (every layer but the globals 1, 6, 8, 14)
  d<i>_<j>  drop stored layers i and j (pairs picked from the best singles)
KV reads per token at context S as in kv_probes.py (2 x KV heads x visible positions; windowed: min(S, W + 4 sinks)).
  run ARM [ARM ...]   splice_damage on each arm (S 16384 32768, marker B) -> results/v18_kv/layerdrop/damage_<ARM>_B.json
  table               results/v18_kv/layerdrop_v18wc.json and the ranking (printed)
Run: reports/slurm_scripts/il02_layerdrop.sbatch (ARMS="ref d0 d2" ...)
"""
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wc_heal/merged"
OUT = ROOT / "data/benchmarks/results/v18_kv/layerdrop"
GLOBALS = [1, 6, 8, 14]
NL, SINKS = 20, 4
SINGLES = [i for i in range(NL) if i not in GLOBALS]


def drops(arm):
    return [] if arm == "ref" else [int(x) for x in arm[1:].split("_")]


def kv_reads(drop, S):
    cfg = json.loads((Path(MODEL) / "config.json").read_text())
    w, hk = cfg["ilogs_windows"], cfg.get("ilogs_kv_heads") or [8] * NL
    return sum(2 * h * (S if W == 0 else min(S, W + SINKS)) for i, (W, h) in enumerate(zip(w, hk)) if i not in drop)


def damage(drop, args):
    """splice_damage.main with qwen3.load wrapped to remove the stored layers in drop."""
    import torch.nn as nn
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import splice_damage as SD
    load = SD.Q.load

    def load_drop(*a, **k):
        m = load(*a, **k)
        m.layers = nn.ModuleList([l for i, l in enumerate(m.layers) if i not in drop])
        print("dropped", drop, "->", len(m.layers), "layers", flush=True)
        return m
    SD.Q.load = load_drop
    sys.argv = ["splice_damage.py"] + args
    SD.main()


def run(arms):
    for arm in arms:
        if (OUT / f"damage_{arm}_B.json").exists():
            print("skip", arm, flush=True)
            continue
        print("arm", arm, drops(arm), flush=True)
        subprocess.run([sys.executable, __file__, "_damage", ",".join(map(str, drops(arm))), "--model", MODEL, "--name", arm,
                        "--marker", "B", "--S", "16384", "32768", "--out", str(OUT)], check=False)


def table():
    ref = json.loads((OUT / "damage_ref_B.json").read_text())
    old = json.loads((ROOT / "data/benchmarks/results/v15_splice/damage_v18wc_B.json").read_text())  # il02-kv-dmg-v18wc
    rows = []
    for f in sorted(OUT.glob("damage_*_B.json")):
        arm = f.name[len("damage_"):-len("_B.json")]
        d, dr = json.loads(f.read_text()), drops(arm)
        bits = {f"{s.split('_')[1]}_{S // 1024}k": round(100 * (d["sets"][s][str(S)]["bpb_gb_llm"] / ref["sets"][s][str(S)]["bpb_gb_llm"] - 1), 3)
                for s in ("heldout_agent", "heldout_syslog") for S in (16384, 32768)}
        mean = round(sum(bits.values()) / 4, 3)
        rows.append(dict(arm=arm, drop=dr, layers=NL - len(dr), bits_pct=bits, bits_pct_mean=mean,
                         bits_pct_per_layer=round(mean / len(dr), 3) if dr else None,
                         kv_saved_pct_16k=round(100 * (1 - kv_reads(dr, 16384) / kv_reads([], 16384)), 2),
                         kv_saved_pct_32k=round(100 * (1 - kv_reads(dr, 32768) / kv_reads([], 32768)), 2),
                         bpb_gb_llm={s: {S: r["bpb_gb_llm"] for S, r in v.items()} for s, v in d["sets"].items()}))
    rows.sort(key=lambda r: (len(r["drop"]), r["bits_pct_mean"]))
    check = {s: {S: [ref["sets"][s][S]["bpb_gb_llm"], old["sets"][s][S]["bpb_gb_llm"]] for S in ("16384", "32768")} for s in ref["sets"]}
    (OUT.parent / "layerdrop_v18wc.json").write_text(json.dumps(dict(
        model=MODEL, metric="GB-stream bits % vs v18wc (splice_damage.py marker B, deduped, bpb_gb_llm), untrained layer drop",
        bits_pct_mean="mean of agent/syslog x 16K/32K", ref_vs_kv_dmg_v18wc=check, rows=rows), indent=1) + "\n")
    print(f"{'arm':8} {'agent16':>8} {'agent32':>8} {'sys16':>8} {'sys32':>8} {'mean':>7} {'/layer':>7} {'KV16%':>6}")
    for r in rows:
        b = r["bits_pct"]
        print(f"{r['arm']:8} {b['agent_16k']:8.3f} {b['agent_32k']:8.3f} {b['syslog_16k']:8.3f} {b['syslog_32k']:8.3f} "
              f"{r['bits_pct_mean']:7.3f} {r['bits_pct_per_layer'] or 0:7.3f} {r['kv_saved_pct_16k']:6.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "_damage":
        damage([int(x) for x in sys.argv[2].split(",") if x], sys.argv[3:])
    elif sys.argv[1] == "table":
        table()
