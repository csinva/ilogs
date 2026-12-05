"""Per-source statistics of the agent-log corpus (report 03) from the token indexes written by logpile/finetune/prepare.py:
sessions, bytes, tokens before / after removing exact duplicates (sha1 across all sources, first source in SOURCE_ORDER
wins) and credential-flagged sessions, bytes per token, session-length quantiles, the share of bytes in long sessions,
and the train / val split. Writes data/agent_logs/stats.json.
Run: .venv/bin/python data/agent_logs/profile.py
"""
import glob, json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOK = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3")
SESS = Path("/data20/chandan.singh/data/agent_logs/sessions")
RAW = Path("/data20/chandan.singh/data/agent_logs/raw")
# real user sessions first, so a duplicate is attributed to its most original source
SOURCE_ORDER = ["swe_chat", "pairlogs", "dataclaw_pom", "dataclaw_woc", "trace_commons", "pi_sessions", "agentlogs",
                "posttrainbench", "forum_swarm", "pybot_swarm", "charter_societies", "rh_swarm", "subagent_study",
                "swarmeval", "ccbench", "swe_rebench_lb", "longtail_swe", "openresearcher", "bcp_search", "hermes_traces",
                "nemotron_search", "exgentic_otel"]


def du(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and ".cache" not in f.parts)


def main():
    srcs = [s for s in SOURCE_ORDER if (TOK / s).is_dir()] + sorted(p.name for p in TOK.iterdir()
                                                                       if p.is_dir() and p.name not in SOURCE_ORDER)
    docs = {}
    for s in srcs:
        ds = [np.load(f) for f in sorted(glob.glob(str(TOK / s / "part-*.docs.npy")))
              if (SESS / s / (Path(f).name[:-len(".docs.npy")] + ".parquet")).exists()]
        if ds:
            docs[s] = np.concatenate(ds)
    seen = set()
    out = {}
    ov = HERE / "eval_overlap.json"  # sessions overlapping the report 01 eval data (eval_overlap.py)
    excl = set(json.loads(ov.read_text())["exclude_sha1"]) if ov.exists() else set()
    for s, d in docs.items():
        first = np.zeros(len(d), bool)
        _, idx = np.unique(d["sha1"], return_index=True)
        first[idx] = True
        new = np.array([h not in seen for h in d["sha1"].tolist()])
        keep_dup = first & new
        seen.update(d["sha1"].tolist())
        is_ov = np.array([h in excl for h in d["sha1"].tolist()], bool)
        keep = keep_dup & ~d["secret"] & ~is_ov
        k = d[keep]
        b = np.sort(k["nbytes"])
        q = lambda x: int(b[min(len(b) - 1, int(x * len(b)))]) if len(b) else 0
        out[s] = dict(
            raw_gb=du(RAW / s) / 1e9 if (RAW / s).exists() else None,
            sessions_all=int(len(d)), bytes_all=int(d["nbytes"].sum()), tokens_all=int(d["ntok"].sum()),
            dup_sessions=int((~keep_dup).sum()), secret_sessions=int((keep_dup & d["secret"]).sum()),
            eval_overlap_sessions=int((keep_dup & ~d["secret"] & is_ov).sum()),
            sessions=int(len(k)), bytes=int(k["nbytes"].sum()), tokens=int(k["ntok"].sum()),
            bytes_per_token=float(k["nbytes"].sum() / max(1, k["ntok"].sum())),
            q_bytes={"p10": q(.1), "p50": q(.5), "p90": q(.9), "max": int(b[-1]) if len(b) else 0},
            mean_bytes=float(b.mean()) if len(b) else 0.0,
            share_bytes_ge_100k=float(b[b >= 100_000].sum() / max(1, b.sum())),
            share_bytes_ge_1m=float(b[b >= 1_000_000].sum() / max(1, b.sum())),
            val_sessions=int((k["split"] == 1).sum()), val_tokens=int(k["ntok"][k["split"] == 1].sum()),
        )
    tot = {key: sum(v[key] for v in out.values()) for key in ("sessions_all", "bytes_all", "tokens_all", "dup_sessions",
                                                             "secret_sessions", "eval_overlap_sessions", "sessions", "bytes", "tokens", "val_tokens")}
    tot["raw_gb"] = sum(v["raw_gb"] or 0 for v in out.values())
    (HERE / "stats.json").write_text(json.dumps(dict(per_source=out, total=tot), indent=1) + "\n")
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
