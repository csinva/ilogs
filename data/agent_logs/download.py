"""Download the agent-log fine-tuning sources (report 02) into /data20/chandan.singh/data/agent_logs/raw/<name>/.
Each source in SOURCES is a Hugging Face dataset repo plus allow/ignore patterns (or a custom fetch function for
non-HF sources). Skips files already present (snapshot_download resumes). Uses HF_TOKEN for gated repos.
Run: env -u HF_HUB_CACHE HF_HOME=/data20/chandan.singh/.cache/huggingface .venv/bin/python data/agent_logs/download.py NAME [NAME ...]
     .venv/bin/python data/agent_logs/download.py --list
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

RAW = Path("/data20/chandan.singh/data/agent_logs/raw")

# name -> dict(repo=..., allow=[...], ignore=[...]) ; sizes are the repo-file totals of the allowed files
SOURCES = {
    # coding-agent native session files (Claude Code, Codex, Gemini CLI, OpenCode, ...)
    "swe_chat": dict(repo="SALT-NLP/SWE-chat", allow=["transcripts/*", "transcripts1/*", "transcripts_subagent/*",
                                                       "sessions.parquet", "README.md"]),
    # PairLogs per-row conversations (tier A), Aider included (user, 2026-12-05; data/pairlogs drops it for the benchmark)
    "pairlogs": dict(repo="zanwenfu/PairLogs", allow=["conversations/*", "conversations_subagents/*", "data/*",
                                                      "README.md", "LICENSE.md"]),
    # GitHub cloud-agent sessions (Copilot / Claude / Codex), CC-BY-4.0; first 160 of 505 log shards (~20 GB of 63 GB)
    "agentlogs": dict(repo="risenlab/agentlogs", revision="1.0-20261008",
                      allow=["agent_session_logs/part_000[0-9][0-9]_*", "agent_session_logs/part_001[0-5][0-9]_*",
                             "agent_sessions/*", "agent_tasks/*", "README.md", "DATA_LICENSE", "docs/*"]),
    # multi-agent debate / coordination episodes (2-16 agents, open models), MIT
    # round 3 (search of 2026-12-05 evening): licences and canaries checked on the cards (catalog.py)
    "terminal_trials": dict(repo="VettoAI/terminal-tasks-open-trials", allow=["trials/*/*/agent/trajectory.json", "README.md"]),  # apache-2.0, ATIF
    "oneshot3d": dict(repo="cfahlgren1/oneshot-3d-bench-traces"),                                         # cc-by-4.0, 28 long native sessions
    "termgrade": dict(repo="ai-and/termgrade-trajectories", allow=["data/messages/*.parquet", "README.md"]),  # apache-2.0
    "agent_collusion": dict(repo="SALT-NLP/agent-collusion", allow=["README.md", "LICENSE"], prefix="traces/", every=3),  # MIT, 1/3 of traces
    "wildclaw_roller": dict(repo="Valen-Team/Roller-WildClawBench-Trajectories", allow=["README.md"], prefix="traces/", every=4),  # MIT, 1/4
    "wildclaw": dict(repo="internlm/WildClawBench-Trajectories", allow=["traces/**", "README.md"]),       # MIT, 12 models on OpenClaw
    "kernelbench_hard": dict(repo="Infatoshi/kernelbench-hard-traces", allow=["**/*.jsonl", "*.csv", "README.md"]),  # MIT
    "kernelbench_mega": dict(repo="Infatoshi/kernelbench-mega-traces", allow=["**/*.jsonl", "*.csv", "README.md"]),  # MIT
    "agent_waste": dict(repo="huiminz3/How_Do_AI_Agents_Waste_Your_Money"),                               # cc-by-4.0, 7 harnesses
    "swebl_traces": dict(repo="melissapan/swe-bench-lite-agent-traces-v14", allow=["traces/*/*/trace.jsonl", "README.md", "LICENSE*"]),  # cc-by-4.0
    "dataclaw_zw": dict(repo="zhiyaowang/dataclaw-zhiyaowang"),                                           # MIT, one developer
    "hcompany_cu": dict(repo="Hcompany/trajectories", allow=["data/**/*.json", "README.md"]),             # apache-2.0, computer use (no images)
    "codex_desktop": dict(repo="israellaguan/codex-tool-use-trajectories", allow=["traces/*.jsonl", "README.md"]),  # MIT, real Codex Desktop
    "pi_glm_rebench": dict(repo="whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces"),         # cc-by-4.0, pi harness
    # general text (not agent logs) mixed in at ~20% of training tokens to limit forgetting (user, 2026-12-05); ODC-By;
    # educational web pages, 4 of 14 shards of sample/10BT (8.6 GB); wikipedia.org rows are dropped in build.py (test data)
    "fineweb_edu": dict(repo="HuggingFaceFW/fineweb-edu", allow=[f"sample/10BT/00{i}_00000.parquet" for i in range(4)] + ["README.md"]),
    # deep-research / search agents with full search + page-visit tool outputs
    "bcp_search": dict(repo="liuqi6777/bcp_search_agent_trajectory"),                       # apache-2.0, 6 agents x 830 q
    "openresearcher": dict(repo="OpenResearcher/OpenResearcher-Dataset"),                   # MIT, 97,630 rows
    "hermes_traces": dict(repo="lambda/hermes-agent-reasoning-traces"),                     # apache-2.0, Kimi-K2.5 / GLM-5.1
    "nemotron_search": dict(repo="nvidia/Nemotron-SFT-Agentic-v2", allow=["data/search.jsonl", "README.md"]),  # cc-by-4.0
    # OpenTelemetry GenAI spans (observability log format); no licence stated
    # swarm of 1,000 DeepSeek-V4.1-Flash agents, one trace file per agent; every 5th agent file (200, ~6.7 GB of 33.5 GB)
    "pybot_swarm": dict(repo="HuggingFaceSwarms/pybot-traces", every=5, prefix="traces/",
                        allow=["traces/_manifest.jsonl", "README.md", "LICENSE"]),
    # 10-hour post-training tasks run by Claude Code / Codex / Gemini CLI; only the agent's stdout log per run
    "posttrainbench": dict(repo="aisa-group/PostTrainBench-Trajectories", allow=["*/solve_out.txt", "README.md"]),
    # real personal Claude Code / Codex sessions (DataClaw exports); per-day files, not the merged copy
    "dataclaw_pom": dict(repo="peteromallet/my-dataclaw-data", ignore=["conversations.jsonl"]),
    "dataclaw_woc": dict(repo="woctordho/dataclaw"),
    "trace_commons": dict(repo="trace-commons/agent-traces"),                # unmodified CLI session files, CC-BY-4.0
    "pi_sessions": dict(repo="MaxDevv/real-pi-coding-agent-traces-sessions"),  # licence "other"
    "ccbench": dict(repo="zai-org/CC-Bench-trajectories"),                   # Claude Code harness, MIT
    # SWE benchmark rollouts from many models / scaffolds (diversity of harness formats)
    "swe_rebench_lb": dict(repo="nebius/SWE-rebench-leaderboard-trajectories"),
    "longtail_swe": dict(repo="nebius/Longtail-SWE-trajectories"),
    # ---- swarms / multi-agent (second search, 2026-12-05)
    # 2-100 Claude Code / Codex agents sharing a forum on 12 h research tasks, CC-BY-4.0; whole runs: every 10th forum
    # run (all agents + forum posts), all orchestrator (1 planner + 9 workers) and 120 h chain runs (~4.4 GB gz of 42.7)
    "forum_swarm": dict(repo="junlinw/autoresearch-solo-vs-forum", runs=dict(forum=10, orch=1, longrun=1),
                        allow=["README.md", "manifest/*"]),
    # remainders of the two main swarm sources (user approval 2026-12-05, past the 100 GB budget): all forum and solo runs,
    # all 1,000 pybot agents; same local dirs, so already-downloaded files are skipped
    "forum_swarm_all": dict(repo="junlinw/autoresearch-solo-vs-forum", runs=dict(forum=1, orch=1, longrun=1, solo=1),
                            allow=["README.md", "manifest/*"], dir="forum_swarm",
                            run_files=["transcripts/*", "forum_posts.jsonl", "orch_messages.jsonl"]),
    "pybot_swarm_all": dict(repo="HuggingFaceSwarms/pybot-traces", every=1, prefix="traces/",
                            allow=["traces/_manifest.jsonl", "README.md", "LICENSE"], dir="pybot_swarm"),
    "charter_societies": dict(repo="zachmacsmith/charter-runs", allow=["raw/*", "catalog.*", "README.md"]),  # CC-BY
    "rh_swarm": dict(repo="BurnyCoder/agent-swarm-reward-hacking-epidemiology", allow=["raw/*", "rounds/*", "README.md"]),
    "subagent_study": dict(repo="cogito233/subagent-study-data", allow=["subagent_study_v56_supplement.tar.zst", "README.md"]),
    # swarm search round 2 (2026-12-05); licences checked on each card / repo
    # MoltBook: 10-30 OpenClaw agents on a Reddit-like board, one gateway log per agent (GPT-5, frontier-mixed, Kimi, GLM, Gemini,
    # base models); Apache-2.0 / MIT; the 2.3 GB "reanalysis" repo re-bundles the others
    "moltbook": dict(fetch=lambda n, s: fetch_multi(n, s), author_search=("Ayushnangia", "moltbook"),
                     skip=["Ayushnangia/moltbook-ayush-reanalysis-20260505"], repos=["agokrani/moltbook-entropy-collapse-canonical-48"]),
    "worldcup_claude": dict(repo="victor/claude-worldcup-2026-wallchart-traces"),  # CC-BY-4.0; Claude Code orchestrator + ~54 workers
    "widesearch_swarm": dict(repo="StevenKaseiyo/widesearch-dsh-swarm-trajectories"),  # MIT; DeepSeek Harness agent teams
    "mast": dict(repo="mcemri/MAST-Data"),  # CC-BY-4.0; 1,642 traces of 7 multi-agent frameworks (AG2, MetaGPT, ChatDev, ...)
    "societysim": dict(repo="polter-dev/societysim-games"),  # CC-BY-4.0; 10-player Werewolf games, mixed models
    "tidyup_tango": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/jwilger/tidyup-tango",
                         paths=[".claude-sessions"]),  # MIT; Claude Code agent teams (Opus 4.6)
    "sealed_swarm": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/killy-netsphere/sealed-swarm-transcripts"),  # CC0
    # ---- tokenizer-only sources (user, 2026-12-06): more openly licensed logs, tokenized for tokenizer / vocabulary pruning decisions,
    # NOT in the training mix (catalog.TOKENIZER_ONLY); smaller ones first. Licences and cards checked 2026-12-06 (no canaries)
    "chatdev": dict(fetch=lambda n, s: fetch_git(n, s), url="https://github.com/OpenBMB/ChatDev", branch="chatdev1.0", paths=["WareHouse"]),  # Apache-2.0
    "swarmworld_repl": dict(repo="apexfusion/swarmworld-replication-data", allow=["studies/**", "metadata/*", "README.md"]),  # Apache-2.0, 0.9 GB
    "swe_smith": dict(repo="SWE-bench/SWE-smith-trajectories"),                                   # MIT, 4.2 GB
    "swarmworld": dict(repo="lamm-mit/swarmworld-data", allow=["studies/**", "README.md"]),      # Apache-2.0, 7.8 GB
    "cybertron2": dict(repo="zachmacsmith/cybertron2-runs", allow=["runs/**/*.json", "runs/**/*.jsonl", "runs/**/*.md", "README.md"]),  # CC-BY-4.0; parquet state snapshots skipped
    "nemotron_swe": dict(repo="nvidia/Nemotron-SFT-SWE-v3"),                                      # CC-BY-4.0 (+ code licences), 11.7 GB
    "nanoswe": dict(repo="nanoswe/nanoswe-trajs-261002"),                                         # MIT, 15.5 GB
    "agenttrove": dict(repo="open-thoughts/AgentTrove"),                                          # Apache-2.0, 19.6 GB
    "mas_sys": dict(repo="MAS-Sys/MAS-Sys-Traces", allow=["raw/**", "README.md"]),               # Apache-2.0, raw traces 8.4 GB of 21
    "toucan": dict(repo="Agent-Ark/Toucan-1.5M"),                                                 # Apache-2.0, 21.8 GB
    "coderforge": dict(repo="togethercomputer/CoderForge-Preview", allow=["trajectories/*", "README.md"]),  # per-row licences, 22.8 GB untokenized
    "agentlogs_rest": dict(repo="risenlab/agentlogs", revision="1.0-20261008",                    # CC-BY-4.0, shards 160-504 (44 GB)
                           allow=["agent_session_logs/part_001[6-9][0-9]_*", "agent_session_logs/part_00[2-4][0-9][0-9]_*",
                                  "agent_session_logs/part_005[0-9][0-9]_*", "README.md", "DATA_LICENSE"]),
    "ultradata_agent": dict(repo="openbmb/UltraData-SFT-Agent-2609"),                             # Apache-2.0, 54 GB
    "open_swe": dict(repo="nvidia/Open-SWE-Traces"),                                              # CC-BY-4.0, 98 GB
}


def forum_runs(spec):
    """Whole-run patterns: sorted run dirs data/<model>/<task>/<arm>/<run>/, every k-th per arm (k from spec['runs'])."""
    from huggingface_hub import HfApi
    runs = sorted({"/".join(f.path.split("/")[:5]) for f in HfApi().list_repo_tree(spec["repo"], repo_type="dataset",
                   recursive=True) if f.path.startswith("data/") and f.path.count("/") >= 5})
    out = []
    for arm, k in spec["runs"].items():
        out += [r + "/" + f for r in [r for r in runs if r.split("/")[3] == arm][::k] for f in spec.get("run_files", ["*"])]
    return out


def every_kth(spec):
    """Deterministic subset: sorted files under spec['prefix'] (manifest excluded), every k-th starting at 0."""
    from huggingface_hub import HfApi
    files = sorted(s.rfilename for s in HfApi().dataset_info(spec["repo"]).siblings
                   if s.rfilename.startswith(spec["prefix"]) and not s.rfilename.endswith("_manifest.jsonl"))
    return files[::spec["every"]]


def fetch_hf(name, spec):
    from huggingface_hub import snapshot_download
    out = RAW / spec.get("dir", name)
    allow = spec.get("allow")
    if "every" in spec:
        allow = allow + every_kth(spec)
    if "runs" in spec:
        allow = allow + forum_runs(spec)
    snapshot_download(spec["repo"], repo_type="dataset", local_dir=out, allow_patterns=allow,
                      ignore_patterns=spec.get("ignore"), max_workers=16, revision=spec.get("revision"))
    return out


def fetch_multi(name, spec):
    """Several Hugging Face dataset repos into raw/<name>/<repo name>/ (MoltBook family)."""
    from huggingface_hub import HfApi, snapshot_download
    repos = list(spec.get("repos", []))
    if "author_search" in spec:
        author, q = spec["author_search"]
        repos += sorted(r.id for r in HfApi().list_datasets(author=author, search=q) if r.id not in spec.get("skip", []))
    for r in repos:
        snapshot_download(r, repo_type="dataset", local_dir=RAW / name / r.replace("/", "__"), max_workers=16)
    return RAW / name


def fetch_git(name, spec):
    """A public GitHub repo (sparse checkout of spec['paths'] when given) into raw/<name>/."""
    out = RAW / name
    if not out.exists():
        cmd = (["git", "clone", "--depth", "1", "--filter=blob:none"] + (["--sparse"] if spec.get("paths") else [])
               + (["--branch", spec["branch"]] if spec.get("branch") else []) + [spec["url"], str(out)])
        subprocess.run(cmd, check=True)
        if spec.get("paths"):
            subprocess.run(["git", "-C", str(out), "sparse-checkout", "set"] + spec["paths"], check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in SOURCES.items():
            print(k, json.dumps({a: b for a, b in v.items() if a != "fetch"}))
        return
    for n in a.names:
        spec = SOURCES[n]
        out = spec["fetch"](n, spec) if "fetch" in spec else fetch_hf(n, spec)
        size = subprocess.run(["du", "-sb", "--exclude=.cache", str(out)], capture_output=True, text=True).stdout.split()[0]
        print(f"{n}: {int(size)/1e9:.2f} GB in {out}", flush=True)


if __name__ == "__main__":
    main()
