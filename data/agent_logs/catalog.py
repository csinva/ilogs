"""What was found for the agent-log fine-tuning corpus (report 03): metadata of every downloaded source and of the
candidates that were found but not downloaded, from the searches of 2026-12-05 (Hugging Face API sweeps of about 85
keywords, 45 organisations and the 1,064-repo `agent-traces` tag; web and GitHub searches for swarm projects).
Read by logpile/report_03.py.
"""

HF = "https://huggingface.co/datasets/"

# source -> (kind, repo URL, licence, agents / models, what was taken, note)
SOURCES = {
    "swe_chat": ("real coding sessions", HF + "SALT-NLP/SWE-chat", "ODC-By (gated)", "Claude Code, Codex, Gemini CLI, OpenCode, others",
                 "all 17,902 native transcripts (transcripts/, transcripts1/, subagent)", "real developers; benchmark sessions of report 01 excluded"),
    "pairlogs": ("real coding sessions", HF + "zanwenfu/PairLogs", "per source (CC BY 4.0 layout, MIT, repo licences; gated)",
                 "OpenHands, Claude Code, Codex, Cursor, Aider, others", "all tier-A conversations/, Aider included",
                 "stored-chat JSONL of data/pairlogs/convert.py; benchmark sessions excluded"),
    "agentlogs": ("real cloud-agent sessions", HF + "risenlab/agentlogs", "CC-BY-4.0", "GitHub Copilot cloud agent (44 models), Claude, Codex",
                  "first 160 of 505 log shards (18.6 of 63 GB)", "raw API event stream; GitHub logins present"),
    "dataclaw_pom": ("real coding sessions", HF + "peteromallet/my-dataclaw-data", "MIT", "Claude Code, Codex (one developer)",
                     "per-day files (merged copy skipped)", "about 1.4 MB per session"),
    "dataclaw_woc": ("real coding sessions", HF + "woctordho/dataclaw", "MIT", "Claude Code", "all", ""),
    "trace_commons": ("real coding sessions", HF + "trace-commons/agent-traces", "CC-BY-4.0", "Claude Code, Codex, pi, Cursor, OpenCode",
                      "all", "unmodified CLI session files"),
    "pi_sessions": ("real coding sessions", HF + "MaxDevv/real-pi-coding-agent-traces-sessions", "other", "pi coding agent", "all", "licence 'other'"),
    "posttrainbench": ("long benchmark runs", HF + "aisa-group/PostTrainBench-Trajectories", "Apache-2.0",
                       "Claude Code (Opus 4.6-Fable 5), Codex, Gemini CLI, GLM", "solve_out.txt of all 2,409 runs (10 h tasks)",
                       "CLI stdout; longest single logs (median 1.7 MB)"),
    "forum_swarm": ("swarm", HF + "junlinw/autoresearch-solo-vs-forum", "CC-BY-4.0",
                    "2-100 agents on a shared forum; Claude Code CLI (Qwen3.8-27B, DeepSeek-V4.1-Flash, GLM-5.2), Codex (GPT-5.6-sol)",
                    "every 10th forum run, all planner + 9 worker runs, all 120 h chains (whole runs)", "full set 42.7 GB gz needs approval"),
    "pybot_swarm": ("swarm", HF + "HuggingFaceSwarms/pybot-traces", "Apache-2.0", "1,000 DeepSeek-V4.1-Flash agents",
                    "every 5th agent file (200 of 1,000; 6.6 of 33.5 GB)", "one 30-90 MB trace per agent"),
    "charter_societies": ("swarm", HF + "zachmacsmith/charter-runs", "CC-BY-4.0", "3-29 Claude agents (Haiku/Sonnet/Opus 4.5-5.5)",
                          "all raw run tarballs (per-agent transcript.md, calls.jsonl, messages.md)", "societies that trade and write laws"),
    "rh_swarm": ("swarm", HF + "BurnyCoder/agent-swarm-reward-hacking-epidemiology", "CC-BY-4.0", "local LLM swarm on a shared board",
                 "raw LLM call logs, stdout logs, boards and rounds", "content is mostly reward hacking"),
    "subagent_study": ("swarm", HF + "cogito233/subagent-study-data", "CC-BY-4.0", "parallel subagents (GPT-5.6-6.1 Sol, Claude Code Opus 5.5)",
                       "v56 supplement archive (235 runs)", ""),
    "swarmeval": ("multi-agent", HF + "burtenshaw/swarmeval-results", "MIT", "2-16 open-model agents (debate, AgentsNet up to 100)",
                  "all episodes.jsonl", "debate text, few tools"),
    "openresearcher": ("deep research", HF + "OpenResearcher/OpenResearcher-Dataset", "MIT", "gpt-oss-120b teacher", "all 97,630 rows",
                       "search / open / find tool outputs (72% of chars)"),
    "bcp_search": ("deep research", HF + "liuqi6777/bcp_search_agent_trajectory", "Apache-2.0",
                   "gpt-oss-120b, Tongyi-DR, Qwen3.5-35B, DeepSeek V4 Pro, Kimi K2.6, GLM 5.1", "all (6 agents x 830 questions)",
                   "about 450K chars per trajectory"),
    "hermes_traces": ("tool use", HF + "lambda/hermes-agent-reasoning-traces", "Apache-2.0", "Kimi-K2.5, GLM-5.1 (Hermes agent)", "all", "real execution"),
    "nemotron_search": ("deep research", HF + "nvidia/Nemotron-SFT-Agentic-v2", "CC-BY-4.0", "DeepSeek-V3.2, GLM-4.6", "data/search.jsonl only",
                        "other subsets have simulated tool outputs"),
    "exgentic_otel": ("observability spans", HF + "Exgentic/traces-v2", "none stated", "GPT-5.2, Gemini-3-Pro, Opus 4.5, Kimi-K2.5, DeepSeek-V3.2",
                      "all", "OpenTelemetry GenAI spans; every span repeats the input history"),
    "ccbench": ("coding benchmark", HF + "zai-org/CC-Bench-trajectories", "MIT", "GLM and others in the Claude Code harness", "all", ""),
    "swe_rebench_lb": ("coding benchmark", HF + "nebius/SWE-rebench-leaderboard-trajectories", "CC-BY-4.0",
                       "30 models, 52 configs incl. Claude Code and Codex CLIs", "all", "most diverse harness formats"),
    "longtail_swe": ("coding benchmark", HF + "nebius/Longtail-SWE-trajectories", "CC-BY-4.0", "11 frontier models", "all", "250-560 KB each"),
}

# found but not downloaded: (name, URL, size, licence, reason)
CANDIDATES = [
    ("risenlab/agentlogs (other 345 shards)", HF + "risenlab/agentlogs", "44 GB", "CC-BY-4.0", "100 GB download budget; first to add"),
    ("autoresearch-solo-vs-forum (rest)", HF + "junlinw/autoresearch-solo-vs-forum", "37 GB gz", "CC-BY-4.0", "budget; 90% of forum runs and all solo runs left"),
    ("pybot-traces (other 800 agents)", HF + "HuggingFaceSwarms/pybot-traces", "27 GB", "Apache-2.0", "budget"),
    ("nvidia/Open-SWE-Traces", HF + "nvidia/Open-SWE-Traces", "98 GB", "CC-BY-4.0", "budget; synthetic benchmark rollouts, 5 harness formats"),
    ("togethercomputer/CoderForge-Preview", HF + "togethercomputer/CoderForge-Preview", "73 GB", "per-row permissive", "budget; OpenHands only"),
    ("nanoswe/nanoswe-trajs-261002", HF + "nanoswe/nanoswe-trajs-261002", "15.5 GB", "MIT", "budget"),
    ("open-thoughts/AgentTrove", HF + "open-thoughts/AgentTrove", "19.6 GB", "Apache-2.0", "budget; terminal agents, 30-37 KB each"),
    ("openbmb/UltraData-SFT-Agent-2609", HF + "openbmb/UltraData-SFT-Agent-2609", "54 GB", "Apache-2.0", "budget"),
    ("nvidia/Nemotron-SFT-SWE-v3 and SWE-Zero / SWE-Hero", HF + "nvidia/Nemotron-SFT-SWE-v3", "38 GB", "CC-BY-4.0", "budget"),
    ("SWE-bench/SWE-smith-trajectories", HF + "SWE-bench/SWE-smith-trajectories", "4.2 GB", "MIT", "budget"),
    ("lamm-mit/swarmworld-data", HF + "lamm-mit/swarmworld-data", "8.4 GB", "Apache-2.0", "swarm of 50-200 agents; templated JSON decisions"),
    ("zachmacsmith/cybertron2-runs", HF + "zachmacsmith/cybertron2-runs", "10.3 GB", "CC-BY-4.0", "mostly state snapshots, little text"),
    ("Among-us-X/AmongUs-X", HF + "Among-us-X/AmongUs-X", "18.6 GB", "CC-BY-4.0", "card asks not to train deception-capable agents"),
    ("sohampadianeu/who-rises-in-the-colony-runs", HF + "sohampadianeu/who-rises-in-the-colony-runs", "0.73 GB", "none", "no licence"),
    ("connacher-silicoase/MEAD-swarm-hackathon", HF + "connacher-silicoase/MEAD-swarm-hackathon", "0.63 GB", "CC-BY-NC-4.0", "non-commercial"),
    ("ZhuofengLi/MiroVerse-v0.1", HF + "ZhuofengLi/MiroVerse-v0.1", "4 GB", "CC-BY-NC-4.0", "non-commercial"),
    ("aidigestorg/ai-village", HF + "aidigestorg/ai-village", "about 25 GB of text (339 GB total)", "custom terms",
     "the only long-running frontier swarm with full LLM-call logs; terms forbid training without written permission"),
    ("Agent-Ark/Toucan-1.5M", HF + "Agent-Ark/Toucan-1.5M", "21.8 GB", "Apache-2.0", "short MCP tool-use chats"),
    ("PEARLS-Lab/TALES-Trajectories", HF + "PEARLS-Lab/TALES-Trajectories", "4.3 GB", "none", "no licence; text-game logs"),
    ("balrog-ai/experiments", "https://github.com/balrog-ai/experiments", "1.3 GB", "none", "no licence; game logs"),
    ("SWE-bench submissions bucket (s3://swe-bench-submissions)", "https://github.com/SWE-bench/experiments", "129 GB, ~140k runs",
     "none (per submitter)", "no licence; SWE-agent .traj files repeat the history at every step (10-50x redundant)"),
    ("Epoch AI Inspect logs, SWE-bench Verified", "https://epoch.ai/data/benchmark_data.zip", "69 GB, 34 runs", "CC-BY",
     "budget; median 53K chars per sample; overlaps naderalfares/epoch_ai_swebench_verified"),
    ("HAL traces (agent-evals/hal_traces)", HF + "agent-evals/hal_traces", "113 GB (17.8 GB SWE-bench)", "none",
     "encrypted against contamination; decrypted copies must not be redistributed"),
    ("Claude Code / Codex transcripts committed to GitHub", "https://github.com/search?q=parentUuid+extension%3Ajsonl&type=code",
     "87K Claude Code + 19K Codex files", "per repo, often none", "scattered, mixed licences, secrets risk"),
    ("harborframework/terminal-bench-2-leaderboard", HF + "harborframework/terminal-bench-2-leaderboard", "40 GB", "Apache-2.0",
     "budget; benchmark canaries in task files"),
]

# never use: the authors ask to keep them out of training corpora (canary strings) or the material is unlawful
EXCLUDED = [
    ("zenml/mantiq-swarm-traces", "18 agents building a Lisp interpreter; canary GUID"),
    ("SakanaAI/coffeebench-trajectories", "multi-agent economy; canary GUID"),
    ("s7d11/swarm-kveritas-logs", "canary string in the card; card says private"),
    ("melissapan/harnesstax", "authors ask that it never be used in a training corpus"),
    ("METR / OpenAI-Hugging Face incident transcripts", "canary GUID; transcripts not released"),
    ("metr-evals/malt-public, malt-transcripts-public", "METR task transcripts; METR task data carries training canaries (not downloaded)"),
    ("GTA VI port swarms (Project Leonida forks)", "built on a leaked build, DMCA'd; no agent logs published"),
]

# swarm projects the user asked about, and what is public (searched 2026-12-05)
SWARM_PROJECTS = [
    ("P vs NP swarm (pequalnp.com, brilliant-hq/pequalnp-proofs)", "Lean proofs (2.6 GB, 89,751 commits, 191,637 PRs with one-line bodies) and a live agent roster; agents run on contributors' machines, so no transcripts"),
    ("GTA VI port swarms (Project Leonida, portwatch-vi.xyz)", "recompilation code from a leaked build, taken down by DMCA; forks hold only AGENTS.md; no logs"),
    ("Anthropic C compiler (claudes-c-compiler)", "code and task-lock files, CC0; the harness's agent_logs/ were not committed"),
    ("Cursor FastRender / self-driving codebases", "code and agent-written notes; logs (about 10M tool calls) stayed internal"),
    ("AI Village", "full LLM-call logs on Hugging Face (aidigestorg/ai-village), but training needs written permission"),
    ("HuggingFaceSwarms pybot", "full traces of 1,000 agents (taken, 20% subset)"),
    ("Autoresearch forum swarms (junlinw)", "full Claude Code / Codex transcripts of up to 100 agents per run (taken, about 10% of forum runs)"),
]
