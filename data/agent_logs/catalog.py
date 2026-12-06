"""What was found for the agent-log fine-tuning corpus (report 02): metadata of every downloaded source and of the
candidates that were found but not downloaded, from the searches of 2026-12-05 (Hugging Face API sweeps of about 85
keywords, 45 organisations and the 1,064-repo `agent-traces` tag; web and GitHub searches for swarm projects).
Read by ilogs/report_02.py.
"""

HF = "https://huggingface.co/datasets/"

# source -> (kind, repo URL, licence, agents / models, what was taken, note)
# PairLogs was a source until 2026-12-05 and is now excluded (EXCLUDED); its build / download entries stay for reproducibility
SOURCES = {
    "swe_chat": ("real coding sessions", HF + "SALT-NLP/SWE-chat", "ODC-By (gated); sessions kept only from permissively licensed repositories", "Claude Code, Codex, Gemini CLI, OpenCode, others",
                 "all 17,902 native transcripts (transcripts/, transcripts1/, subagent)", "real developers; benchmark sessions of report 01 excluded"),
    "agentlogs": ("real cloud-agent sessions", HF + "risenlab/agentlogs", "CC-BY-4.0", "GitHub Copilot cloud agent (44 models), Claude, Codex",
                  "first 160 of 505 log shards (18.6 of 63 GB)", "raw API event stream; GitHub logins present"),
    "dataclaw_pom": ("real coding sessions", HF + "peteromallet/my-dataclaw-data", "MIT", "Claude Code, Codex (one developer)",
                     "per-day files (merged copy skipped)", "about 1.4 MB per session"),
    "dataclaw_woc": ("real coding sessions", HF + "woctordho/dataclaw", "MIT", "Claude Code", "all", ""),
    "trace_commons": ("real coding sessions", HF + "trace-commons/agent-traces", "CC-BY-4.0", "Claude Code, Codex, pi, Cursor, OpenCode",
                      "all", "unmodified CLI session files"),
    "pi_sessions": ("real coding sessions", HF + "MaxDevv/real-pi-coding-agent-traces-sessions", "per upstream dataset (MIT / CC-BY kept; 'other' dropped)", "pi coding agent", "565 of 1,291 sessions (upstreams under MIT or CC-BY)", "compilation of 21 upstream datasets"),
    "posttrainbench": ("long benchmark runs", HF + "aisa-group/PostTrainBench-Trajectories", "Apache-2.0",
                       "Claude Code (Opus 4.6-Fable 5), Codex, Gemini CLI, GLM", "solve_out.txt of all 2,409 runs (10 h tasks)",
                       "CLI stdout; longest single logs (median 1.7 MB)"),
    "forum_swarm": ("swarm", HF + "junlinw/autoresearch-solo-vs-forum", "CC-BY-4.0",
                    "2-100 agents on a shared forum; Claude Code CLI (Qwen3.8-27B, DeepSeek-V4.1-Flash, GLM-5.2), Codex (GPT-5.6-sol)",
                    "all runs: forum, planner + 9 workers, 120 h chains and solo (transcripts, forum posts, orchestrator messages)", "full set downloaded after approval (44.5 GB gz)"),
    "pybot_swarm": ("swarm", HF + "HuggingFaceSwarms/pybot-traces", "Apache-2.0", "1,000 DeepSeek-V4.1-Flash agents",
                    "all 1,000 agent files (32.7 GB)", "one 30-90 MB trace per agent"),
    "charter_societies": ("swarm", HF + "zachmacsmith/charter-runs", "CC-BY-4.0", "3-29 Claude agents (Haiku/Sonnet/Opus 4.5-5.5)",
                          "all raw run tarballs (per-agent transcript.md, calls.jsonl, messages.md)", "societies that trade and write laws"),
    "rh_swarm": ("swarm", HF + "BurnyCoder/agent-swarm-reward-hacking-epidemiology", "CC-BY-4.0", "local LLM swarm on a shared board",
                 "raw LLM call logs, stdout logs, boards and rounds", "content is mostly reward hacking"),
    "subagent_study": ("swarm", HF + "cogito233/subagent-study-data", "CC-BY-4.0", "parallel subagents (GPT-5.6-6.1 Sol, Claude Code Opus 5.5)",
                       "v56 supplement archive (235 runs)", ""),
    "openresearcher": ("deep research", HF + "OpenResearcher/OpenResearcher-Dataset", "MIT", "gpt-oss-120b teacher", "all 97,630 rows",
                       "search / open / find tool outputs (72% of chars)"),
    "bcp_search": ("deep research", HF + "liuqi6777/bcp_search_agent_trajectory", "Apache-2.0",
                   "gpt-oss-120b, Tongyi-DR, Qwen3.5-35B, DeepSeek V4 Pro, Kimi K2.6, GLM 5.1", "all (6 agents x 830 questions)",
                   "about 450K chars per trajectory"),
    "hermes_traces": ("tool use", HF + "lambda/hermes-agent-reasoning-traces", "Apache-2.0", "Kimi-K2.5, GLM-5.1 (Hermes agent)", "all", "real execution"),
    "nemotron_search": ("deep research", HF + "nvidia/Nemotron-SFT-Agentic-v2", "CC-BY-4.0", "DeepSeek-V3.2, GLM-4.6", "data/search.jsonl only",
                        "other subsets have simulated tool outputs"),
    "ccbench": ("coding benchmark", HF + "zai-org/CC-Bench-trajectories", "MIT", "GLM and others in the Claude Code harness", "all", ""),
    "swe_rebench_lb": ("coding benchmark", HF + "nebius/SWE-rebench-leaderboard-trajectories", "CC-BY-4.0",
                       "30 models, 52 configs incl. Claude Code and Codex CLIs", "all", "most diverse harness formats"),
    "longtail_swe": ("coding benchmark", HF + "nebius/Longtail-SWE-trajectories", "CC-BY-4.0", "11 frontier models", "all", "250-560 KB each"),
    "tidyup_tango": ("swarm", "https://github.com/jwilger/tidyup-tango", "MIT", "Claude Code agent teams (Opus 4.6), named persona teammates",
                     "all .claude-sessions/ session files (lead, teammates, subagents)", "one developer's repository; secrets filtered as for all sources"),
    "worldcup_claude": ("swarm", HF + "victor/claude-worldcup-2026-wallchart-traces", "CC-BY-4.0", "Claude Code: Fable 5 orchestrator, ~54 Sonnet 4.6 workers",
                        "all session and subagent files", "small"),
    "moltbook": ("swarm", HF + "Ayushnangia", "Apache-2.0 / MIT", "10-30 OpenClaw agents per run: GPT-5, frontier mix (Opus / Sonnet 4.6, GPT-5, Gemini 3), Kimi K2.5, GLM-5, Gemini Flash Lite, base models",
                 "all MoltBook experiment repos of the author (29) and agokrani's canonical-48, except the 2.3 GB re-bundle", "one gateway log per agent; Reddit-like board"),
    "widesearch_swarm": ("swarm", HF + "StevenKaseiyo/widesearch-dsh-swarm-trajectories", "MIT", "DeepSeek-V4.1-Flash lead + teammates (DeepSeek Harness agent teams)",
                         "session and response logs of 10 tasks (workspaces skipped)", ""),
    "sealed_swarm": ("swarm", "https://github.com/killy-netsphere/sealed-swarm-transcripts", "CC0-1.0", "up to 16 agents per world: DeepSeek-V4.1-Flash, Qwen3.8 / 3.6, Laguna",
                     "all per-agent transcripts of 11 worlds (_superseded/ skipped)", "custom harness with look / board / submit tools"),
    "mast": ("multi-agent", HF + "mcemri/MAST-Data", "CC-BY-4.0", "AG2, MetaGPT, ChatDev, Magentic-One, AppWorld, HyperAgent, OpenManus with GPT-4o, Claude 3.x, Qwen",
             "all 1,642 traces", "older models; failure-annotated"),
    "societysim": ("multi-agent", HF + "polter-dev/societysim-games", "CC-BY-4.0", "10-player Werewolf: gpt-5-mini / nano, Gemini Flash, DeepSeek-V3.1, Qwen3-235B, Llama 4, gpt-oss",
                   "event logs of all 100 games (private reasoning and public actions)", "game engine, no tool protocol"),
    # round 3 (search of 2026-12-05 evening)
    "terminal_trials": ("long benchmark runs", HF + "VettoAI/terminal-tasks-open-trials", "Apache-2.0", "Claude Code (Fable 5.2, Opus / Sonnet / Haiku 5.5), Codex CLI (GPT-6.x), Antigravity (Gemini 4), Terminus-2, mini-swe-agent",
                        "trajectory.json of all 1,559 trials (terminal recordings skipped)", "frontier models on terminal tasks"),
    "oneshot3d": ("long benchmark runs", HF + "cfahlgren1/oneshot-3d-bench-traces", "CC-BY-4.0", "Claude Code, Codex, pi (Kimi K3.1, DeepSeek V4.1, MiniMax)",
                  "all 28 native sessions", "Blender modelling; 15-80 MB per session"),
    "termgrade": ("long benchmark runs", HF + "ai-and/termgrade-trajectories", "Apache-2.0", "Terminus-2 with DeepSeek-V4-Pro, GLM, Kimi, Qwen, Gemma",
                  "messages tables of the 6 main models", "terminal tasks with a 12 h cap"),
    "agent_collusion": ("multi-agent", HF + "SALT-NLP/agent-collusion", "MIT", "Gemini 3.x Flash, Claude Opus / Sonnet 4.6, GPT-5.6, DeepSeek V4, Qwen 3.6 / 3.8",
                        "every 3rd of 2,650 trace files (884)", "2 agents with tools over long horizons"),
    "wildclaw_roller": ("benchmark runs", HF + "Valen-Team/Roller-WildClawBench-Trajectories", "MIT", "OpenClaw, Codex, Claude Code, OpenCode, DeepSeek harness (4 open models)",
                        "every 4th of 1,680 traces (420)", "60 real-world agent tasks, many not coding"),
    "wildclaw": ("benchmark runs", HF + "internlm/WildClawBench-Trajectories", "MIT", "OpenClaw with 12 models (Claude Fable 5, Opus 4.8, GLM-5.2, others)", "all 720 traces", ""),
    "kernelbench_hard": ("benchmark runs", HF + "Infatoshi/kernelbench-hard-traces", "MIT", "Claude Code (Opus 4.8), Codex (GPT-5.5), OpenCode (open models)", "all", "GPU kernel writing"),
    "kernelbench_mega": ("benchmark runs", HF + "Infatoshi/kernelbench-mega-traces", "MIT", "as kernelbench_hard", "all", ""),
    "agent_waste": ("tool use", HF + "huiminz3/How_Do_AI_Agents_Waste_Your_Money", "CC-BY-4.0", "Kimi-K3 in 7 harnesses (opencode, kimicli, openclaw, hermes, openhands, mini-swe), Claude Fable 5.1, GPT-6",
                    "all 5,763 trajectories", "tau2, MCP-Atlas, claw-eval, SWE-bench"),
    "swebl_traces": ("benchmark runs", HF + "melissapan/swe-bench-lite-agent-traces-v14", "CC-BY-4.0", "Claude Code, Codex, pi (7 models)", "all 1,908 trace.jsonl", "native stream-json"),
    "dataclaw_zw": ("real coding sessions", HF + "zhiyaowang/dataclaw-zhiyaowang", "MIT", "Codex (GPT-5.4 / 5.5), Claude Code (Opus 4.6 / 4.7), Cursor, OpenCode", "all", "one developer, some Chinese text"),
    "hcompany_cu": ("computer use", HF + "Hcompany/trajectories", "Apache-2.0", "Holo4 27B / 35B", "all 7,366 task JSONs (screenshots skipped)", "short text per step"),
    "codex_desktop": ("real coding sessions", HF + "israellaguan/codex-tool-use-trajectories", "MIT", "Codex Desktop (Windows)", "all 437 sessions", ""),
    "pi_glm_rebench": ("benchmark runs", HF + "whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces", "CC-BY-4.0", "pi harness, GLM-5.1", "all 3,889 rows", "successful SWE-rebench V2 runs"),
}

# general text (not agent logs), mixed into training at about 20% of tokens so the coder keeps its general text model
# (user, 2026-12-05); not counted in the agent-log tables. No Wikipedia (enwik8 is a report 01 test set).
GENERAL = {
    "fineweb_edu": ("general text", HF + "HuggingFaceFW/fineweb-edu", "ODC-By-1.0", "web pages with educational score >= 3 (Llama-3-70B annotator)",
                    "4 of 14 shards of sample/10BT (8.6 GB)", "Wikipedia and mirror URLs dropped in build.py; strict eval overlap filter"),
}

# tokenizer-only sources (user, 2026-12-06): openly licensed logs downloaded and tokenized for tokenizer / vocabulary pruning
# decisions, NOT part of the training mix (train.py, prepare.py and prune_scan.py read only SOURCES and GENERAL). Smallest first.
# source -> (kind, repo URL, licence, agents / models, what was taken, note)
TOKENIZER_ONLY = {
    "chatdev": ("multi-agent software company", "https://github.com/OpenBMB/ChatDev/tree/chatdev1.0/WareHouse", "Apache-2.0", "ChatDev roles, GPT-3.5 / 4", "all WareHouse run logs", "one .log per project"),
    "swarmworld_repl": ("agent society simulation", HF + "apexfusion/swarmworld-replication-data", "Apache-2.0", "open models in SwarmWorld", "studies/", "replication of swarmworld"),
    "swe_smith": ("benchmark runs", HF + "SWE-bench/SWE-smith-trajectories", "MIT", "SWE-agent, Claude 3.7 and others", "all", "SWE-smith task rollouts"),
    "swarmworld": ("agent society simulation", HF + "lamm-mit/swarmworld-data", "Apache-2.0", "50-200 agents, open models", "studies/", "templated JSON decisions"),
    "cybertron2": ("agent society simulation", HF + "zachmacsmith/cybertron2-runs", "CC-BY-4.0", "LLM agents in a strategy world", "JSON / JSONL logs (parquet state snapshots skipped)", "mostly state, little text"),
    "nemotron_swe": ("synthetic SWE trajectories", HF + "nvidia/Nemotron-SFT-SWE-v3", "CC-BY-4.0 (code under its own permissive licences)", "OpenHands / SWE-agent style, open models", "all", ""),
    "nanoswe": ("benchmark runs", HF + "nanoswe/nanoswe-trajs-261002", "MIT", "nanoswe harness", "all", ""),
    "agenttrove": ("terminal agents", HF + "open-thoughts/AgentTrove", "Apache-2.0", "terminal agents, several models", "all", "30-37 KB each"),
    "mas_sys": ("multi-agent serving traces", HF + "MAS-Sys/MAS-Sys-Traces", "Apache-2.0", "multi-agent frameworks", "raw/ (8.4 of 21 GB)", ""),
    "toucan": ("MCP tool use", HF + "Agent-Ark/Toucan-1.5M", "Apache-2.0", "Kimi-K2, Qwen3, gpt-oss", "all", "short MCP tool-use chats"),
    "coderforge": ("benchmark runs", HF + "togethercomputer/CoderForge-Preview", "per-row: all rows MIT, BSD, Apache-2.0, ISC, PSF, HPND or CC0", "OpenHands", "trajectories/ (untokenized copy)", ""),
    "agentlogs_rest": ("real cloud-agent sessions", HF + "risenlab/agentlogs", "CC-BY-4.0", "GitHub Copilot cloud agent, Claude, Codex", "log shards 160-504", "rest of the training source agentlogs"),
    "ultradata_agent": ("agent SFT data", HF + "openbmb/UltraData-SFT-Agent-2609", "Apache-2.0", "mixed", "all", ""),
    "open_swe": ("synthetic SWE trajectories", HF + "nvidia/Open-SWE-Traces", "CC-BY-4.0", "5 harness formats", "all", ""),
}

# found but not downloaded: (name, URL, size, licence, reason)
CANDIDATES = [
    ("MAS-Sys/MAS-Sys-Traces", HF + "MAS-Sys/MAS-Sys-Traces", "21 GB", "Apache-2.0", "multi-agent serving traces; models not confirmed, check a sample first"),
    ("SwarmWorld replications (apexfusion, MattiAstedrone)", HF + "apexfusion/swarmworld-replication-data", "2 GB", "Apache-2.0", "50-agent societies of open models in a simulation engine, no tool protocol"),
    ("OpenBMB/ChatDev WareHouse logs", "https://github.com/OpenBMB/ChatDev/tree/chatdev1.0/WareHouse", "small", "Apache-2.0", "GPT-3.5 / 4 era multi-role logs"),
    ("risenlab/agentlogs (other 345 shards)", HF + "risenlab/agentlogs", "44 GB", "CC-BY-4.0", "100 GB download budget; first to add"),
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
    ("zanwenfu/PairLogs (downloaded, then removed from training)", "a report 01 benchmark source (PairLogs samples, PairLogsLong): removed whole so no PairLogs text reaches training or validation"),
    ("Exgentic/traces-v2 (downloaded, then removed)", "no licence stated, so no right to use it commercially; also observability spans rather than raw transcripts"),
    ("burtenshaw/swarmeval-results (downloaded, then removed)", "not agent traces: debate answers and messages between agents, no tools or environment"),
    ("copyleft or non-commercial sessions of pairlogs, swe_chat and pi_sessions (removed)", "GPL / AGPL / LGPL / MPL / CC-BY-SA, PolyForm-Noncommercial, Elastic, FSL, custom or missing licences, and pi upstreams with licence 'other' (data/agent_logs/licenses.py)"),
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
    ("HuggingFaceSwarms pybot", "full traces of 1,000 agents (taken, all)"),
    ("Autoresearch forum swarms (junlinw)", "full Claude Code / Codex transcripts of up to 100 agents per run (taken, all runs)"),
    ("Claude Code agent teams (jwilger/tidyup-tango)", "one developer's repository with every session of Claude Code agent teams committed (Opus 4.6; taken)"),
    ("MoltBook / OpenClaw societies (Ayushnangia)", "30 experiment repos of 10-30 OpenClaw agents on a Reddit-like board, one gateway log per agent (taken)"),
    ("Claude Code workflow (victor/claude-worldcup)", "orchestrator and ~54 worker transcripts of one Claude Code workflow (taken)"),
    ("DeepSeek Harness agent teams (widesearch)", "lead and teammate session logs of 10 wide-search tasks (taken)"),
    ("Sealed swarm (killy-netsphere)", "7,200 unedited per-agent transcripts of 68 runs in 11 worlds, CC0 (taken)"),
    ("zenml/mantiq-swarm-traces", "18 GPT-6 Luna agents building a Lisp interpreter, full recordings, but a canary GUID asks to stay out of training"),
    ("Apart Swarm Alignment sprint, rmems swarms", "logs published, but the cards ask not to train on them"),
    ("semianalysis cc-traces with subagents", "Claude Code with Opus 4.8 subagents, but only token counts and block hashes, no text"),
]
