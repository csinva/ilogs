"""Shared data for report 01 Sec. 1 (Tables 1-2, Fig. 1): the CPU timing job (data/benchmarks/results/timing.json, every method
on the nine 8 KB inputs, one job) plus Qwen3-0.6B on one GPU from the vLLM run (results/vllm_zip/qwen3-0.6b_seg8192.json,
set 8k: the same inputs), merged per file as method GPU."""
import json
from pathlib import Path

RES = Path("data/benchmarks/results")
T = json.loads((RES / "timing.json").read_text())
Z = json.loads((RES / "vllm_zip/qwen3-0.6b_seg8192.json").read_text())
CLASSICAL = ["gzip -9", "xz -9e", "brotli -q11", "PPMd o32", "zstd -19 + dict", "paq8px -8L", "paq8px -8LT"]
CPU = ["GPT-2", "GPT-2 + match", "SmolLM2-135M", "SmolLM2-135M + match", "Qwen3-0.6B"]
GPU = "Qwen3-0.6B, GPU"
LOGPILE = CPU + [GPU]
GROUPS = [("Loghub logs", ["Apache_2k.log", "HDFS_2k.log", "Linux_2k.log", "OpenSSH_2k.log"]),
          ("prose", ["gptzip_README.md"]),
          ('<a href="https://huggingface.co/datasets/SALT-NLP/SWE-chat">SWE-chat</a> sessions',
           ["swe_chat_claude_code.jsonl", "swe_chat_opencode.jsonl"]),
          ('<a href="https://huggingface.co/datasets/zanwenfu/PairLogs">PairLogs</a> sessions',
           ["pairlogs_dataclaw.jsonl", "pairlogs_entire.jsonl"])]
SHORT = {"Apache_2k.log": "Apache", "HDFS_2k.log": "HDFS", "Linux_2k.log": "Linux", "OpenSSH_2k.log": "OpenSSH",
         "gptzip_README.md": "README", "swe_chat_claude_code.jsonl": "Claude Code", "swe_chat_opencode.jsonl": "OpenCode",
         "pairlogs_dataclaw.jsonl": "DataClaw", "pairlogs_entire.jsonl": "Entire"}
GROUP_SHORT = ["Loghub", "README", "SWE-chat", "PairLogs"]


def rows():
    """{file: row} with every method's {bytes, zip_s, unzip_s, roundtrip}; GPU merged from the vLLM run."""
    gpu = {r["file"]: r for r in Z["sets"]["8k"]["files"]}
    out = {}
    for r in T["rows"]:
        r = dict(r)
        g = gpu.get(r["file"])
        if g and "error" not in g:
            r[GPU] = dict(bytes=g["zipped"], zip_s=g["zip_s"], unzip_s=g["unzip_s"], roundtrip=g["roundtrip"])
        out[r["file"]] = r
    return out


def files():
    return [f for _, fs in GROUPS for f in fs]
