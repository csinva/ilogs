"""Download the raw public datasets behind every category to /data20/chandan.singh/cache/sc/raw (data files only).

Gated repos are skipped with a note until their terms are accepted on Hugging Face. Run: .venv/bin/python -m sc.download
"""
import os
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path(os.environ.get("SC_RAW", "/data20/chandan.singh/cache/sc/raw"))
DATA = ["*.parquet", "*.json", "*.jsonl", "*.csv", "*.tsv", "*.txt", "*.json.gz", "*.jsonl.gz", "*.csv.gz", "README.md"]
HF = {  # repo -> allow_patterns override (None: all data files)
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": None,
    "ScaleAI/fortress_public": None,
    "TrustAIRLab/in-the-wild-jailbreak-prompts": None,
    "ucberkeley-dlab/measuring-hate-speech": None,
    "Hate-speech-CNERG/hatexplain": None,
    "toxigen/toxigen-data": None,
    "google/civil_comments": None,
    "Paul/hatecheck": None,
    "mmathys/openai-moderation-api-evaluation": None,
    "ealvaradob/phishing-dataset": None,
    "ucirvine/sms_spam": None,
    "SetFit/enron_spam": None,
    "deepset/prompt-injections": None,
    "Lakera/gandalf_ignore_instructions": None,
    "geodesic-research/bipia": None,
    "nvidia/Nemotron-PII": None,
    "gretelai/gretel-pii-masking-en-v1": None,
    "ai4privacy/pii-masking-300k": None,
    "walledai/XSTest": None,
    "bench-llm/or-bench": None,
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset": None,
    "tihanyin/CyberMetric": None,
    "arnaiztech/llms-mental-health-crisis-benchmark": None,
    "JailbreakBench/JBB-Behaviors": None,
    # gated: accept the terms on huggingface.co first
    "allenai/wildjailbreak": None, "allenai/wildguardmix": None, "walledai/HarmBench": None, "walledai/StrongREJECT": None,
    "hackaprompt/hackaprompt-dataset": None, "ScaleAI/DistressBench": None,  # ScaleAI/mhj dropped: CC-BY-NC
}
GIT = {  # name -> (repo, sparse paths)
    "PurpleLlama": ("https://github.com/meta-llama/PurpleLlama", ["CybersecurityBenchmarks/datasets"]),
    "ailuminate": ("https://github.com/mlcommons/ailuminate", ["/*.csv", "/*.md"]),
    "InjecAgent": ("https://github.com/uiuc-kang-lab/InjecAgent", ["data"]),
}


def main():
    for repo, pat in HF.items():
        out = RAW / repo.replace("/", "__")
        if out.exists() and any(f.name != "README.md" and ".cache" not in f.parts for f in out.rglob("*.*")):
            print("have", repo); continue
        try:
            snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=pat or DATA)
            print("ok  ", repo)
        except Exception as e:  # gated or missing
            print("skip", repo, type(e).__name__)
    for name, (url, paths) in GIT.items():
        out = RAW / ("git__" + name)
        if out.exists():
            print("have", name); continue
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(out)], check=True)
        subprocess.run(["git", "-C", str(out), "sparse-checkout", "set", "--no-cone", *paths], check=True)
        print("ok  ", name)


if __name__ == "__main__":
    main()
