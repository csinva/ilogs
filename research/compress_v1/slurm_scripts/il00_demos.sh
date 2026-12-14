#!/bin/bash
# The demo page (research/compress_v1/demos.html, ilogs_research/demos.py, 2026-12-14): four Gutenberg books, the blog post's
# text and one PairLogs session with gzip / xz / zstd / paq8px -8 / both ilogs models (zip and unzip timed separately), and
# per-token bits of three passages from the integer reference model. One H100, 16 CPUs.
# Usage: slurm_scripts/il00_demos.sh   (then: .venv/bin/python -m ilogs_research.demos page)
cd /data/chandan.singh/misc/ilogs/research/compress_v1
sbatch --parsable -J il00-demos --time 2:00:00 -p P4 --qos=p4_qos --gres=gpu:1 -N1 -n1 -c16 --mem=120G \
  --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41 \
  -o slurm_scripts/slurm_logs/%x_%j.out \
  --wrap "set -x; cd /data/chandan.singh/misc/ilogs/research/compress_v1; nvidia-smi -L; .venv/bin/python -u -m ilogs_research.demos run"
