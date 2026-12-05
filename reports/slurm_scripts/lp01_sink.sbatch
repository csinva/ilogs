#!/usr/bin/env bash
# Attention-sink ablation (data/benchmarks/sink_ablation.py): one (window, sink) config per job, CPU only. Submit from the repo root:
#   WINDOW=2048 SINK=4 sbatch --job-name=lp01-sink-w2048-s4 reports/slurm_scripts/lp01_sink.sbatch
# the 1 MB cut: SETS=pairlogs_long-1m THREADS=16 sbatch --cpus-per-task=16 ...
#SBATCH --job-name=lp01-sink
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/logpile/reports/slurm_scripts/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/logpile
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE
echo "start $(TZ=America/New_York date) on $(hostname)"
.venv/bin/python data/benchmarks/sink_ablation.py --window ${WINDOW:-8192} --sink ${SINK:-0} --threads ${THREADS:-8} ${SETS:+--sets $SETS} ${FORCE:+--force}
echo "end $(TZ=America/New_York date)"
