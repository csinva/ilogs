#!/usr/bin/env bash
# Shape-invariant CPU forward (logpile/invariant): stock vs patched prefill and decode time for the four models
# (data/benchmarks/invariant_cpu.py), then the bitwise test suite at 1 and 4 threads. One CPU job, 8 cores.
# Submit from the repo root:  sbatch reports/slurm_scripts/lp_invariant_cpu.sbatch
#SBATCH --job-name=lp-invariant-cpu
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/logpile/reports/slurm_scripts/slurm_logs/%x_%j.out
set -euo pipefail
cd /data/chandan.singh/misc/logpile
export HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset HF_HUB_CACHE
echo "start $(TZ=America/New_York date) on $(hostname); cpus $(nproc)"
.venv/bin/python logpile/invariant/build.py
.venv/bin/python data/benchmarks/invariant_cpu.py --threads 8 --out data/benchmarks/results/invariant_cpu.json
.venv/bin/python -m pytest tests/test_invariant.py -q
echo "end $(TZ=America/New_York date)"
