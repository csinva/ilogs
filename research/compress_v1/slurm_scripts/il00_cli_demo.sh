#!/bin/bash
#SBATCH -J il00-cli-demo
#SBATCH -p P4
#SBATCH --qos=p4_qos
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-5,voyage-gpu-6,voyage-gpu-8,voyage-gpu-11,voyage-gpu-34,voyage-gpu-41
#SBATCH -o slurm_scripts/slurm_logs/%x_%j.out
# The command-line demo session (ilogs_research.cli_demo record): real commands on one GPU, outputs and wall times to JSON.
cd /data/chandan.singh/misc/ilogs/research/compress_v1
export TMPDIR=/scratch/$USER/il00_cli_demo; mkdir -p $TMPDIR
.venv/bin/python -u -m ilogs_research.cli_demo record
