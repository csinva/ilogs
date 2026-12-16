#!/bin/bash
#SBATCH --job-name=ilal01-speed
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Throughput of Luxical-Two vs Aug-Linear on the 46,743 FineWeb-Edu test documents, all in one job on one machine.
# CPU methods are pinned to 12 cores (taskset), as in the Luxical 2.0 paper's 12-core setting.
# Submit from research/aug-linear:  sbatch scripts/ilal01_speed.sbatch
cd ~/misc/ilogs/research/aug-linear
CORES=$(taskset -pc $$ | awk -F': ' '{print $2}'); echo "allowed cores: $CORES"; lscpu | grep "Model name"
C12=$(python3 -c "import os;c=sorted(os.sched_getaffinity(0));print(','.join(map(str,c[:12])))"); C1=${C12%%,*}
T12="RAYON_NUM_THREADS=12 NUMBA_NUM_THREADS=12 OMP_NUM_THREADS=12"; T1="RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1"
run() { echo "== $*"; env "$@" 2>&1 | grep -E '^\{|Error|Traceback' | cut -c1-400; }
run $T12 CUDA_VISIBLE_DEVICES= taskset -c $C12 .venv/bin/python -m al.speed luxical --threads 12
run $T1 CUDA_VISIBLE_DEVICES= taskset -c $C1 .venv/bin/python -m al.speed luxical --threads 1 --n 10000
run $T1 CUDA_VISIBLE_DEVICES= taskset -c $C12 .venv/bin/python -m al.speed v2 --threads 12 --width 1
run $T1 CUDA_VISIBLE_DEVICES= taskset -c $C12 .venv/bin/python -m al.speed v2 --threads 12 --width 1024
run $T1 CUDA_VISIBLE_DEVICES= taskset -c $C1 .venv/bin/python -m al.speed v2 --threads 1 --width 1 --n 10000
for m in voyage-4-nano qwen3-emb-0.6b; do
  run taskset -c $C12 .venv/bin/python -m al.speed v1 --model $m --workers 12
  run taskset -c $C12 .venv/bin/python -m al.speed v1 --model $m --workers 12 --cache
done
# main model of report 01 (Table 5 row 7): Qwen3-Embedding-4B; speed does not depend on its fine-tuning
run taskset -c $C12 .venv/bin/python -m al.speed v1 --model qwen3-emb-4b --workers 12 --cache
