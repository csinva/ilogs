#!/bin/bash
#SBATCH --job-name=ilal01-speed
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=01:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-13,voyage-gpu-19,voyage-gpu-31,voyage-gpu-41,voyage-gpu-42
#SBATCH --output=/data20/chandan.singh/runs/slurm_logs/%x_%j.out
# Throughput of Luxical-Two vs the Aug-Linear n-gram dictionary (Python and compiled al.fastdict) on the 46,743 FineWeb-Edu test documents, all in one job on one machine.
# CPU methods are pinned to 12 cores (taskset), as in the Luxical 2.0 paper's 12-core setting.
# Submit from research/aug-linear:  sbatch scripts/ilal01_speed.sbatch
cd ~/misc/ilogs/research/aug-linear
CORES=$(taskset -pc $$ | awk -F': ' '{print $2}'); echo "allowed cores: $CORES"; lscpu | grep "Model name"
C12=$(python3 -c "import os;c=sorted(os.sched_getaffinity(0));print(','.join(map(str,c[:12])))"); C1=${C12%%,*}
T12="RAYON_NUM_THREADS=12 NUMBA_NUM_THREADS=12 OMP_NUM_THREADS=12"; T1="RAYON_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1"
run() { echo "== $*"; env "$@" 2>&1 | grep -E '^\{|Error|Traceback' | cut -c1-400; }
run $T12 taskset -c $C12 .venv/bin/python -m al.speed luxical --threads 12
run $T1 taskset -c $C1 .venv/bin/python -m al.speed luxical --threads 1 --n 10000
run $T1 taskset -c $C12 .venv/bin/python -m al.speed dict_py --threads 12
run $T1 taskset -c $C1 .venv/bin/python -m al.speed dict_py --threads 1 --n 10000
run $T12 taskset -c $C12 .venv/bin/python -m al.speed dict --threads 12
run $T1 taskset -c $C1 .venv/bin/python -m al.speed dict --threads 1
