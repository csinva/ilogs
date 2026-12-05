#!/usr/bin/env bash
# data-5 correctness check: GPU parallel scoring of the shipped model vs the compressor's own sequential C++ inference.
# 1) export K random data-5 articles + GPU reference probabilities/loss (scripts/export_cpp_check.py)
# 2) build cpp_infer's test_e2e_opt with the compressor's transformer flags (main makefile CPPFLAGS_TRANSFORMER) and stream the articles token by token on 1 core
#SBATCH --job-name=lphp01-cppcheck
#SBATCH --partition=P4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=/data20/chandan.singh/venvs/hutter-fx2-uvpy/bin/python
K=${K:-256}; OUT=$R/cpp_check/data-5_k${K}
export PATH=$R/toolchain/bin:$PATH WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date)"
cd $W && $PY /data/chandan.singh/misc/logpile/research/hutter_prize/scripts/export_cpp_check.py $R/data-5 $OUT $K 0 2>&1 | grep -vE 'Warn|warn\(|it/s'
cd $R/build/fx2-cmix-T/cpp_infer && make -j8 bin/test_e2e_opt CXXFLAGS='-O3 -march=x86-64-v3 -mtune=generic -std=c++17 -Wall -Wextra -fno-math-errno -fdata-sections -ffunction-sections -mrecip=none' > $R/logs/cpp_infer_build.log 2>&1 || { tail $R/logs/cpp_infer_build.log; exit 1; }
taskset -c $(grep Cpus_allowed_list /proc/self/status | cut -f2 | cut -d, -f1 | cut -d- -f1) ./bin/test_e2e_opt --data $OUT 2>&1 | grep -vE '^\s+\.\.\.'
