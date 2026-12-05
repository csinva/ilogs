#!/usr/bin/env bash
# Report 03 Sec. 6: pilot LoRA fine-tune of Qwen3-0.6B-Base on the agent-log corpus (logpile/finetune/train.py), 1 node (8 H100),
# per-source token caps (CAPS, JSON) so no source dominates; eval on the val split of every source and on the report 01 benchmark
# sets (bench_*) every EVAL_EVERY steps; merged HF checkpoint at the end for the vLLM coder.
# Submit from the repo root:  CAPS='{"*": 150000000}' STEPS=8000 sbatch reports/slurm_scripts/lp03_ft_pilot.sbatch
#SBATCH --job-name=lp03-ft-pilot
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=03:30:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/logpile/reports/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/logpile; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
OUT=/data20/chandan.singh/runs/lp03_ft/pilot_$SLURM_JOB_ID; mkdir -p $OUT
DEFCAPS='{"*": 150000000}'; CAPS=${CAPS:-$DEFCAPS}; echo "caps $CAPS"
$PY -m torch.distributed.run --standalone --nproc_per_node 8 -m logpile.finetune.train --out $OUT \
  --caps "$CAPS" --steps ${STEPS:-8000} --warmup 200 --lr ${LR:-2e-4} \
  --eval-every ${EVAL_EVERY:-1000} --save-every 1000 --log-every 50 --attn varlen --B 3 2>&1 | tee $OUT/train.out | grep -E '"eval|Error|error|Traceback' | tail -40
echo "end $(TZ=America/New_York date)"
