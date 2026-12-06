#!/usr/bin/env bash
# Report 02 Sec. 6: heal a layer-pruned coder by full fine-tuning (fp32 master weights, frozen tied embedding), optionally distilling
# from the unpruned round 3 pilot (TEACHER; fused KD loss, soft target (1-KD_ALPHA) onehot + KD_ALPHA teacher softmax).
# The student starts from the pilot's merged weights with only the layers in KEEP (JSON from prune_scan.py or a comma list).
# Submit from the repo root:  KEEP=<keep_dropK.json> TEACHER=<merged|none> CAPS='{...}' STEPS=N sbatch reports/slurm_scripts/il02_heal.sbatch
#SBATCH --job-name=il02-heal
#SBATCH --partition=P4
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=800G
#SBATCH --time=04:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-6,voyage-gpu-41
#SBATCH --output=/data/chandan.singh/misc/ilogs/reports/slurm_scripts/slurm_logs/%x_%j.out
set -uo pipefail
LC=/data/chandan.singh/misc/ilogs; PY=$LC/.venv/bin/python
export PYTHONPATH=$LC TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton TORCHINDUCTOR_CACHE_DIR=/data20/chandan.singh/cache/inductor \
       HF_HOME=/data20/chandan.singh/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       TORCHINDUCTOR_COMPILE_THREADS=1
cd $LC; echo "start $(TZ=America/New_York date) on $(hostname)"
PILOT=/data20/chandan.singh/runs/lp03_ft/pilot_2656665/merged
MODEL=${MODEL:-$PILOT}; TEACHER=${TEACHER:-$PILOT}
OUT=${OUT:-/data20/chandan.singh/runs/lp03_ft/heal_$SLURM_JOB_ID}; mkdir -p $OUT   # OUT=<earlier run dir> resumes
DEFCAPS='{"*": 25000000, "fineweb_edu": 600000000}'; CAPS=${CAPS:-$DEFCAPS}; echo "caps $CAPS keep ${KEEP:-all} teacher $TEACHER"
TARGS=""; [ "$TEACHER" != none ] && TARGS="--teacher $TEACHER --kd-alpha ${KD_ALPHA:-0.5}"
KARGS=""; [ -n "${KEEP:-}" ] && KARGS="--keep-layers $KEEP"
$PY -m torch.distributed.run --standalone --nproc_per_node ${NPROC:-8} -m ilogs.finetune.train --out $OUT --model $MODEL \
  --caps "$CAPS" --steps ${STEPS:-4000} --warmup ${WARMUP:-100} --lr ${LR:-3e-5} --rank 0 --full-ft $KARGS $TARGS \
  --eval-every ${EVAL_EVERY:-1000} --eval-tokens ${EVAL_TOKENS:-2000000} --save-every ${SAVE_EVERY:-500} --log-every ${LOG_EVERY:-50} \
  --profile ${PROFILE:-300} --attn fa4 --B ${B:-3} 2>&1 | tee $OUT/train.out | grep -E '"eval|Error|error|Traceback' | tail -40
echo "end $(TZ=America/New_York date)"
