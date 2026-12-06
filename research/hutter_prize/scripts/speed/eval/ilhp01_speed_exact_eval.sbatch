#!/usr/bin/env bash
# Track B (eval only): the compressed stream that a full `cmix -e enwik9` with transformer weights W writes, bit for
# bit, without the 57 h sequential run:
#   1. tfprobs_par: the C++ transformer's float16 output rows for all 586,459,020 tokens on all CPUs of the job
#      (pieces are independent; PPMd priors and tokens are data-only and already saved in train_data/).
#   2. cmix_eval -e with the rows loaded, the PPMd live (FX2_EVAL_REPLAY_PPMD), its heap in RAM (FX2_PPMD_RAM) and the
#      side / fxcm / mixer parts on three cores (FX2_EVAL_PIPE).
# Exactness: test_prefix.sh (rows and archive byte-identical to the sequential binary on a prefix, -n mode).
# usage: W=/path/weights.tfwc2 TAG=v1 sbatch [--cpus-per-task=N] ilhp01_speed_exact_eval.sbatch
#        STEP=rows or STEP=replay runs one step only (the replay needs 6 CPUs = 3 cores and about 24 GB).
#SBATCH --job-name=ilhp01-speed-exact-eval
#SBATCH --partition=P4
#SBATCH --cpus-per-task=96
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -euo pipefail
R=/data20/chandan.singh/hutter; B=$R/build/speed_eval; D=$R/train_data; O=$B/runs/$TAG; mkdir -p $O; cd $O
EV=${EVAL_CMIX:-$B/bin/cmix_eval}; STEP=${STEP:-all}
echo "host $(hostname) $(TZ=America/New_York date) weights $W cpus ${SLURM_CPUS_PER_TASK:-?}"
if [ $STEP != replay ]; then
  /usr/bin/time -f "tfprobs_par: %e s" $B/bin/tfprobs_par $W $D/ppmd-bytes.uint8 $D/ppmd-probs.float16 rows.f16 ${SLURM_CPUS_PER_TASK:-16}
fi
if [ $STEP != rows ]; then
  cp $EV cmix
  FX2_EVAL_REPLAY_PPMD=1 FX2_PPMD_RAM=1 FX2_EVAL_PIPE=1 /usr/bin/time -v -o time.txt ./cmix -e $R/enwik9/enwik9 enwik9.comp --load-transformer-probs $O/rows.f16 > log.txt 2>&1
  echo "{\"tag\": \"$TAG\", \"weights\": \"$W\", \"compressed_stream_bytes\": $(stat -c %s enwik9.comp), \"archive9_bytes\": $(stat -c %s archive9 2>/dev/null || echo null), \"transformer_loss\": $(grep -a 'transformer loss' log.txt | tail -1 | awk '{print $3}'), \"wall\": \"$(grep Elapsed time.txt | awk '{print $NF}')\", \"max_rss_kb\": $(grep 'Maximum resident' time.txt | awk '{print $NF}'), \"job\": \"${SLURM_JOB_ID:-}\"}" | tee result.json
  rm -f .main* .ready4cmix un1 enwik9.comp.cmix.temp
fi
echo "end $(TZ=America/New_York date)"
