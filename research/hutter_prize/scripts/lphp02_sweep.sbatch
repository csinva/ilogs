#!/usr/bin/env bash
# Run the lines of a sweep file (research/hutter_prize/sweeps/<name>.txt: "run_name<TAB>train_scratch.py args"), one run per GPU,
# up to 8 at a time on one node. Runs land in /data20/chandan.singh/hutter/runs/scratch/<run_name>/ (result.json),
# and each result line is appended to research/hutter_prize/results/scratch.jsonl.
# SCRIPT=qat_train.py RUNS=qat RESULTS=qat runs QAT sweeps instead (same line format).
# WARM=1 reads $DATA once first (page cache shared by all runs on the node; needs --mem above the data size).
# usage: SWEEP=research/hutter_prize/sweeps/s01.txt sbatch --gres=gpu:N lphp02_sweep.sbatch   (ONLY=<run_name> runs one line)
# lphp02_submit.sh <sweep file> submits one 1-GPU job per line (schedules sooner than a whole node)
#SBATCH --job-name=lphp02-sweep
#SBATCH --partition=P4
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=600G
#SBATCH --time=06:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python}
L=/data/chandan.singh/misc/logpile; S=$L/research/hutter_prize/scripts; RES=$L/research/hutter_prize/results/${RESULTS:-scratch}.jsonl
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date) sweep $SWEEP"
cd $W
NG=$(nvidia-smi -L | wc -l); i=0
LOCK=$(mktemp -d)  # one lock dir per busy GPU, so runs of different length never share a GPU
if [ -n "${WARM:-}" ]; then echo "warming page cache for ${DATA}"; cat ${DATA}/ppmd-* > /dev/null; echo "warm $(TZ=America/New_York date)"; fi
while IFS=$'\t' read -r name a; do
  [ -z "$name" ] || [[ "$name" == \#* ]] && continue
  [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
  RD=$R/runs/${RUNS:-scratch}
  [ -f $RD/$name/result.json ] && { echo "skip $name (done)"; continue; }  # resubmission resumes the rest
  i=$((i + 1))
  if [ $i -gt $NG ]; then wait -n; fi
  g=0; until mkdir $LOCK/$g 2>/dev/null; do g=$(((g + 1) % NG)); done
  OUT=$RD/$name; mkdir -p $OUT
  ( CUDA_VISIBLE_DEVICES=$g eval "$PY $S/${SCRIPT:-train_scratch.py} --data \${DATA:-$R/data-5} --out $OUT $a" >> $OUT/log.txt 2>&1
    grep -h '^RESULT ' $OUT/log.txt | cut -c8- >> $RES
    echo "$(TZ=America/New_York date +%H:%M) done $name (gpu $g): $(grep -o '"nats_per_token": [0-9.]*' $OUT/result.json 2>/dev/null || tail -2 $OUT/log.txt)"
    rmdir $LOCK/$g ) &
  sleep 5
done < $L/$SWEEP
wait
echo "all done $(TZ=America/New_York date)"
