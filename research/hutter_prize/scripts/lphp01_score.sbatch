#!/usr/bin/env bash
# GPU scoring with score_model.py of every line of a list file ("tag<TAB>score_model.py args"), one per GPU;
# results appended to research/hutter_prize/results/score.jsonl.  usage: LIST=research/hutter_prize/sweeps/score01.txt sbatch --gres=gpu:N lphp01_score.sbatch
#SBATCH --job-name=lphp01-score
#SBATCH --partition=P4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=320G
#SBATCH --time=03:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python}
L=/data/chandan.singh/misc/logpile; S=$L/research/hutter_prize/scripts; RES=$L/research/hutter_prize/results/score.jsonl
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date) list $LIST"; cd $W
NG=$(nvidia-smi -L | wc -l); LOCK=$(mktemp -d); i=0
# WARM=<data dir>: read its priors once into the page cache (shared by all lines; needs --mem above the file size)
if [ -n "${WARM:-}" ]; then cat $WARM/ppmd-* > /dev/null; echo "warm $(TZ=America/New_York date)"; fi
while IFS=$'\t' read -r tag a; do
  [ -z "$tag" ] || [[ "$tag" == \#* ]] && continue
  [ -n "${ONLY:-}" ] && [ "$tag" != "$ONLY" ] && continue
  i=$((i + 1)); if [ $i -gt $NG ]; then wait -n; fi
  g=0; until mkdir $LOCK/$g 2>/dev/null; do g=$(((g + 1) % NG)); done
  echo "dev/shm: $(df -h /dev/shm | tail -1)"
  ( CUDA_VISIBLE_DEVICES=$g eval "$PY $S/score_model.py --tag $tag --out $RES $a" > $R/logs/score_$tag.log 2>&1
    grep -q '^SCORE ' $R/logs/score_$tag.log || { echo "retry $tag"; CUDA_VISIBLE_DEVICES=$g eval "$PY $S/score_model.py --tag $tag --out $RES $a" >> $R/logs/score_$tag.log 2>&1; }
    echo "$(TZ=America/New_York date +%H:%M) done $tag: $(grep -o '"nats_per_token": [0-9.]*' $R/logs/score_$tag.log | head -1 || tail -2 $R/logs/score_$tag.log)"
    rmdir $LOCK/$g ) &
  sleep 5
done < $L/$LIST
wait; echo "all done $(TZ=America/New_York date)"
