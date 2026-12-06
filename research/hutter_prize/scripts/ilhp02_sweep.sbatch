#!/usr/bin/env bash
# Run the lines of a sweep file (research/hutter_prize/sweeps/<name>.txt: "run_name<TAB>train_scratch.py args"), one run per GPU,
# up to 8 at a time on one node. Runs land in /data20/chandan.singh/hutter/runs/scratch/<run_name>/ (result.json),
# and each result line is appended to research/hutter_prize/results/scratch.jsonl.
# SCRIPT=qat_train.py RUNS=qat RESULTS=qat runs QAT sweeps instead (same line format).
# WARM=1 reads $DATA once first (page cache shared by all runs on the node; needs --mem above the data size).
# usage: SWEEP=research/hutter_prize/sweeps/s01.txt sbatch --gres=gpu:N ilhp02_sweep.sbatch   (ONLY=<run_name> runs one line)
# PART=k/n runs only the lines whose index (0-based, comments not counted) is k modulo n, so n jobs split one sweep file
# over n nodes without running a line twice (e.g. PART=0/2 and PART=1/2 for a 16-line sweep on 2 nodes)
# PER_GPU=k runs k lines per GPU at once; MPS=1 starts a CUDA MPS daemon so they share the GPU concurrently (2026-12-05 benchmark,
# results/conc_bench.jsonl: 2-4 runs per H100 under MPS give +4-5% total tokens/s, without MPS -13%).
# ilhp02_submit.sh <sweep file> submits one 1-GPU job per line (schedules sooner than a whole node)
#SBATCH --job-name=ilhp02-sweep
#SBATCH --partition=P4
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=600G
#SBATCH --time=06:00:00
#SBATCH --exclude=voyage-gpu-[1-2],voyage-gpu-41
#SBATCH --output=/data20/chandan.singh/hutter/logs/%x_%j.out
set -uo pipefail
R=/data20/chandan.singh/hutter; W=$R/train/fx2-cmix-T; PY=${PY:-/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python}
L=/data/chandan.singh/misc/ilogs; S=$L/research/hutter_prize/scripts; RES=$L/research/hutter_prize/results/${RESULTS:-scratch}.jsonl
export WANDB_MODE=disabled TRITON_CACHE_DIR=/data20/chandan.singh/cache/triton
echo "host $(hostname) $(TZ=America/New_York date) sweep $SWEEP"
cd $W
NG=$(nvidia-smi -L | wc -l); PG=${PER_GPU:-1}; NS=$((NG * PG)); i=0; li=-1
if [ -n "${MPS:-}" ]; then export CUDA_MPS_PIPE_DIRECTORY=$R/logs/mps_${SLURM_JOB_ID}/pipe CUDA_MPS_LOG_DIRECTORY=$R/logs/mps_${SLURM_JOB_ID}/log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d; echo "MPS on, $PG runs per GPU"; fi
LOCK=$(mktemp -d)  # one lock dir per busy GPU, so runs of different length never share a GPU
if [ -n "${WARM:-}" ]; then echo "warming page cache for ${DATA}"; cat ${DATA}/ppmd-* > /dev/null; echo "warm $(TZ=America/New_York date)"; fi
while IFS=$'\t' read -r name a; do
  [ -z "$name" ] || [[ "$name" == \#* ]] && continue
  [ -n "${ONLY:-}" ] && [ "$name" != "$ONLY" ] && continue
  li=$((li + 1)); [ -n "${PART:-}" ] && [ $((li % ${PART#*/})) -ne ${PART%/*} ] && continue
  RD=$R/runs/${RUNS:-scratch}
  [ -f $RD/$name/result.json ] && { echo "skip $name (done)"; continue; }  # resubmission resumes the rest
  i=$((i + 1))
  if [ $i -gt $NS ]; then wait -n; fi
  sl=0; until mkdir $LOCK/$sl 2>/dev/null; do sl=$(((sl + 1) % NS)); done; g=$((sl % NG))
  OUT=$RD/$name; mkdir -p $OUT
  ( CUDA_VISIBLE_DEVICES=$g eval "$PY $S/${SCRIPT:-train_scratch.py} --data \${DATA:-$R/data-5} --out $OUT $a" >> $OUT/log.txt 2>&1
    grep -h '^RESULT ' $OUT/log.txt | cut -c8- >> $RES
    echo "$(TZ=America/New_York date +%H:%M) done $name (gpu $g): $(grep -o '"nats_per_token": [0-9.]*' $OUT/result.json 2>/dev/null || tail -2 $OUT/log.txt)"
    rmdir $LOCK/$sl ) &
  sleep 5
done < $L/$SWEEP
wait
[ -n "${MPS:-}" ] && echo quit | nvidia-cuda-mps-control
echo "all done $(TZ=America/New_York date)"
