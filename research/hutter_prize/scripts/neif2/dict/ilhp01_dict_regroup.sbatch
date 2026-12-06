#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-dict-regroup
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/dict/logs/%x-%j.out
# Regrouped neif2 dictionary (dict_regroup.py): bigram counts over enwik9, then wcl1/wcl2 exchange clustering.
set -eu
PY=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2/dict
W=/data20/chandan.singh/hutter/build/neif2/dict
cd $W; TZ=America/New_York date
[ -s $W/bigrams.npz ] || $PY $S/dict_regroup.py bigrams --work $W --procs 16
$PY $S/dict_regroup.py dicts --work $W ${PIN:+--pin $PIN} ${DTAG:+--tag $DTAG}
TZ=America/New_York date
