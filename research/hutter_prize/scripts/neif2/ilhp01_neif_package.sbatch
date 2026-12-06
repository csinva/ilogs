#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-neif-package
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=14:00:00
# neif2 training package (training/README.md stages a to c) with the author's recipe build_package.sh.
# usage: sbatch --export=ALL,TAG=<name>[,PREFIX=<bytes of the canonical stream>] ilhp01_neif_package.sbatch
# Output: /data20/chandan.singh/hutter/build/neif2/trainwork/$TAG/{pkg,priors,logs}.  Resumable: resubmit the same command.
# Coder tools are compiled by the pinned clang 18 (shims/) and run inside the noble tree (GATE=rootfs_exec.sh);
# python steps run on the host with the fx2 training venv (same torch 2.12.1 / numpy 2.4.6 / python 3.11.15 as neif2).
set -u
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
B=/data20/chandan.singh/hutter/build/neif2
ENTRY=$B/ref/src
export PATH=$S/shims:/data20/chandan.singh/venvs/hutter-fx2-fla061/bin:$PATH
export ENTRY ENWIK9=/data20/chandan.singh/hutter/enwik9/enwik9 DICT=$ENTRY/dictionary/english.dic \
  ORDER=$ENTRY/src/readalike_prepr/data/new_article_order WORK=$B/trainwork/$TAG GATE=$S/rootfs_exec.sh \
  PYTHON_TORCH=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python PY_THREADS=8 JOBS=8
[ -n "${PREFIX:-}" ] && export PREFIX
mkdir -p "$WORK"; cd "$WORK"
bash $ENTRY/training/tf/2_package/build_package.sh; rc=$?
echo "build_package rc=$rc"; TZ=America/New_York date; exit $rc
