#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-dict-package
#SBATCH --cpus-per-task=8
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/dict/logs/%x-%j.out
#SBATCH --mem=80G
#SBATCH --time=07:10:00
# neif2 training package for a regrouped dictionary (copy of ../ilhp01_neif_package.sbatch: DICT/DICT_SHA/WORK changed).
# usage: sbatch --export=ALL,NEWDICT=<dictionary file> dict/ilhp01_dict_package.sbatch   (output build/neif2/dict/pkg)
# Output: /data20/chandan.singh/hutter/build/neif2/dict/pkg/{pkg,priors,logs,runs}.  Resumable: resubmit the same command.
# Coder tools are compiled by the pinned clang 18 (shims/) and run inside the noble tree (GATE=rootfs_exec.sh);
# python steps run on the host with the fx2 training venv (same torch 2.12.1 / numpy 2.4.6 / python 3.11.15 as neif2).
set -u
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
B=/data20/chandan.singh/hutter/build/neif2
ENTRY=$B/ref/src
export PATH=$S/shims:/data20/chandan.singh/venvs/hutter-fx2-fla061/bin:$PATH
export ENTRY ENWIK9=/data20/chandan.singh/hutter/enwik9/enwik9 DICT=$NEWDICT DICT_SHA=$(sha256sum $NEWDICT | cut -d" " -f1) \
  ORDER=$ENTRY/src/readalike_prepr/data/new_article_order WORK=$B/dict/pkg GATE=$S/rootfs_exec.sh \
  PYTHON_TORCH=/data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python PY_THREADS=8 JOBS=8
[ -n "${PREFIX:-}" ] && export PREFIX
mkdir -p "$WORK"; cd "$WORK"
bash $ENTRY/training/tf/2_package/build_package.sh; rc=$?
echo "build_package rc=$rc"; TZ=America/New_York date; exit $rc
