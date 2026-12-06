#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-dict-bedcheck
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/dict/logs/%x-%j.out
# Dry check of a dictionary for the package recipe: the bed run ("-e enwik9" with cmix_bed, as erun in build_package.sh)
# and the page-anchor check of stage 1.1. Original sizes: canonical 508,139,578 B, coder stream 501,062,281 B; a pure
# permutation of same-length codes should give both sizes unchanged when no code-dependent rule is broken.
# usage: sbatch --export=ALL,NEWDICT=<dic>,TAG=<name> ilhp01_dict_bedcheck.sbatch
set -u
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
B=/data20/chandan.singh/hutter/build/neif2
H=$B/ref/src/training/tf/2_package
R=$B/dict/bedcheck/$TAG; mkdir -p "$R"; cd "$R"; rm -f censpruef_*
cp $B/dict/pkg/tools/cmix_bed ./cmix; cp "$NEWDICT" .dict; cp $B/ref/src/src/readalike_prepr/data/new_article_order .new_article_order
/usr/bin/time -v -o time.txt $S/rootfs_exec.sh ./cmix -e /data20/chandan.singh/hutter/enwik9/enwik9 out > enc.log 2>&1; echo "bed rc=$?"
rm -f .main .main_reordered .ready4cmix un1 .main_phda9prepr
ls -l censpruef_kanon.bin censpruef_strom.bin
python3 $H/page_anchors.py censpruef_strom.bin anchors.tsv --anker 20204c2fdf984e0a --seiten 243425 --anker-wie censpruef_kanon.bin > anchors.log 2>&1; echo "anchor check rc=$?"
grep -a '^#\|^!' anchors.log | head
TZ=America/New_York date
