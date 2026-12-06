#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-dict-rt
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/dict/logs/%x-%j.out
# Round trip of a neif2 coder stream through every inverse stage behind the model (NEIF_RT_STREAM dev switch of
# build/neif2/dict/cbase/cmix), then byte compare with enwik9 and compare the dictionary taken from slot 1 with DICT.
# usage: sbatch --export=ALL,STREAM=<censpruef_strom.bin>,DICT=<expected .dict>,TAG=<name> ilhp01_dict_rt.sbatch
set -u
S=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
D=/data20/chandan.singh/hutter/build/neif2/dict
R=$D/rt/$TAG; mkdir -p "$R"; cd "$R"; rm -f enwik9_uncompressed .dict
TZ=America/New_York date
NEIF_RT_STREAM=$STREAM /usr/bin/time -v -o time.txt "$S/rootfs_exec.sh" $D/cbase/cmix > rt.log 2>&1; echo "rt rc=$?" | tee result.txt
cmp .dict "$DICT" && echo "SLOT1 DICT OK" >> result.txt || echo "SLOT1 DICT FAIL" >> result.txt
cmp enwik9_uncompressed /data20/chandan.singh/hutter/enwik9/enwik9 && echo "ROUNDTRIP OK" >> result.txt || echo "ROUNDTRIP FAIL" >> result.txt
grep -E "Elapsed|Maximum res" time.txt >> result.txt; cat result.txt; tail -3 rt.log
rm -f enwik9_uncompressed .main* .census* .input_decomp* .intro_decomp .coda_decomp .censblock un1_d
TZ=America/New_York date
