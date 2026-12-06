#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-neif-prefix
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=06:00:00
# Round trip of a neif2 comp9 on a prefix of enwik9: compress (-e), then run the self-extracting archive, cmp.
# usage: sbatch --export=ALL,COMP=<comp9>,N=<prefix bytes>,TAG=<name> ilhp01_neif_prefix.sbatch
# Writes $RUN/{comp.time,dec.time,result.txt}; RUN=/data20/chandan.singh/hutter/build/neif2/runs/$TAG
set -u
ENWIK=${ENWIK:-/data20/chandan.singh/hutter/enwik9/enwik9}
RUN=/data20/chandan.singh/hutter/build/neif2/runs/$TAG
rm -rf "$RUN"; mkdir -p "$RUN/c" "$RUN/d"; cd "$RUN/c"
head -c "$N" "$ENWIK" > enwik9
cp "$COMP" ./comp9
/usr/bin/time -v -o ../comp.time ./comp9 -e enwik9 archive9 > ../comp.log 2>&1; echo "compress rc=$?" > ../result.txt
ls -l archive9 >> ../result.txt; sha256sum archive9 >> ../result.txt
cp archive9 ../d/ && cd ../d
/usr/bin/time -v -o ../dec.time ./archive9 > ../dec.log 2>&1; echo "decompress rc=$?" >> ../result.txt
cmp enwik9_uncompressed ../c/enwik9 && echo "ROUNDTRIP OK" >> ../result.txt || echo "ROUNDTRIP FAIL" >> ../result.txt
grep -h "Elapsed\|Maximum resident" ../comp.time ../dec.time >> ../result.txt
rm -f enwik9_uncompressed ../c/enwik9 ../c/ppm.page ppm.page
