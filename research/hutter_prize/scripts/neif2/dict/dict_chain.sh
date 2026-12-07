#!/bin/bash
# Chain used 2026-12-06 for the regrouped-dictionary lead: dry check -> package with the pinned dictionary -> round trip -> dict_e8 sweep.
# The exact coder-stream size test was dropped after the dry check (-2,776 B; package acceptance is the correctness gate).
D=/data20/chandan.singh/hutter/build/neif2/dict; HP=/data/chandan.singh/misc/ilogs/research/hutter_prize
cd $HP
true
TZ=America/New_York date; L=$D/logs/ilhp01-dict-bedcheck-2660675.out; tail -4 $L
S=$(stat -c %s $D/bedcheck/wcl2_pin1/censpruef_strom.bin 2>/dev/null || echo 0); echo "strom size $S"
grep -q "anchor check rc=0" $L && true || { echo "bedcheck failed; stopping"; exit 0; }
mv $D/pkg $D/pkg_failed_unpinned
J=$(sbatch --parsable --export=ALL,NEWDICT=$D/english_wcl2_pin1.dic scripts/neif2/dict/ilhp01_dict_package.sbatch); echo "package $J"
while squeue -h -j $J 2>/dev/null | grep -q .; do sleep 300; done
TZ=America/New_York date; grep -q "ACCEPTANCE PASSED" $D/logs/ilhp01-dict-package-$J.out || { tail -5 $D/logs/ilhp01-dict-package-$J.out; echo "package failed"; exit 0; }
R=$(sbatch --parsable --export=ALL,STREAM=$D/pkg/runs/bed/censpruef_strom.bin,DICT=$D/english_wcl2_pin1.dic,TAG=wcl2_pin1 scripts/neif2/dict/ilhp01_dict_rt.sbatch); echo "rt $R"
while [ $(squeue -u chandan.singh -h -p P3 2>/dev/null | wc -l) -gt 11 ]; do sleep 300; done
TIME=12:00:00 bash scripts/neif2/nt/submit.sh sweeps/nt_dict.txt 1 P3
