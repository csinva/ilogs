#!/bin/bash
# Profiling build of a source tree: the record's PGO+LTO recipe (same flags, same PGO training run) plus -g (DWARF 4,
# no effect on code generation), no strip, no UPX, and the SIGPROF sampler linked in. Output: $TREE/cmix_dbg.
# The tree's makefile must have the EXTRA / EXTRA_TF / EXTRA_OBJ / STRIPFLAG hooks (build/speed/prof_tree has them).
# usage: build_prof.sh TREE [EXTRA_TF flags, e.g. -DFX2_PROF]
set -euo pipefail
TREE=$1; EXTRA_TF=${2:-}
S=$(dirname $(realpath $0)); export PATH=/data20/chandan.singh/hutter/toolchain/bin:$PATH
cd $TREE
clang++-17 -O2 -c $S/pc_sampler.cpp -o pc_sampler.oo
D="-DSEED=923 -DUPDATE_LIMIT=3000"
rm -rf pgo_data; mkdir -p pgo_data
make CFLAGS_DEFINES="$D" prof_gen -j8 > build_prof.log 2>&1
./cmix -c ./prof_input/input ./prof_comp > ./prof_output 2>/dev/null; rm ./prof_comp ./prof_output
llvm-profdata-17 merge -output=pgo_data/default.profdata ./pgo_data/*
make CFLAGS_DEFINES="$D" EXTRA="-g -gdwarf-4" EXTRA_TF="$EXTRA_TF" EXTRA_OBJ=pc_sampler.oo STRIPFLAG= prof_use -j8 >> build_prof.log 2>&1
mv cmix cmix_dbg; ls -la cmix_dbg
