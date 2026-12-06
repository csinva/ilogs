#!/bin/bash
# Submission-flow build of a tree (the record's build_and_construct_comp.sh: PGO + LTO, x86-64-v3, UPX) with the v1
# weights. Prints the sizes that count toward S: run/cmix_orig (UPX-packed code) and run/cmix (compressor).
# usage: build.sh TREE     (run through slurm: srun -p P4 -c 8 --mem=16G ...)
set -euo pipefail
cd $1; export PATH=/data20/chandan.singh/hutter/toolchain/bin:$PATH
TFWEIGHTS=v1.tfwc2 bash ./build_and_construct_comp.sh > build.log 2>&1 || { tail -5 build.log | cut -c1-300; exit 1; }
V1=/data20/chandan.singh/hutter/build/v1/src_tree/run
echo "packed code run/cmix_orig: $(stat -c %s run/cmix_orig) B (v1 $(stat -c %s $V1/cmix_orig), diff $(( $(stat -c %s run/cmix_orig) - $(stat -c %s $V1/cmix_orig) )))  run/cmix: $(stat -c %s run/cmix) B"
