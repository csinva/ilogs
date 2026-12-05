#!/usr/bin/env bash
# Build the fx2-cmix-T (fx2-cmix-transformer, Vladimir Ivanov, Hutter Prize record of 24 Jul 2026) compressor exactly as its
# README says: build_and_construct_comp.sh (SEED=923, UPDATE_LIMIT=3000, PGO on prof_input/input, portable x86-64-v3,
# -mrecip=none, upx -9). Nothing in the source is changed; mmap_to_disk stays true (the setting that keeps RSS under 10 GB).
# Output: $HUTTER_ROOT/build/fx2-cmix-T/run/cmix (the self-contained compressor; it writes archive9 when run with -e).
set -euo pipefail
R=${HUTTER_ROOT:-/data20/chandan.singh/hutter}
export PATH=$R/toolchain/bin:$PATH
B=$R/build/fx2-cmix-T
rm -rf "$B"; mkdir -p "$B"
rsync -a --exclude .git "$R/upstream/fx2-cmix-T/" "$B/"
cd "$B"
grep -q '^bool mmap_to_disk = true;' src/models/ppmd.cpp
bash ./build_and_construct_comp.sh > build.log 2>&1 || { tail -30 build.log; exit 1; }
grep -E 'AVX2-only check passed|no reciprocal-estimate' build.log
ls -l run/cmix run/cmix_orig run/comp_dict run/comp_order run/comp_tfweights run/header.dat
md5sum run/cmix
