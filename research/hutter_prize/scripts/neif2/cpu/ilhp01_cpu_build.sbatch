#!/bin/bash
#SBATCH -p P4
#SBATCH --exclude=voyage-gpu-[1-2]
#SBATCH --job-name=ilhp01-cpu-build
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/data20/chandan.singh/hutter/build/neif2/cpu/logs/%x-%j.out
# Plain (no PGO / LTO / packing) build of a neif2 source copy, as build_dump_tools.sh builds its tools:
# `make cmix` with clang++-18 inside the pinned noble tree.  usage: sbatch --export=ALL,D=<dir with src/ makefile> ...
# Writes <dir>/cmix and <dir>/build.log.  The binary needs glibc 2.38: run it with rootfs_exec.sh.
set -eu
HERE=/data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/neif2
cd "$D"; rm -f cmix
"$HERE/in_rootfs.sh" "$D" bash -c "make -j8 cmix CC='clang++-18 ${DEFS:-}'" > build.log 2>&1 || { tail -30 build.log; exit 1; }
grep -a "error" build.log | head; ls -la cmix; sha256sum cmix
