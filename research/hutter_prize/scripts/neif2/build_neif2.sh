#!/bin/bash
# Build cmix-neif-2.0 (or a modified copy) with its pinned toolchain inside the unprivileged noble tree
# (make_rootfs.py + in_rootfs.sh; no root, no network).
# usage: build_neif2.sh <dir>   where <dir>/src is the source tree; writes <dir>/out/comp9 and <dir>/out/build.log
# KEEP=1 keeps the build tree (<dir>/out/.build: unpacked image cmix.unpacked, link map cmix.unpacked.map)
# by running the same steps as build.sh without its final cleanup.
set -eu
D="$(cd "$1" && pwd -P)"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$D/out"
if [ "${KEEP:-0}" = 1 ]; then
  mkdir -p "$D/out/.build/tmp"
  (cd "$D/src" && tar cf - --exclude=./.git --exclude=./install.sh --exclude=./build.sh .) | (cd "$D/out/.build" && tar xf -)
  "$HERE/in_rootfs.sh" "$D" bash -c 'cd /work/out/.build && TMPDIR=/work/out/.build/tmp HOME=/work/out/.build bash ./build_and_construct_comp.sh && cp -f run/cmix /work/out/comp9' > "$D/out/build.log" 2>&1
else
  "$HERE/in_rootfs.sh" "$D" bash -c 'cd /work/out && bash /work/src/build.sh' > "$D/out/build.log" 2>&1
fi
sha256sum "$D/out/comp9"; wc -c "$D/out/comp9"
