#!/bin/bash
# Build the four coder-side tools of neif2 training (cmix_bed/stream/dump/priors = TRAIN_MODE 4/1/2/3)
# with clang 18 inside the noble rootfs (../in_rootfs.sh), then check they run on the host.
# usage: build_tools.sh   (writes /data20/chandan.singh/hutter/neif2/tools/cmix_*)
set -eu
N=/data20/chandan.singh/hutter/neif2
HERE="$(cd "$(dirname "$0")" && pwd)"
"$HERE/../in_rootfs.sh" "$N/tools_build" bash -c 'JOBS=16 bash /work/1_dump/build_dump_tools.sh /work/entry /work/out bed stream dump priors' 2>&1 | tail -20
mkdir -p "$N/tools"; cp -f "$N/tools_build/out"/cmix_* "$N/tools/"
for t in "$N/tools"/cmix_*; do file "$t"; ldd "$t" 2>&1 | head -3; done
