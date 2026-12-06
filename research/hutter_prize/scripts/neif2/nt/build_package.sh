#!/bin/bash
# Run neif2's training-package recipe (training/tf/2_package/build_package.sh, ENTRY form) on the host
# with the tools prebuilt by build_tools.sh (clang 18 in the noble rootfs). The tools need glibc 2.38,
# so every coder run goes through the rootfs dynamic loader (the recipe's GATE prefix).
# usage: build_package.sh <work dir> [PREFIX bytes]     (PREFIX=40000000 = the documented probe bed C40)
set -eu
WORK="$1"; PREFIX_ARG="${2:-}"
N=/data20/chandan.singh/hutter/neif2
ENTRY=/data20/chandan.singh/hutter/ext/neif2/src
R=/data20/chandan.singh/hutter/toolchain18/noble-rootfs
V=/data20/chandan.singh/venvs/hutter-fx2-fla061
export PATH="$V/bin:$PATH"            # python3 with numpy/torch for the recipe's checks
mkdir -p "$WORK/tools" "$WORK/logs"
# pre-place the tools with the stamp the recipe expects (it then skips its own build)
PATCH_SHA=$(sha256sum "$ENTRY/training/tf/1_dump/trainmodes.patch" | cut -d' ' -f1)
for t_ in stream:1 dump:2 priors:3 bed:4 end:none; do
  echo "the source of the entry ($ENTRY) with trainmodes.patch (sha256 $PATCH_SHA), TRAIN_MODE=${t_#*:}" > "$WORK/logs/mode_${t_%%:*}.txt"
done
TREE_SHA=$(cd "$ENTRY" && find src makefile -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
for t in bed stream dump priors; do cp -f "$N/tools/cmix_$t" "$WORK/tools/"; cp -f "$WORK/logs/mode_$t.txt" "$WORK/tools/features_$t.txt"; done
echo "$TREE_SHA $(cat "$WORK/logs/mode_stream.txt" "$WORK/logs/mode_dump.txt" "$WORK/logs/mode_priors.txt" | sha256sum | cut -c1-64)" > "$WORK/tools/STAMP"
export ENTRY WORK ENWIK9=/data20/chandan.singh/hutter/enwik9/enwik9 \
  DICT="$ENTRY/dictionary/english.dic" ORDER="$ENTRY/src/readalike_prepr/data/new_article_order" \
  PYTHON_TORCH="$V/bin/python" PY_THREADS="${PY_THREADS:-8}" \
  GATE="$R/lib64/ld-linux-x86-64.so.2 --library-path $R/usr/lib/x86_64-linux-gnu"
[ -n "$PREFIX_ARG" ] && export PREFIX="$PREFIX_ARG"
cd "$WORK"
bash "$ENTRY/training/tf/2_package/build_package.sh"
