#!/bin/bash
# Build tf1_harness against the entry's src/tf1 engine with the entry's TF1 flags (clang 18, noble rootfs).
# usage: build_harness.sh <entry src dir (holds src/)> <out dir>
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; E="$(cd "$1" && pwd)"; O="$(mkdir -p "$2" && cd "$2" && pwd)"
rm -rf "$O/b"; mkdir -p "$O/b"; cp -a "$E/src" "$O/b/src"; cp "$HERE/tf1_harness.cpp" "$O/b/src/"
FLAGS=$(sed -n 's/^TF1_CXXFLAGS := //p' "$E/makefile")
cat > "$O/b/build.sh" <<EOS
set -e
cd /work/b/src
clang++-18 $FLAGS -I. -c tf1/weights_io.cpp tf1/weights_io_compressed.cpp tf1/kernels.cpp tf1/model.cpp tf1/opt/arena_build.cpp tf1/opt/attn.cpp tf1/opt/glue.cpp tf1/opt/kda.cpp tf1/opt/qmat_dense.cpp tf1/opt/qmat_sparse.cpp tf1/opt/model_opt.cpp tf1_harness.cpp
clang++-18 -fuse-ld=lld-18 -static *.o -o /work/tf1_harness -lm
EOS
"$HERE/../../in_rootfs.sh" "$O" bash /work/b/build.sh
rm -rf "$O/b"; ls -la "$O/tf1_harness"
