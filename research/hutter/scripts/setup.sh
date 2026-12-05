#!/usr/bin/env bash
# One-time setup for the Hutter Prize reproductions (no sudo needed).
#   - enwik9 (checked against the official md5)
#   - the two upstream submissions, pinned to the commits we reproduce
#   - clang 17.0.6 (LLVM prebuilt release), UPX 3.96 (stands in for Ubuntu's upx-ucl) and UPX 5.1.1
# Everything large lives under $HUTTER_ROOT (default /data20/chandan.singh/hutter); this repo only holds scripts and results.
set -euo pipefail
R=${HUTTER_ROOT:-/data20/chandan.singh/hutter}
mkdir -p "$R"/{enwik9,upstream,toolchain/bin,runs}

# enwik9
if [ ! -f "$R/enwik9/enwik9" ]; then
  curl -sL -o "$R/enwik9/enwik9.zip" https://mattmahoney.net/dc/enwik9.zip
  (cd "$R/enwik9" && unzip -oq enwik9.zip && rm enwik9.zip)
fi
echo "e206c3450ac99950df65bf70ef61a12d  $R/enwik9/enwik9" | md5sum -c -

# upstream sources (pinned)
clone() { # dir url commit
  [ -d "$R/upstream/$1" ] || git clone -q "$2" "$R/upstream/$1"
  git -C "$R/upstream/$1" checkout -q "$3"
  echo "$1 @ $(git -C "$R/upstream/$1" rev-parse HEAD)"
}
clone fx2-cmix-T https://github.com/astOwOlfo/fx2-cmix-transformer-v1 83f2603f3f7751da5f429fd32669807eb8510494
clone cmix-obias https://huggingface.co/dfreelan/cmix-obias 51488a0c1228dbeab7c1be837fc90ceaed351728
# git-lfs is not installed: replace the LFS pointer files we need with the real objects, checked against the pointer's sha256
for f in cmix-obias/pgo_data_asbuilt/default.profdata artifacts_asbuilt/cmix artifacts_asbuilt/comp_dict artifacts_asbuilt/comp_order; do
  p="$R/upstream/cmix-obias/$f"
  if head -c 40 "$p" | grep -q 'git-lfs'; then
    sha=$(awk '/^oid sha256:/{sub("oid sha256:","");print}' "$p")
    curl -sL -o "$p.tmp" "https://huggingface.co/dfreelan/cmix-obias/resolve/51488a0c1228dbeab7c1be837fc90ceaed351728/$f"
    echo "$sha  $p.tmp" | sha256sum -c - > /dev/null && mv "$p.tmp" "$p"
  fi
done
md5sum "$R/upstream/cmix-obias/cmix-obias/pgo_data_asbuilt/default.profdata" | grep -q 1595d57ddf3c53c1601b9415171ec88b
md5sum "$R/upstream/cmix-obias/artifacts_asbuilt/cmix" | grep -q b170f2d61b89f8367edd3d4efba3139f

# toolchain
T=$R/toolchain
cd "$T"
if [ ! -d llvm-17.0.6 ]; then
  curl -sL -o llvm17.tar.xz https://github.com/llvm/llvm-project/releases/download/llvmorg-17.0.6/clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04.tar.xz
  echo "884ee67d647d77e58740c1e645649e29ae9e8a6fe87c1376be0f3a30f3cc9ab3  llvm17.tar.xz" | sha256sum -c -
  tar xf llvm17.tar.xz && mv clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04 llvm-17.0.6 && rm llvm17.tar.xz
fi
for v in 3.96 5.1.1; do
  if [ ! -d upx-$v-amd64_linux ]; then
    curl -sL -o upx.tar.xz https://github.com/upx/upx/releases/download/v$v/upx-$v-amd64_linux.tar.xz
    tar xf upx.tar.xz && rm upx.tar.xz
  fi
done
# clang picks the GCC 12 install dir on these nodes, which has no libstdc++; pin GCC 11's. The LLVM release has no
# LLVMgold.so for GNU ld, so -flto links need lld (cmix-obias's makefile already uses lld; for fx2-cmix-T it is the only
# change: same compiler and flags, LLVM's own linker instead of GNU ld + gold plugin).
for t in clang clang++; do
  for n in $t $t-17; do
    printf '#!/bin/sh\nexec %s/llvm-17.0.6/bin/%s --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 -fuse-ld=lld -Wno-unused-command-line-argument "$@"\n' "$T" "$t" > bin/$n
    chmod +x bin/$n
  done
done
for t in llvm-profdata llvm-ar llvm-objdump llvm-strip; do ln -sf ../llvm-17.0.6/bin/$t bin/$t; ln -sf ../llvm-17.0.6/bin/$t bin/$t-17; done
ln -sf ../upx-3.96-amd64_linux/upx bin/upx-ucl
ln -sf ../upx-5.1.1-amd64_linux/upx bin/upx
"$T/bin/clang++-17" --version | head -1
echo "toolchain: export PATH=$T/bin:\$PATH"
