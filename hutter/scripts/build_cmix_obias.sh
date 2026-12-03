#!/usr/bin/env bash
# Build the cmix-obias compressor (David Freelan, Hutter Prize record of 19 Jul 2026) per its BUILD.md, path A
# (prof_use with the shipped PGO profile of record), then strip / upx --ultra-brute (UPX 5.1.1) / package as in BUILD.md Sec. 6.
# Configuration of record: -DSEED=923 -DUPDATE_LIMIT=3000 -DLSTM_NUM_CELLS=256 -DKH_BITLSTM32 -DKH_OBIAS
# -DKH_OBIAS_CONST_GATE=0.15f, KH_BITLSTM32_ARCHIVE=1.
# One build-only change: the makefile's arch choices are native / corei7 (SSE4.2 only) / znver2 (AMD-only SSE4A). We add
# X86V3=1 = -march=x86-64-v3 -mtune=generic, the AVX2 baseline both prize test machines (Tiger Lake, Zen 2) support,
# so the binary is portable without dropping to SSE4.2. Model code is untouched.
# Output: $HUTTER_ROOT/build/cmix-obias/run/cmix (+ head.blob, which the -e run reads and which counts in S1).
set -euo pipefail
R=${HUTTER_ROOT:-/data20/chandan.singh/hutter}
export PATH=$R/toolchain/bin:$PATH
B=$R/build/cmix-obias
rm -rf "$B"; mkdir -p "$B"
rsync -a --exclude .git "$R/upstream/cmix-obias/cmix-obias/" "$B/"
cd "$B"
python3 - <<'EOF'
m = open('makefile').read()
anchor = 'LFLAGS := -m64 -fuse-ld=lld'
assert m.count(anchor) == 1
nat = '-march=native -mtune=native'
patch = 'ifdef X86V3\n$(info X86V3 defined: -march=x86-64-v3 -mtune=generic)\n' + ''.join(
    f'CPPFLAGS_PART-THAT-{p} := $(filter-out {nat},$(CPPFLAGS_PART-THAT-{p})) -march=x86-64-v3 -mtune=generic\n'
    for p in ['SHOULD-BE-FAST', 'CAN-BE-SLOW', 'IS-COLD']) + 'endif\n\n'
open('makefile', 'w').write(m.replace(anchor, patch + anchor))
EOF
D="-DSEED=923 -DUPDATE_LIMIT=3000 -DLSTM_NUM_CELLS=256 -DKH_BITLSTM32 -DKH_OBIAS -DKH_OBIAS_CONST_GATE=0.15f"
mkdir -p pgo_data && cp pgo_data_asbuilt/default.profdata pgo_data/
make prof_use CC=clang++-17 CFLAGS_DEFINES="$D" KH_BITLSTM32_ARCHIVE=1 X86V3=1 -j16 > build.log 2>&1 || { tail -30 build.log; exit 1; }
grep -oE 'march=[a-z0-9-]+' build.log | sort | uniq -c
llvm-strip-17 --strip-all cmix
objcopy --remove-section=.comment --remove-section=.note.gnu.property \
        --remove-section=.note.gnu.build-id --remove-section=.note.ABI-tag cmix
upx --version | head -1 | grep -q 'upx 5.1.1'
upx --ultra-brute cmix > upx.log 2>&1
mv cmix cmix_orig
mkdir -p run && cd run && cp ../cmix_orig .
./cmix_orig -c ../dictionary/english.dic ./comp_dict > /dev/null
./cmix_orig -c ../src/readalike_prepr/data/new_article_order ./comp_order > /dev/null
./cmix_orig -h "$(wc -c < comp_dict)" "$(wc -c < comp_order)" 0 > /dev/null
cat cmix_orig comp_dict comp_order header.dat > cmix && chmod +x cmix
rm -f ppm.temp
cp ../models/bitlstm32/refit_golden256_fp16.blob ./head.blob
echo "a07a700d8b98c57d2a774305a3aa3a2f  head.blob" | md5sum -c -
ls -l cmix cmix_orig comp_dict comp_order header.dat head.blob
md5sum cmix comp_dict comp_order
