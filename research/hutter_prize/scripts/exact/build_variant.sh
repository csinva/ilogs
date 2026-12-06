#!/bin/bash
# Build a variant of the v1 tree with extra compile / link flags and an optional source patch, pack it, and check that it
# still writes byte-identical output. Never touches build/v1 or the record tree.
# usage: build_variant.sh <name> [-c "extra cflags (cmix part)"] [-t "extra cflags (transformer part)"] [-l "extra link flags"] [-p patch.diff] [-n (no verify)]
# out: /data20/chandan.singh/hutter/build/exact/var/<name>/{cmix.unpacked,cmix.ub (upx 5.1.1 --ultra-brute),cmix.ucl (record's upx-ucl -9),result.txt}
# verify: (1) cmix -c english.dic == v1 comp_dict (cmix + LSTM path); (2) cmix -n on the 0.8 MB stream prefix of scripts/v1/roundtrip_small.sh
#         with --transformer v1.tfwc2 == the v1 binary's out.cmix (cmix + transformer path), then -d restores the input.
H=/data20/chandan.singh/hutter; X=$H/build/exact; export PATH=$H/toolchain/bin:$PATH
name=$1; shift; EC=""; ET=""; EL=""; PATCHES=(); VERIFY=1
while getopts "c:t:l:p:n" o; do case $o in c) EC=$OPTARG;; t) ET=$OPTARG;; l) EL=$OPTARG;; p) PATCHES+=("$OPTARG");; n) VERIFY=0;; esac; done
D=$X/var/$name; mkdir -p $D; rsync -a --delete --exclude run --exclude pgo_data --exclude '*.o' --exclude 'cmix*' --exclude 'models/*.tch' --exclude build.log --exclude progress.log $H/build/v1/src_tree/ $D/tree/
cd $D/tree || exit 1
for p in "${PATCHES[@]}"; do patch -p1 -s < "$p" || { echo "patch $p failed"; exit 1; }; done
# flag hooks: EXTRA_C for the cmix objects, EXTRA_T for the transformer objects, EXTRA_L for the link
sed -i 's|^CPPFLAGS_PART-THAT-SHOULD-BE-FAST += \$(ARCHFLAGS)|CPPFLAGS_PART-THAT-SHOULD-BE-FAST += $(ARCHFLAGS) $(EXTRA_C)|; s|^CPPFLAGS_TRANSFORMER += \$(ARCHFLAGS)|CPPFLAGS_TRANSFORMER += $(ARCHFLAGS) $(EXTRA_T)|; s|^LFLAGS := -m64 -Wl,--gc-sections -std=c++17|LFLAGS := -m64 -Wl,--gc-sections -std=c++17 $(EXTRA_L)|' makefile
sed -i 's|make CFLAGS_DEFINES="\$CFLAGS_DEFINES"|make CFLAGS_DEFINES="$CFLAGS_DEFINES" EXTRA_C="$EXTRA_C" EXTRA_T="$EXTRA_T" EXTRA_L="$EXTRA_L"|; s|^ upx-ucl -9 cmix|cp cmix ../cmix.unpacked; exit 0|' build_and_construct_comp.sh
EXTRA_C="$EC" EXTRA_T="$ET" EXTRA_L="$EL" TFWEIGHTS=v1.tfwc2 bash ./build_and_construct_comp.sh > ../build.log 2>&1 || { echo "BUILD FAILED, see $D/build.log"; tail -5 ../build.log | cut -c1-300; exit 1; }
cd $D; cp cmix.unpacked cmix.ub; upx --ultra-brute -qq cmix.ub > /dev/null; cp cmix.unpacked cmix.ucl; upx-ucl -9 -qq cmix.ucl > /dev/null
R="$name: unpacked $(stat -c %s cmix.unpacked) upx-ucl-9 $(stat -c %s cmix.ucl) ultra-brute $(stat -c %s cmix.ub) | c='$EC' t='$ET' l='$EL' p='${PATCHES[*]}'"
if [ $VERIFY = 1 ]; then
  rm -rf v1 v2; mkdir -p v1 v2
  ( cd v1 && ../cmix.ub -c $H/build/v1/src_tree/dictionary/english.dic out > log 2>&1 ) &
  ( cd v2 && ../cmix.ub -n $H/build/v1/roundtrip_small/in out.cmix --transformer $H/build/v1/weights/v1.tfwc2 > c.log 2>&1 && ../cmix.ub -d out.cmix back --transformer $H/build/v1/weights/v1.tfwc2 > d.log 2>&1 ) &
  wait
  cmp -s v1/out $H/build/v1/src_tree/run/comp_dict && R="$R | dict OK" || R="$R | dict DIFFERS ($(stat -c %s v1/out 2>/dev/null))"
  cmp -s v2/out.cmix $H/build/v1/roundtrip_small/c_v1/out.cmix && R="$R | stream prefix OK" || R="$R | stream prefix DIFFERS ($(stat -c %s v2/out.cmix 2>/dev/null))"
  cmp -s v2/back $H/build/v1/roundtrip_small/in && R="$R | roundtrip OK" || R="$R | roundtrip FAIL"
  rm -f v1/ppm.temp v2/ppm.temp v1/*.temp v2/*.temp
fi
echo "$R" | tee result.txt
