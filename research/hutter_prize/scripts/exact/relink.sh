#!/bin/bash
# Relink the kept LTO objects of build/exact/tree with extra linker flags and report unpacked / packed sizes.
# usage: relink.sh <name> [extra link flags...]   -> build/exact/link/<name>/{cmix.unpacked,cmix.lzma}
H=/data20/chandan.singh/hutter; T=${TREE:-$H/build/exact/tree}; export PATH=$H/toolchain/bin:$PATH
name=$1; shift; D=$H/build/exact/link/$name; mkdir -p $D; cd $T || exit 1
OBJS="bit-context.o bracket-context.o bracket.o byte-mixer.o byte-model.o combined-context.o context-hash.o context-manager.o decoder.o dictionary.o direct-hash.o direct.o encoder.o indirect-hash.o indirect.o interval-hash.o interval.o match.o mixer-input.o mixer.o nonstationary.o fxcmv1.o ppmd.o predictor.o preprocessor.o run-map.o runner.o sigmoid.o sparse.o sse.o tf_weights_io.o tf_weights_io_compressed.o tf_qmat_dense.o tf_qmat_sparse.o tf_attn.o tf_kda.o tf_glue.o tf_arena_build.o tf_model_opt.o"
clang++-17 -m64 -Wl,--gc-sections -std=c++17 -fprofile-use=$T/pgo_data -flto $OBJS -s "$@" -o $D/cmix.unpacked || exit 1
cp $D/cmix.unpacked $D/cmix.lzma; upx ${UPXOPT:---lzma} -qq $D/cmix.lzma > /dev/null
echo "$name: unpacked $(stat -c %s $D/cmix.unpacked) packed(${UPXOPT:---lzma}) $(stat -c %s $D/cmix.lzma) flags: $*"
