#!/bin/bash
# Bitwise inference check of the v1 weights with the optimized C++ transformer cmix links (TransformerOpt), on the
# cpp_check test set (256 enwik9 articles, 736,991 predicted tokens, real PPMd priors). Every step's 205 fp32
# probabilities and 205 fp32 logits are hashed. Pairs: upstream decoder + stock-coded export of fp32bf16.tch (the
# checkpoint before the rewrite and the new coder), v1 decoder + v1.tfwc2, upstream decoder + q02_base (differs: bf16).
# About 5 min on 3 cores. Output: $V1/check/infer_result.txt
V1=${V1:-/data20/chandan.singh/hutter/build/v1}; D=/data20/chandan.singh/hutter/cpp_check/data-5_k256; B=$V1/check/bin; W=$V1/weights; O=$V1/check/infer; mkdir -p $O
run() { $B/$2 $W/$3 $D 100000000 /dev/fd/3 3> >(sha256sum > $O/$1.sha256) > $O/$1.log 2>&1; }
run orig_bf16_base dump_probs_orig bf16_base.tfwc2 &
run v1             dump_probs_v1   v1.tfwc2 &
run orig_q02_base  dump_probs_orig q02_base.tfwc2 &
wait; sleep 2
{ cat $O/*.log; for f in $O/*.sha256; do echo "$(basename $f) $(cat $f)"; done; } | tee $V1/check/infer_result.txt
[ "$(cat $O/v1.sha256)" = "$(cat $O/orig_bf16_base.sha256)" ] && echo "PASS: v1 == fp32bf16 export, all probabilities and logits byte-identical" | tee -a $V1/check/infer_result.txt
