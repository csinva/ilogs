#!/bin/bash
# Bitwise inference comparison with the optimized C++ transformer cmix links (TransformerOpt), on real enwik9 article
# tokens + PPMd priors (cpp_check test set: 256 articles, 737,247 tokens). Every step's 205 fp32 probabilities and 205
# fp32 logits are hashed (all tokens) and, for the first 100k tokens, written to files and byte-compared.
cd "$(dirname "$0")"; D=/data20/chandan.singh/hutter/cpp_check/data-5_k256; B=cpp_infer/bin; O=out; mkdir -p $O/infer
run() { # name binary weights
  $B/$2 $O/$3 $D 100000000 /dev/fd/3 3> >(sha256sum > $O/infer/$1.sha256) > $O/infer/$1.log 2>&1
}
run orig_base dump_probs_orig base.tfwc2 &
run new_base  dump_probs_new  base.tfwc2 &
run orig_c1   dump_probs_orig c1.tfwc2 &
run new_c1    dump_probs_new  c1.tfwc2 &
run new_c2    dump_probs_new  c2.tfwc2 &
$B/dump_probs_orig $O/base.tfwc2 $D 100000 $O/infer/orig_base_100k.f32 > /dev/null &
$B/dump_probs_new  $O/c2.tfwc2   $D 100000 $O/infer/new_c2_100k.f32 > /dev/null &
wait; sleep 2
cat $O/infer/*.log; for f in $O/infer/*.sha256; do echo "$f $(cat $f)"; done
cmp $O/infer/orig_base_100k.f32 $O/infer/new_c2_100k.f32 && echo "cmp: first 100000 steps byte-identical ($(stat -c %s $O/infer/new_c2_100k.f32) bytes)"
sha256sum $O/infer/*_100k.f32; rm -f $O/infer/*_100k.f32
