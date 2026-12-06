#!/bin/bash
# Assemble the self-extracting compressor of a build_variant.sh variant that has patches/dict_tf.patch, and test both
# self-extraction paths. usage: assemble.sh <variant>
#  run/: cmix_orig (upx 5.1.1 --ultra-brute), comp_dict (cmix -n english.dic.tfin --transformer), comp_order (cmix -c),
#        comp_tfweights (v1.tfwc2), header.dat, cmix
#  test_e/: ./cmix -e enwik9, killed once the predictor starts; .dict, .new_article_order, .tfweights and .ready4cmix
#        must equal the record run's files (train_data/ppmd_run)
#  test_d/: a mock archive9 (decoder + comp_dict + weights + 64 junk bytes + header); the dictionary must be extracted
#        and verified before the (expected) failure on the junk payload
H=/data20/chandan.singh/hutter; X=$H/build/exact; D=$X/var/$1; REF=$H/train_data/ppmd_run; W=$H/build/v1/weights/v1.tfwc2
[ -f $X/tfdict/english.dic.tfin ] || /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python $(dirname $0)/make_dict_tfin.py $X/tfdict/english.dic.tfin
mkdir -p $D/run $D/test_e $D/test_d; cd $D/run || exit 1
cp ../cmix.ub cmix_orig
( ./cmix_orig -n $X/tfdict/english.dic.tfin comp_dict --transformer $W > dict.log 2>&1 ) &
( mkdir -p o && cd o && ../cmix_orig -c $H/build/v1/src_tree/src/readalike_prepr/data/new_article_order ../comp_order > ../order.log 2>&1; rm -f ppm.temp ) &
wait; rm -f ppm.temp *.temp; rmdir o 2>/dev/null
cp $W comp_tfweights
./cmix_orig -h $(stat -c %s comp_dict) $(stat -c %s comp_order) 0 $(stat -c %s comp_tfweights) > /dev/null
cat cmix_orig comp_dict comp_order comp_tfweights header.dat > cmix; chmod +x cmix
echo "parts: $(stat -c '%n %s' cmix_orig comp_dict comp_order comp_tfweights header.dat cmix | tr '\n' ' ')" | tee ../assemble.txt
# compressor self-extraction + preprocessing
cd $D/test_e; cp ../run/cmix ./cmix
( ./cmix -e $H/enwik9/enwik9 out > e.log 2>&1 & echo $! > pid )
for i in $(seq 1 240); do sleep 15; [ -f out.cmix.temp ] && break; kill -0 $(cat pid) 2>/dev/null || break; done
sleep 20; kill $(cat pid) 2>/dev/null; pkill -P $(cat pid) 2>/dev/null
for f in .dict .new_article_order .tfweights .ready4cmix; do
  r=$REF/$f; [ $f = .tfweights ] && r=$W
  cmp -s $f $r && echo "test_e $f identical to the reference ($(stat -c %s $f) B)" || echo "test_e $f DIFFERS"
done | tee -a ../assemble.txt
rm -f ppm.temp .main* .ready4cmix un1 out* 
# decompressor self-extraction
cd $D/test_d; head -c 64 /dev/urandom > junk
printf '' > hdr; ../run/cmix_orig -h $(stat -c %s ../run/comp_dict) 0 64 $(stat -c %s ../run/comp_tfweights) > /dev/null
cat ../run/cmix_orig ../run/comp_dict ../run/comp_tfweights junk header.dat > archive9; chmod +x archive9
timeout 900 ./archive9 > d.log 2>&1
cmp -s .dict $REF/.dict && grep -q "Running cmix decompression" d.log && echo "test_d dictionary extracted and verified by archive9 ($(stat -c %s .dict) B)" | tee -a ../assemble.txt || echo "test_d FAILED" | tee -a ../assemble.txt
rm -f ppm.temp
