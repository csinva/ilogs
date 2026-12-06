#!/bin/bash
# Writes the two patch files from the build trees (sources only):
#   track_a.patch       build/v1/src_tree    -> build/speed/src_tree        (submission candidate, exact, small)
#   eval/track_b.patch  build/speed/src_tree -> build/speed_eval/src_tree   (eval only, never part of a submission)
B=/data20/chandan.singh/hutter/build; S=$(dirname $(realpath $0))
d() { ( cd $B && diff -ruN -x '*.prepipe' -x '*.o' $1/src $2/src; diff -u $1/makefile $2/makefile ); }
d v1/src_tree speed/src_tree > $S/track_a.patch
d speed/src_tree speed_eval/src_tree > $S/eval/track_b.patch
wc -l $S/track_a.patch $S/eval/track_b.patch
