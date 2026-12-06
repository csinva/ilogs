"""Input for coding the dictionary with the transformer (patches/dict_tf.patch): english.dic, then newlines until the
4 length bytes of cmix -n's segment header are all in the enwik9 vocabulary, then one copy of each of the 204 vocabulary
bytes other than byte 3 (cmix needs the full 205-symbol vocabulary so that every byte keeps its enwik9 token index;
same construction as scripts/v1/roundtrip_small.sh). The decoder truncates the result to 411,996 bytes.
usage: make_dict_tfin.py OUT   (vocabulary read from the stream cmix -e feeds the predictor)"""
import sys, numpy as np
s = np.memmap('/data20/chandan.singh/hutter/replay/6mq4_v2/enwik9.comp.cmix.temp', np.uint8, 'r')
v = np.nonzero(np.bincount(s, minlength=256))[0].astype(np.uint8); assert len(v) == 205 and v[0] == 3
ok = set(v[1:].tolist()) | {0}; d = open('/data20/chandan.singh/hutter/build/v1/src_tree/dictionary/english.dic', 'rb').read()
assert set(d) <= ok; pad = 0
while not all(b in ok for b in (len(d) + pad + 204).to_bytes(4, 'big')): pad += 1
open(sys.argv[1], 'wb').write(d + b'\n' * pad + v[1:].tobytes()); print('dictionary', len(d), 'padding', pad, 'total', len(d) + pad + 204)
