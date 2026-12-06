#!/usr/bin/env python3
"""Benchmark inputs for `cmix -n`: a prefix of the stream that `cmix -e` feeds the predictor for enwik9, built like
scripts/v1/roundtrip_small.sh (vocabulary and token indices as in enwik9; see that script's header), for any target size,
plus (--probs) a transformer-probability file for `--load-transformer-probs` runs of the same input (cmix without PPMd
and transformer). The probability rows are the ones of an existing whole-stream file shifted by the 5 header tokens;
they are valid distributions but only approximately aligned, which is all a timing / A-B identity run needs.
usage: make_input.py TARGET_BYTES OUT [--probs OUT.f16]"""
import argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('target', type=int); ap.add_argument('out'); ap.add_argument('--probs')
ap.add_argument('--src', default='/data20/chandan.singh/hutter/replay/6mq4_v2/enwik9.comp.cmix.temp')
ap.add_argument('--src-probs', default='/data20/chandan.singh/hutter/probs/6mq4.v2.f16')
a = ap.parse_args()
s = np.memmap(a.src, np.uint8, 'r'); v = np.nonzero(np.bincount(s, minlength=256))[0].astype(np.uint8)
assert len(v) == 205 and v[0] == 3
ok = set(v[1:].tolist()) | {0}
L = a.target
while not all(b in ok for b in L.to_bytes(4, 'big')): L -= 1   # the 4 length bytes of the -n header must be in the vocabulary
assert 3 not in s[:L - 204]
open(a.out, 'wb').write(s[:L - 204].tobytes() + v[1:].tobytes())
print('input bytes', L)
if a.probs:
    p = np.memmap(a.src_probs, np.float16, 'r').reshape(-1, 205)
    with open(a.probs, 'wb') as f:
        f.write(np.full((5, 205), 1 / 205, np.float16).tobytes())
        for i in range(0, L, 1 << 16): f.write(p[i:min(L, i + (1 << 16))].tobytes())
    print('probs rows', L + 5)
