"""ISBN-10 check digits in the body: nats the shipped transformer spends on the (computable) last character.
Body change, so a transform needs retraining; this is the ceiling of what it could save."""
import re, sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L
raw = open('/data20/chandan.singh/hutter/fail/wrt_full.bin', 'rb').read().translate(L.PERM)
na = np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32', dtype=np.float32, mode='r')
C = L.Codec(L.english(), 'wrt'); key = C.encode(b'ISBN ').translate(L.PERM) if C.encode(b'ISBN ') != b'ISBN ' else b'ISBN '
key = key.rstrip(b' ')
print('ISBN encodes as', key)
n = ok = 0; nats = 0.0; nats_all = 0.0
for m in re.finditer(re.escape(key) + rb'[ :=]*([0-9][0-9\- ]{8,15}[0-9Xx])', raw):
    s = re.sub(rb'[^0-9Xx]', b'', m.group(1))
    if len(s) != 10: continue
    n += 1
    if sum((10 - i) * (10 if c in b'Xx' else c - 48) for i, c in enumerate(s)) % 11: continue
    ok += 1; nats += float(na[m.end(1) - 1 + 6]); nats_all += float(na[m.start(1) + 6: m.end(1) + 6].sum())
print(f'ISBN-10 in stream {n}, valid {ok}; nats on the check character {nats:.0f} = {nats/(8000*np.log(2)):.1f} KB ({nats/max(ok,1):.2f} nats each); whole number {nats_all/(8000*np.log(2)):.1f} KB')
