"""Which of the 44,515 dictionary words never occur as a code in the WRT stream of enwik9?
An unused word can be dropped from the stored dictionary (its slot kept empty so every other code is unchanged) or its
position used freely. Counts codes in fail/wrt_full.bin (PERM undone). Output: build/exact/dict_use.npy (count per word)."""
import re, sys, os, numpy as np, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lbpe'))
import make_lbpe_data as L
raw = open('/data20/chandan.singh/hutter/fail/wrt_full.bin', 'rb').read().translate(L.PERM)
UNIT = re.compile(rb'\x0c.|[\xf0-\xff][\xd0-\xef][\x80-\xcf]|[\xd0-\xff][\x80-\xcf]|[\x80-\xcf]', re.S)
c = collections.Counter(m for m in UNIT.findall(raw) if m[0] != 0x0c)
words = L.english(); cnt = np.zeros(len(words), np.int64)
for k, v in c.items(): cnt[L.uncode(k)] += v
np.save('/data20/chandan.singh/hutter/build/exact/dict_use.npy', cnt)
un = np.nonzero(cnt == 0)[0]
print('words', len(words), 'unused', len(un), 'bytes of unused words (with newline)', sum(len(words[i]) + 1 for i in un), 'used once', int((cnt == 1).sum()), 'used <= 3', int((cnt <= 3).sum()))
print('unused by code length:', collections.Counter(L.clen(int(i)) for i in un))
