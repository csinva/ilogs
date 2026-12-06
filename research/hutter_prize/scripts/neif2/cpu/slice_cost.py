"""Coded bytes of stream slices for several cost-dump runs, as deltas against a control run.
usage: slice_cost.py <control run> <run> ... [--slice a:b ...]  (run = dir with cost.f32; default slices 21.0-24.75M,
24.75-28.5M).  Extrapolation to the full file: delta / control slice cost * 82.55 MB (coded text body, overview Sec. 2)."""
import sys, os, json, numpy as np
args = [a for a in sys.argv[1:] if not a.startswith('--')]
sl = [tuple(int(float(x) * 1e6) for x in a.split('=')[1].split(':')) for a in sys.argv[1:] if a.startswith('--slice=')] \
     or [(21000000, 24750000), (24750000, 28500000)]
BODY = 82.549e6
def load(r):
    return np.fromfile(r + '/cost.f32', np.float32).astype(np.float64)
ctl = load(args[0]); out = {}
for r in args:
    c = load(r) if r != args[0] else ctl
    row = {}
    for a, b in sl:
        if len(c) < b or len(ctl) < b: continue
        cc = ctl[a:b].sum() / 8; x = c[a:b].sum() / 8
        row['%g-%gM' % (a / 1e6, b / 1e6)] = dict(coded=round(x), delta=round(x - cc), pct=round(100 * (x - cc) / cc, 3),
                                                 full_file_KB=round((x - cc) / cc * BODY / 1e3, 1))
    pre = min(len(c), len(ctl), sl[0][0])
    row['prefix_equal'] = bool(np.array_equal(c[:pre], ctl[:pre]))
    out[os.path.basename(r)] = row
    print(os.path.basename(r), json.dumps(row))
