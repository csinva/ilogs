"""Loss of the transformer by position inside the article, within articles of the same length class (so early and late
positions come from the same articles), from score_model.py --save-token-nats. Upper bound for what context from earlier
articles could gain: the excess of early positions over the article's late-position (window-full) level.
Run: python position_loss.py TOKEN_NATS.f32 DATA_DIR"""
import json, sys
import numpy as np
nats = np.fromfile(sys.argv[1], np.float32)
starts = np.fromfile(f'{sys.argv[2]}/article-boundaries.int32', np.int32).astype(np.int64)
starts = np.unique(np.append(starts, len(nats)))
lens = np.diff(starts)
pos = np.arange(len(nats)) - np.repeat(starts[:-1], lens)
E = [1, 32, 128, 256, 512, 1024, 2048, 4096]
out = {}
for lo, hi in [(1024, 2048), (2048, 4096), (4096, 1 << 30)]:
    sel = np.repeat((lens >= lo) & (lens < hi), lens)
    row = {}
    for a, b in zip(E[:-1], E[1:]):
        m = sel & (pos >= a) & (pos < b)
        if m.any():
            row[f'{a}-{b}'] = round(float(nats[m].mean()), 4)
    m = sel & (pos >= 1024) & (pos < lo)
    row['plateau(1024..len)'] = round(float(nats[m].mean()), 4) if m.any() else None
    out[f'articles {lo}-{hi}'] = row
# total excess over plateau for tokens at position < 1024, using each length class's plateau (only classes >= 2048)
tot_excess = 0.0
for lo, hi in [(2048, 4096), (4096, 1 << 30)]:
    sel = np.repeat((lens >= lo) & (lens < hi), lens)
    plat = nats[sel & (pos >= 1024)].mean()
    early = sel & (pos >= 1) & (pos < 1024)
    tot_excess += float((nats[early] - plat).clip(min=0).sum() if False else (nats[early] - plat).sum())
out['excess nats at pos<1024 over plateau, articles >= 2048 tokens'] = tot_excess
out['as MB'] = tot_excess / np.log(2) / 8 / 1e6
print(json.dumps(out, indent=1))
