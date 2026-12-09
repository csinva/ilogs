"""Fewer-layer arms vs v14.1: % bits per minified byte incl. copies at [8K, 32K] on the gate's held-out sets (heldout_eval --qat <v14.1 spec>,
heldout_sets_ml.json, result files data/agent_logs/results/heldout/zzlyr_<arm>.json; v14.1 = v14_probes/zz141h_v141.json), Loghub files
(lyr_loghub.json from loghub_eval.py, vs v14.1 in the same file) and the projected step speed-up (lyr_speed.json).
python data/agent_logs/results/v11/lyr/lyr_table.py  -> lyr_table.json"""
import json, os
from pathlib import Path
here = Path(__file__).parent; R = here.parents[1]
L = lambda f: json.load(open(f)) if os.path.exists(f) else None  # noqa: E731
ref = L(R / 'v11/v14_probes/zz141h_v141.json')
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            if s in x.get(g, {}):
                a, b = x[g][s], y[g][s]
                o[s.replace('heldout_', '').replace('zbench_', 'z')] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2),
                                                                         round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
lh = L(here / 'lyr_loghub.json'); sp = L(here / 'lyr_speed.json')
out = {}
for f in sorted((R / 'heldout').glob('zzlyr_*.json')):
    n = f.stem[6:]; x = L(f)
    row = dict(layers=x.get('layers'), model=x['model'], vs_v141=pct(x, ref))
    if lh and n in lh['sets'] and 'v141' in lh['sets']:
        a, b = lh['sets'][n], lh['sets']['v141']
        row['loghub_mean_pct'] = round(100 * (sum(a[k]['bpb_copies'] / b[k]['bpb_copies'] for k in b) / len(b) - 1), 2)
    if sp and str(x.get('layers')) in sp['steps']['8192/int8_gb70k']:
        row['speedup'] = {k: sp['steps'][k][str(x['layers'])]['speedup_vs_20'] for k in ('8192/int8_gb70k', '32768/int8_gb70k', '8192/int8_gb7k', '32768/int8_gb7k')}
    out[n] = row
    print(f'{n:14s} L={row["layers"]}', ' '.join(f'{s}={a[0]:+.2f}/{a[1]:+.2f}' for s, a in row['vs_v141'].items()),
          f'loghub={row.get("loghub_mean_pct")}', row.get('speedup', ''))
(here / 'lyr_table.json').write_text(json.dumps(out, indent=1))
