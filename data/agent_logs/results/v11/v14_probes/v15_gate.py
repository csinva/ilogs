"""v15 gate (v14.1 + K4 global keys, QAT g=k4): % bits per byte incl. copies, [8K, 32K], vs v14.1 under its own spec.
python v15_gate.py [name=v15] [out.json]      (reads zz15h_<name>, zz15s3_<name>, v15_loghub.json, v15_128k_<name>.json)"""
import json, os, subprocess, sys
D = 'data/agent_logs/results/v11/v14_probes/'; H = 'data/agent_logs/results/heldout/'
L = lambda n: next((json.load(open(d + n + '.json')) for d in (D, H) if os.path.exists(d + n + '.json')), None)
short = lambda s: s.replace('heldout_', '').replace('zbench_', 'z')
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            if s not in x.get(g, {}): continue
            a, b = x[g][s], y[g][s]
            o[short(s)] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2), round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
def bpb(x):
    return {short(s): [round(v['bpb_copies'], 5), round(v['by_position']['bpb_copies'], 5), round(8 / v['bpb_copies'], 3), round(8 / v['by_position']['bpb_copies'], 3)]
            for g in ('sets', 'secondary') for s, v in x.get(g, {}).items()}
name = sys.argv[1] if len(sys.argv) > 1 else 'v15'
x, ref = L('zz15h_' + name), L('zz141h_v141')
res = dict(vs_v141=pct(x, ref), untrained_k4_vs_v141=pct(L('zz15h_v141k4'), ref), vs_v14=pct(x, L('zz14h_v14')), vs_v12_int=pct(x, L('zz14h_v12')), vs_v11_float=pct(x, L('zz14_v11')),
           bpb_8k_32k_ratio_8k_32k=dict(v141=bpb(ref), **{name: bpb(x)}))
if L('zz15s3_' + name):
    res['syslog_subsets_template_overlap_with_new_training_sources_vs_v141'] = {k: v for k, v in pct(L('zz15s3_' + name), L('zz141s3_v141')).items() if k.startswith('syslog_')}
if os.path.exists(D + 'v15_loghub_' + name + '.json'):
    a, b = json.load(open('data/agent_logs/results/v11/v141_loghub.json'))['sets']['v141'], json.load(open(D + 'v15_loghub_' + name + '.json'))['sets'][name]
    res['loghub_bpb_v141_' + name + '_pct'] = {k: [a[k]['bpb_copies'], b[k]['bpb_copies'], round(100 * (b[k]['bpb_copies'] / a[k]['bpb_copies'] - 1), 2)] for k in a}
if os.path.exists(D + f'v15_128k_{name}.json'):
    t = subprocess.run([sys.executable, D + 'v15_128k_table.py', D + 'v15_128k_v141.json', D + 'v15_128k_v141k4.json', D + f'v15_128k_{name}.json'], capture_output=True, text=True).stdout
    res['longseg_128k_bits_pct_vs_v141'] = {r['name']: r for r in map(json.loads, t.splitlines())}
for k, v in res.items():
    print(k); [print('   ', s, a) for s, a in v.items()]
g1 = max(max(v) for s, v in res['vs_v141'].items())
print('worst vs v14.1:', g1, '| pass (<= +0.3):', g1 <= 0.3)
if len(sys.argv) > 2:
    json.dump(dict(note=f'{name}: heldout_eval --qat <v14.1 spec + g=k4>, all rows, bits per minified byte incl. copies, [8K, 32K]; reference = v14.1 under its own spec; '
                        'untrained_k4 = v14.1 weights under the g=k4 spec; 128K = v15_128k.py (first 131,072 residual tokens of the long-segment documents). Gate: every set <= +0.3 vs v14.1',
                   table=res, worst_vs_v141=g1, passed=g1 <= 0.3), open(sys.argv[2], 'w'), indent=1)
