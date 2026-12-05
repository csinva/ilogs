"""Decision table for the learned-segmentation probe (sweeps/s_lbpe.txt): nats per reference symbol = eval_nats / 29,321,929
(data-5's symbol count, same text in every arm) + the dictionary cost (meta.json dict_nats_equiv), against the wrt control.
Pass: mean better by >= 0.0124 (1 MB of S at pass-through 0.76) and by > 2 seed sd (the larger of the arm's and the control's).
usage: python lbpe_collect.py [results/scratch.jsonl]"""
import json, os, sys, collections, statistics as st
R = '/data20/chandan.singh/hutter'; N_REF = 29321929
f = sys.argv[1] if len(sys.argv) > 1 else '/data/chandan.singh/misc/ilogs/research/hutter_prize/results/scratch.jsonl'
runs = collections.defaultdict(dict); data = {}
for l in open(f):
    r = json.loads(l); name = os.path.basename(r['out'].rstrip('/'))
    if name.startswith('lbpe_'): arm, seed = name[5:].rsplit('_s', 1); runs[arm][seed] = r['eval_nats'] / N_REF; data[arm] = r['data']  # last line per run wins
sd = lambda v: st.stdev(v) if len(v) > 1 else float('nan')
if 'wrt' not in runs: sys.exit('no wrt control yet')
c = list(runs['wrt'].values()); cm, cs = st.mean(c), sd(c)
print(f'control wrt: {cm:.4f} (sd {cs:.4f}, n {len(c)}); data-5 byte controls of s_tok were 1.0383 (sd 0.0027)')
print('arm    n  nats/ref sym  sd      +dict     diff vs wrt  MB of S   verdict')
for arm, d in runs.items():
    if arm == 'wrt': continue
    v = list(d.values()); m = st.mean(v); dc = json.load(open(f'{data[arm]}/meta.json'))['dict_nats_equiv']; diff = m + dc - cm
    s = max(x for x in (sd(v), cs) if x == x) if len(c) > 1 else float('nan')
    ok = diff <= -0.0124 and (-diff > 2 * s)
    print(f'{arm:6s} {len(v)}  {m:.4f}        {sd(v):.4f}  {dc:+.5f}  {diff:+.4f}      {diff / 0.0124:+.2f}    {"PASS" if ok else "fail"}')
