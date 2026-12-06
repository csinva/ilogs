"""Table of the stage A per-cluster delta runs (results/clus.jsonl, written by sweeps c01a / c01b / c01c).

Per run: the subset it was fitted to, trained parameters and their bytes as a per-cluster delta (x2 copies), nats/token
on the subset before and after (paired, same process), the gain, the gain of the whole-stream control on the same
subset (best W run of the same prefix, floored at 0: what more training of the shared model gives for free), and
  need   = gain that pays for the delta if the whole stream were tiled with such clusters
           = delta bytes / (subset share x 1e6) x 0.0124 nats/token
  net MB = delta bytes / share / 1e6 - (gain - control gain) / 0.0124   (negative = S shrinks)
Only the best learning rate per (subset, arm) is shown unless --all.
Run:  python clus_table.py [--all] [--results PATH]
"""
import argparse, json, os, re

p = argparse.ArgumentParser()
p.add_argument('--results', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'clus.jsonl'))
p.add_argument('--all', action='store_true')
args = p.parse_args()
STREAM, PER_MB = 586215331, 0.0124
runs = {}
for l in open(args.results):
    r = json.loads(l)
    if 'gain' in r:
        runs[os.path.basename(r['out'])] = r  # a rerun replaces the earlier line
ctrl = {}  # prefix -> subset -> best control gain
for n, r in runs.items():
    m = re.match(r'(c01q?)_W\d+_', n)
    if m:
        for s, g in r['gain'].items():
            ctrl.setdefault(m.group(1), {})[s] = max(ctrl.get(m.group(1), {}).get(s, 0.0), g)
rows = []
for n, r in runs.items():
    m = re.match(r'(c01q?)_([a-z0-9]+)_([a-z0-9]+)_(lr\w+)$', n)
    if not m or '_W' in n:
        continue
    pre, sub, arm, lr = m.groups()
    s0 = next(iter(r['evals']))
    share = r['evals'][s0]['tokens'] / STREAM
    g, gc = r['gain'][s0], ctrl.get(pre, {}).get(s0, 0.0)
    need = r['delta_bytes'] / share / 1e6 * PER_MB
    rows.append(dict(pre=pre, sub=sub, arm=arm, lr=lr, params=r['trainable_params'], kb=r['delta_bytes'] / 1e3, share=share,
                     init=r['evals_init'][s0]['nats_per_token'], final=r['evals'][s0]['nats_per_token'], gain=g, ctrl=gc, need=need,
                     net=r['delta_bytes'] / share / 1e6 - (g - gc) / PER_MB, steps=r.get('steps', 0), min=r.get('train_wall_s', 0) / 60))
if not args.all:
    best = {}
    for x in rows:
        k = (x['pre'], x['sub'], x['arm'])
        if k not in best or x['gain'] > best[k]['gain']:
            best[k] = x
    rows = list(best.values())
rows.sort(key=lambda x: (x['pre'], x['sub'], x['kb']))
print(f"{'run':30} {'params':>8} {'KB of S':>7} {'share':>6} {'init':>8} {'final':>8} {'gain':>8} {'ctrl':>7} {'need':>7} {'net MB':>8} {'steps':>5} {'min':>4}")
for x in rows:
    print(f"{x['pre'] + '_' + x['sub'] + '_' + x['arm'] + '_' + x['lr']:30} {x['params']:8d} {x['kb']:7.1f} {x['share']:6.3f} {x['init']:8.5f} {x['final']:8.5f} "
          f"{x['gain']:+8.5f} {x['ctrl']:+7.4f} {x['need']:7.4f} {x['net']:+8.2f} {x['steps']:5d} {x['min']:4.0f}")
for pre, c in ctrl.items():
    print(f'{pre} whole-stream control, best gain per subset:', {k: round(v, 5) for k, v in c.items()})
