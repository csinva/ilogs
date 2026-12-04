"""Score from-scratch data-5 runs (runs/scratch/*/result.json) in full-contest terms against a reference run.

Cost model (assumes the per-token change on data-5 carries over to the whole stream):
  code bytes   = delta nats/token x 586,215,593 predicted tokens / ln 2 / 8
  weight bytes = delta unique parameters x 0.5 B (int4, as the shipped 2,930,652-byte file for 5.9M parameters)
                 x 2 (the weights are in both the compressor and the self-extracting archive)
  CPU          = layer evaluations / 12 (transformer time relative to the record; the record's 37 h run fits a
                 ~50 h limit with the transformer at ~75% of the time, so about 1.4x is the ceiling)
  net          = code + weight bytes (negative = smaller S)
Run: python score_scratch.py [--ref base12] [--json out.json] [names...]
"""
import argparse, glob, json, math, os

FULL_PRED = 586_215_331  # predicted tokens of the whole stream (eval job 2649802)
CPU_LIMIT = 1.4
R = '/data20/chandan.singh/hutter/runs/scratch'


def load():
    out = {}
    for f in glob.glob(f'{R}/*/result.json'):
        r = json.load(open(f))
        out[os.path.basename(os.path.dirname(f))] = r
    return out


def score(runs, ref):
    b = runs[ref]
    rows = []
    for n, r in sorted(runs.items(), key=lambda t: t[1]['nats_per_token']):
        dn = r['nats_per_token'] - b['nats_per_token']
        code = dn * FULL_PRED / math.log(2) / 8
        w = (r['params_total'] - b['params_total']) * 0.5 * 2
        cpu = r['layer_evals'] / 12
        rows.append(dict(name=n, epochs=r['epochs'], nats=r['nats_per_token'], d_nats=dn, params=r['params_total'],
                         code_mb=code / 1e6, weight_mb=w / 1e6, net_mb=(code + w) / 1e6, cpu=cpu, fits=cpu <= CPU_LIMIT,
                         mtok_s=r['tokens_per_s'] / 1e6, mfu=r['mfu'], wall_min=r['train_wall_s'] / 60))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ref', default='base12')
    p.add_argument('--json', default='')
    p.add_argument('names', nargs='*')
    a = p.parse_args()
    runs = load()
    if a.names:
        runs = {k: v for k, v in runs.items() if k in a.names or k == a.ref}
    rows = score(runs, a.ref)
    print(f"{'run':16} {'ep':>4} {'nats/tok':>9} {'d':>8} {'params':>9} {'code MB':>8} {'wt MB':>7} {'net MB':>7} {'cpu':>5} {'Mtok/s':>6} {'MFU%':>5} {'min':>5}")
    for r in rows:
        print(f"{r['name']:16} {r['epochs']:>4g} {r['nats']:9.4f} {r['d_nats']:+8.4f} {r['params']:9,} {r['code_mb']:+8.2f} "
              f"{r['weight_mb']:+7.2f} {r['net_mb']:+7.2f} {r['cpu']:4.2f}{'' if r['fits'] else '!'} {r['mtok_s']:6.2f} "
              f"{100*r['mfu']:5.1f} {r['wall_min']:5.1f}")
    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)
