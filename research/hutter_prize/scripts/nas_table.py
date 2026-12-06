"""Net change of S per arm of an architecture sweep, against the mean of the base12 seeds (reads results only, no GPU).

Inputs: results/scratch.jsonl (train_scratch.py RESULT lines; the last line per run name wins; nats_per_token is the
whole-stream evaluation of the 16-epoch bf16 model) and, for the CPU column, results/nas_cost.json (nas_cost.py).
Per arm, against the mean of the baseline runs (--base, default W16_base12_s0-s2 plus N16_base12_s3 when it is there):
  code MB   = d nats/token x 586.46M tokens / ln 2 / 8 / 1e6 x 0.76 (pass-through, provisional)
  weight MB = d params x 0.47 B x 2 copies / 1e6        (params_total of the run itself)
  net MB    = code + weight (negative = smaller S)
  z         = net MB / (seed sd in MB x sqrt(1 + 1/n_base)): one arm against the mean of n_base seeds. The sd is the
              sample sd of the baseline runs, floored at 0.0016 nats/token (s06).
  verdict   = 'replicate' if net <= -0.15 MB and CPU <= 1.33x; 'cpu' if it only fails the CPU ceiling; else '-'
Risks of this proxy are listed in notes/nas_plan.md (16 epochs against the record's 320, bf16 against int4).
Run: python scripts/nas_table.py research/hutter_prize/sweeps/n01.txt [more sweep files or run names] [--json out.json]
"""
import argparse, json, math, os, statistics

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENS, PASS, B_PER_PARAM, SD_FLOOR, CPU_CEIL, GO_MB = 586.46e6, 0.76, 0.47 * 2, 0.0016, 1.33, -0.15
MB_PER_NAT = TOKENS / math.log(2) / 8 / 1e6 * PASS


def load_runs():
    runs = {}
    for l in open(f'{H}/results/scratch.jsonl'):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        runs[os.path.basename(d['out'].rstrip('/'))] = d
    return runs


def names_of(args):
    out = []
    for a in args:
        if os.path.exists(a):
            out += [l.split('\t')[0] for l in open(a) if l.strip() and not l.startswith('#')]
        else:
            out.append(a)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('arms', nargs='+', help='sweep files and / or run names')
    p.add_argument('--base', default='W16_base12_s0,W16_base12_s1,W16_base12_s2,N16_base12_s3')
    p.add_argument('--json', default='')
    a = p.parse_args()
    runs = load_runs()
    cost = json.load(open(f'{H}/results/nas_cost.json')) if os.path.exists(f'{H}/results/nas_cost.json') else {}
    base = [runs[n] for n in a.base.split(',') if n in runs]
    assert len(base) >= 2, 'need at least 2 baseline runs in results/scratch.jsonl'
    assert len({b['params_total'] for b in base}) == 1 and len({(b['epochs'], b['data']) for b in base}) == 1, 'baselines differ'
    b_nats = statistics.mean(b['nats_per_token'] for b in base)
    sd = max(statistics.stdev(b['nats_per_token'] for b in base), SD_FLOOR)
    se_mb = sd * MB_PER_NAT * math.sqrt(1 + 1 / len(base))
    print(f"baseline: {len(base)} runs, mean {b_nats:.5f} nats/token, sd used {sd:.4f} ({sd * MB_PER_NAT:.2f} MB); "
          f"1 MB of S = {1 / MB_PER_NAT:.4f} nats/token; one arm against the mean: se {se_mb:.2f} MB")
    rows = []
    for n in names_of(a.arms):
        if n not in runs:
            rows.append(dict(name=n, missing=True)); continue
        r = runs[n]
        same = (r['epochs'], r['data']) == (base[0]['epochs'], base[0]['data'])
        dn = r['nats_per_token'] - b_nats
        dp = r['params_total'] - base[0]['params_total']
        code, w = dn * MB_PER_NAT, dp * B_PER_PARAM / 1e6
        cpu = cost.get(n, {}).get('cpu_rel')
        net = code + w
        verdict = '-' if net > GO_MB else 'replicate' if cpu is None or cpu <= CPU_CEIL else 'cpu'
        rows.append(dict(name=n, nats=r['nats_per_token'], d_nats=dn, params=r['params_total'], d_params=dp, code_mb=code,
                         weight_mb=w, net_mb=net, z=net / se_mb, cpu_rel=cpu, macs_rel=cost.get(n, {}).get('macs_rel'),
                         verdict=verdict if same else 'not comparable (epochs / data differ)',
                         h100_h=(r['train_wall_s'] + r['eval_s']) / 3600, mtok_s=r['tokens_per_s'] / 1e6, mfu=r['mfu']))
    print(f"{'arm':18} {'nats/tok':>8} {'d nats':>8} {'d params':>9} {'code MB':>7} {'wt MB':>6} {'net MB':>6} {'z':>5} {'CPU':>5} {'H100 h':>6}  verdict")
    for r in sorted(rows, key=lambda r: r.get('net_mb', 9e9)):
        if r.get('missing'):
            print(f"{r['name']:18} (no result yet)"); continue
        cpu = f"{r['cpu_rel']:4.2f}x" if r['cpu_rel'] is not None else '    ?'
        print(f"{r['name']:18} {r['nats']:8.5f} {r['d_nats']:+8.5f} {r['d_params']:+9,} {r['code_mb']:+7.2f} {r['weight_mb']:+6.2f} "
              f"{r['net_mb']:+6.2f} {r['z']:+5.1f} {cpu} {r['h100_h']:6.2f}  {r['verdict']}")
    if a.json:
        json.dump(dict(base_nats=b_nats, sd=sd, rows=rows), open(a.json, 'w'), indent=1)
