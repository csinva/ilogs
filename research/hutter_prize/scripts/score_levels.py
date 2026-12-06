"""Net change of S for the level / ternary runs (sweeps/t01*.txt, t02*.txt) against a reference run.

  code MB   = (nats/token - reference) / 0.0124        (1 MB of S per 0.0124 nats/token at the measured pass-through
              0.76; --full-pass uses 0.00946, pass-through 1). data-5 runs: assumes the per-token change carries over.
  weight MB = 2 copies x [1.0093 x (code_bytes - reference) + 2 B x extra scale rows] / 1e6, code_bytes = entropy of the
              deployed codes with one model per level count (qat_levels.level_code_stats; int4_code_bytes for runs
              without it); extra scale rows = 12 x (d_mlp - 768) for a wider MLP.
  CPU       = matmul weights per token relative to the record (limit about 1.4x); the int8 kernels run ternary codes
              unchanged, so a ternary site costs what an int4 site costs.
nats/token: qat runs from results/score.jsonl (tag qat_<name>, the cooldown-recipe score), scratch runs from result.json.
Run: python score_levels.py --ref t01_i4_s0 [--full-pass] NAME [NAME ...]     (NAME may end in * for a prefix)
"""
import argparse, glob, json, os, re

R = '/data20/chandan.singh/hutter/runs'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATMUL = 5_868_864 - 39_360  # weights multiplied per token in the record (the token embedding is a lookup)


def load(name, scores):
    for kind in ('qat', 'scratch'):
        f = f'{R}/{kind}/{name}/result.json'
        if os.path.exists(f):
            r = json.load(open(f))
            s = ' '.join(map(str, r.get('cfg_set', []) + r.get('set', [])))
            d_mlp = int(m.group(1)) if (m := re.search(r'd_mlp=(\d+)', s)) else 768
            nats = scores.get(f'qat_{name}') if kind == 'qat' else r.get('nats_per_token')
            return dict(name=name, kind=kind, nats=nats, code_bytes=r.get('code_bytes', r.get('int4_code_bytes')), d_mlp=d_mlp,
                        groups={L: (g['weights'], g['bits_per_weight'], g['zero_frac']) for L, g in r.get('code_groups', {}).items()},
                        epochs=r.get('epochs'))
    return None


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ref', required=True)
    p.add_argument('--full-pass', action='store_true')
    p.add_argument('names', nargs='+')
    a = p.parse_args()
    scores = {}
    for l in open(f'{HERE}/results/score.jsonl'):
        d = json.loads(l); scores[d['tag']] = d['nats_per_token']
    names = []
    for n in a.names:
        names += sorted({os.path.basename(os.path.dirname(f)) for k in ('qat', 'scratch') for f in glob.glob(f'{R}/{k}/{n[:-1]}*/result.json')}) if n.endswith('*') else [n]
    ref = load(a.ref, scores)
    assert ref and ref['nats'] is not None, f'no result / score for the reference {a.ref}'
    per_mb = 0.00946 if a.full_pass else 0.0124
    print(f'reference {a.ref}: {ref["nats"]:.5f} nats/token, code bytes {ref["code_bytes"]}, 1 MB of S = {per_mb} nats/token')
    print(f'{"run":28s} {"nats/tok":>9s} {"d nats":>8s} {"code MB":>8s} {"weight MB":>9s} {"net MB":>7s} {"CPU":>5s}  levels: weights, bits/weight, zero fraction')
    for n in names:
        r = load(n, scores)
        if r is None or r['nats'] is None:
            print(f'{n:28s} (no result yet)'); continue
        dn = r['nats'] - ref['nats']
        code = dn / per_mb
        w = float('nan')
        if r['code_bytes'] is not None and ref['code_bytes'] is not None:
            w = 2 * (1.0093 * (r['code_bytes'] - ref['code_bytes']) + 2 * 12 * (r['d_mlp'] - ref['d_mlp'])) / 1e6
        cpu = 1 + 12 * 2 * 192 * (r['d_mlp'] - 768) / MATMUL
        g = '; '.join(f'{L}: {v[0]:,}, {v[1]:.3f}, {v[2]:.2f}' for L, v in r['groups'].items())
        print(f'{n:28s} {r["nats"]:9.5f} {dn:+8.5f} {code:+8.2f} {w:+9.2f} {code + w:+7.2f} {cpu:4.2f}x  {g}')
