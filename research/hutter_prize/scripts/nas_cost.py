"""Parameters and CPU cost of every arm of an architecture sweep, before anything is trained (CPU only, about 1 min).

For each line of the sweep file ("name<TAB>train_scratch.py args") the model is built on the CPU from the recipe config
with the line's --set and --mlp-widths (so a config that cannot be built fails here, not on a GPU), and compared with
the record's architecture (training_recipes.train_6m = W16_base12):
  d params, weight MB = d params x 0.47 B (int4 code entropy 3.79 bits) x 2 copies / 1e6
  MACs/token and estimated transformer CPU time relative to the record (nas_arch.cpu_cost; ceiling about 1.33x)
  break-even nats/token = -weight MB x 0.0124 (the code gain that pays for the weights at pass-through 0.76)
Prints a table and merges the rows into results/nas_cost.json (read by nas_table.py). Lines with quantizer --set values
are skipped. Run from the upstream work dir:
  cd /data20/chandan.singh/hutter/train/fx2-cmix-T && CUDA_VISIBLE_DEVICES= /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python \
    /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/nas_cost.py /data/chandan.singh/misc/ilogs/research/hutter_prize/sweeps/n01.txt
"""
import argparse, dataclasses, json, os, shlex, sys, warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nas_arch
from pysrc.model import Transformer

B_PER_PARAM = 0.47 * 2          # int4 entropy-coded, two copies in S
NATS_PER_MB = 0.0124            # 1 MB of S in nats/token of transformer loss at pass-through 0.76
CPU_CEIL = 1.33
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'nas_cost.json')


def arm_cost(cfg0, argstr):
    a = argparse.ArgumentParser()
    a.add_argument('--set', action='append', default=[]); a.add_argument('--mlp-widths', default='')
    ns, _ = a.parse_known_args(shlex.split(argstr))
    cfg = dataclasses.replace(cfg0, **{k: eval(v) for k, v in (kv.partition('=')[::2] for kv in ns.set)})
    m = Transformer(cfg)
    if ns.mlp_widths:
        nas_arch.apply_mlp_widths(m, nas_arch.parse_mlp_widths(ns.mlp_widths, cfg.n_layers))
    return dict(nas_arch.cpu_cost(m), layers=cfg.n_layers, mlp_widths=nas_arch.mlp_widths(m))


if __name__ == '__main__':
    cfg0 = nas_arch.cpu_recipe_config()
    ref = arm_cost(cfg0, '')
    rows = {}
    for f in sys.argv[1:]:
        for line in open(f):
            name, _, a = line.rstrip('\n').partition('\t')
            if not name or name.startswith('#') or 'quantization=' in a:
                continue
            c = arm_cost(cfg0, a)
            dp = c['params'] - ref['params']
            rows[name] = dict(c, d_params=dp, weight_mb=dp * B_PER_PARAM / 1e6, macs_rel=c['macs'] / ref['macs'],
                              cpu_rel=c['cycles'] / ref['cycles'], breakeven_nats=-dp * B_PER_PARAM / 1e6 * NATS_PER_MB)
    print(f"record: {ref['params']:,} params, {ref['macs'] / 1e6:.2f}M MACs/token, {ref['cycles'] / 1e3:.0f}k cycles/token")
    print(f"{'arm':18} {'layers':>6} {'params':>10} {'d params':>9} {'wt MB':>6} {'MACs':>5} {'CPU':>5} {'break-even d nats':>17}")
    for n, r in rows.items():
        print(f"{n:18} {r['layers']:6d} {r['params']:10,} {r['d_params']:+9,} {r['weight_mb']:+6.2f} {r['macs_rel']:4.2f}x "
              f"{r['cpu_rel']:4.2f}x{'!' if r['cpu_rel'] > CPU_CEIL else ' '} {r['breakeven_nats']:+17.4f}")
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old.update(rows)
    json.dump(old, open(OUT, 'w'), indent=1)
    print('wrote', OUT)
