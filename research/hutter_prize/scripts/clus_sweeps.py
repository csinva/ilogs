"""Write the stage A sweep files of the per-cluster delta experiments (sweeps/c01a.txt, c01b.txt, c01c.txt).

Stage A question: does fitting part of the model to a subset of the articles beat the shared model on that subset by
more than the bytes of the fitted part? Every run starts from the shared model, trains on one subset (from
clus_make.py, /data20/chandan.singh/hutter/clus/<subset>.npy) and reports the paired gain on it (--eval-init).
  c01a  bf16 from models/6m.tch: all arms x 2 learning rates on c40 (25M consecutive tokens at 40% of the stream) and
        r25 (25M tokens of random articles), plus the whole-stream controls W* (same steps, scored on every subset)
  c01b  bf16: 4 arms x 2 learning rates on the other subsets (c0, c80, giant, c40s, r5, q2, r146): size and region
  c01c  int4 from baseline v1 (runs/v1/model.tch = q02_e16_lrh + exact symmetry rewrite + fp32 tensors as bf16 + slower
        int4 weight coder; qat_train.py): 5 arms on c40 and r25, plus a whole-stream control. Needs v1 to exist.
c01a / c01b stay on models/6m.tch (bf16): they only measure the mechanism; every int4 arm and stage B start from v1.
Steps: 32 epochs on a 25M-token subset = 763 steps of 2^20 tokens; other subsets get about the same number of steps.
  c01d  (only with --subsets NAME ...) bf16: the c01b arms on further subsets, e.g. k-means clusters from clus_make.py
        (km16_l5_c3) and a random subset of the same size; epochs are set from the manifest to about 763 steps
Run:  python clus_sweeps.py [--subsets NAME ...]   (then launch as in the header of each file)
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--subsets', nargs='*', default=[])
args = ap.parse_args()

C = '/data20/chandan.singh/hutter/clus'
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sweeps')
STEPS_PER_EPOCH = 594.5  # whole stream
EPOCHS = dict(c40=32, r25=32, c0=28, c80=32, giant=26, c40s=128, r5=128, q2=8, r146=8)  # about 763 steps (q2, r146: 1118)
ALL = ['c40', 'r25', 'c0', 'c80', 'giant', 'c40s', 'r5', 'q2', 'r146']
DELTA = 'lora_|delta_bias'
# arm: (extra args, [learning rates])
ARMS = {
    'full': ('', ['1e-4', '4e-4']),
    'mlp1': (r"--train-only 'blocks\.5\.mlp\.'", ['1e-4', '4e-4']),
    'emb': (r"--train-only '^(embedding|unembedding)\.weight'", ['1e-4', '4e-4']),
    'gains': (r"--train-only 'coefficient|skip_connection|dt_bias|log_baseline|fused_norm_gate'", ['5e-4', '2e-3']),
    'lora16': (rf"--delta 'mlp\.(up|down)$:lora=16' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'lora4': (rf"--delta 'mlp\.(up|down)$:lora=4' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'lora16x2': (rf"--delta 'blocks\.(5|6)\.mlp\.(up|down)$:lora=16' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'lora4x2': (rf"--delta 'blocks\.(5|6)\.mlp\.(up|down)$:lora=4' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'lora8att': (rf"--delta 'attention\.(value|output)_projection$:lora=8' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'bias': (rf"--delta 'mlp\.up$:bias' --delta '^embedding$:bias' --delta '^unembedding$:bias' --train-only '{DELTA}'", ['5e-4', '2e-3']),
    'cvec': (rf"--delta '^embedding$:bias' --train-only '{DELTA}'", ['5e-4', '2e-3']),
}
BF = '--init models/6m.tch --warmup-mult 1 --warmup-frac 0.02 --eval-init'
V1 = '/data20/chandan.singh/hutter/runs/v1/model.tch'
QA = f'--init {V1} --warmup-mult 1 --final-mult 0 --warmup-frac 0.05 --eval-init'
LAUNCH = ('# launch (from /data/chandan.singh/misc/ilogs): SWEEP=research/hutter_prize/sweeps/{f} DATA=/data20/chandan.singh/hutter/train_data '
          'RUNS=clus RESULTS=clus{x} sbatch --time={t} research/hutter_prize/scripts/ilhp02_sweep.sbatch\n')


def tag(lr):
    return 'lr' + lr.replace('e-', 'm').replace('.', 'p')


def line(name, sub, extra, lr, base=BF, epochs=None):
    return f"{name}\t{base} --articles {C}/{sub}.npy --epochs {epochs or EPOCHS[sub]} --lr {lr} {extra}".rstrip() + '\n'


def controls(prefix, base, lrs, steps):
    ev = ' '.join(f'--eval-articles {C}/{s}.npy' for s in ALL)
    return [f"{prefix}_W{st}_{tag(lr)}\t{base} --epochs {st / STEPS_PER_EPOCH:.3f} --lr {lr} {ev}\n" for st in steps for lr in lrs]


a = ['# c01a (per-cluster deltas, stage A; clus_sweeps.py): bf16 from 6m.tch, every arm at 2 learning rates on c40 (consecutive, 25M tokens) '
     'and r25 (random articles, 25M tokens), 32 epochs = 763 steps; kept on 6m.tch, not baseline v1, because the bf16 arms only measure the mechanism (int4 arms: c01c, from v1); W = whole-stream controls with all parameters for the same steps, scored on every subset. '
     'Tables: scripts/clus_table.py\n', LAUNCH.format(f='c01a.txt', x=' PER_GPU=2 MPS=1', t='03:00:00'),
     f"c01_smoke\t{BF} --articles {C}/c40s.npy --epochs 4 --lr 2e-3 {ARMS['lora4x2'][0]}\n"]
for sub in ['c40', 'r25']:
    for arm, (extra, lrs) in ARMS.items():
        a += [line(f'c01_{sub}_{arm}_{tag(lr)}', sub, extra, lr) for lr in lrs]
a += controls('c01', BF, ['2.5e-5', '1e-4'], [763, 1118])
open(f'{OUT}/c01a.txt', 'w').writelines(a)

b = ['# c01b (stage A, other subsets; clus_sweeps.py): bf16 from 6m.tch, 4 arms x 2 learning rates on c0 (= data-5), c80 (cheap region), giant (the 31.6M-token '
     'last article), c40s / r5 (5M tokens, 128 epochs), q2 / r146 (a quarter of the stream, consecutive / random, 8 epochs). Kept on 6m.tch, not baseline v1 (mechanism only). Controls: the W runs of c01a.\n',
     LAUNCH.format(f='c01b.txt', x=' PER_GPU=2 MPS=1', t='04:00:00')]
for sub in ['c0', 'c80', 'giant', 'c40s', 'r5', 'q2', 'r146']:
    for arm in ['full', 'lora16', 'lora4x2', 'bias']:
        extra, lrs = ARMS[arm]
        b += [line(f'c01_{sub}_{arm}_{tag(lr)}', sub, extra, lr) for lr in lrs]
open(f'{OUT}/c01b.txt', 'w').writelines(b)

c = ['# c01c (stage A at int4; clus_sweeps.py): qat_train.py from baseline v1 (runs/v1/model.tch; do not launch before it exists) on c40 and r25, 32 epochs. Delta bytes use the weight coder rate of v1 from results/v1.json. full / mlp1 retrain int4 tensors (their real bytes); '
     'LoRA and bias deltas stay unquantized (bytes counted as int4: optimistic). W = whole-stream control, all parameters, same steps.\n',
     LAUNCH.format(f='c01c.txt', x=' SCRIPT=qat_train.py', t='03:00:00')]
for sub in ['c40', 'r25']:
    for arm, lrs in [('full', ['2.5e-6', '2.5e-5']), ('mlp1', ['2.5e-6', '2.5e-5']), ('lora16', ['5e-4']), ('lora4x2', ['5e-4']), ('bias', ['5e-4'])]:
        c += [line(f'c01q_{sub}_{arm}_{tag(lr)}', sub, ARMS[arm][0], lr, base=QA) for lr in lrs]
c += controls('c01q', QA, ['2.5e-6'], [763])
open(f'{OUT}/c01c.txt', 'w').writelines(c)
files = ['c01a.txt', 'c01b.txt', 'c01c.txt']
if args.subsets:
    man = json.load(open(f'{C}/manifest.json'))
    info = {k: v for k, v in man.items() if 'tokens' in v}
    for v in man.values():
        info.update(v.get('clusters', {}))
    d = ['# c01d (stage A, further subsets; clus_sweeps.py --subsets ' + ' '.join(args.subsets) + '): bf16 from 6m.tch, 4 arms x 2 learning rates, about 763 steps. '
         'The W controls of c01a do not score these subsets: add --eval-articles lines there or compare with the matched random subset.\n',
         LAUNCH.format(f='c01d.txt', x=' PER_GPU=2 MPS=1', t='03:00:00')]
    for sub in args.subsets:
        ep = max(2, round(763 * 2 ** 20 / info[sub]['tokens']))
        for arm in ['full', 'lora16', 'lora4x2', 'bias']:
            extra, lrs = ARMS[arm]
            d += [line(f"c01_{sub.replace('_', '')}_{arm}_{tag(lr)}", sub, extra, lr, epochs=ep) for lr in lrs]
    open(f'{OUT}/c01d.txt', 'w').writelines(d)
    files.append('c01d.txt')
print({f: sum(1 for l in open(f'{OUT}/{f}') if not l.startswith('#')) for f in files})
