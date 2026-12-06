"""Join the mixed-precision sensitivity scan: GPU loss of each post-hoc re-grid (results/sens.jsonl, sweeps/sens01.txt)
with its code bytes (results/sens_bytes.json, scripts/sens_bytes.py). Prints, per site group, the loss rise (nats/token on
data-5, no retraining), the bytes saved, and net MB of S = loss / 0.0124 - 2 x bytes saved / 1e6, ranked by MB of loss
per MB of bytes. Retraining (QAT at the new level count) is expected to recover part of the loss, so a ratio below
about 2 marks a candidate for low-bit QAT. Writes results/sens_table.json.
"""
import json, os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
sc = {}
for l in open(f'{RES}/sens.jsonl'):
    d = json.loads(l); sc[d['tag']] = d['nats_per_token']
by = json.load(open(f'{RES}/sens_bytes.json')); base = sc['sens_base']
rows = []
for g, b in by.items():
    t = f'sens_{g}'
    if t not in sc: continue
    dn = sc[t] - base; loss_mb = dn / 0.0124; save_mb = 2 * b['bytes_saved_per_copy'] / 1e6
    rows.append(dict(group=g, weights=b['weights'], levels=b['levels'], d_nats=dn, loss_mb=loss_mb, save_mb=save_mb,
                     net_mb=loss_mb - save_mb, ratio=loss_mb / save_mb if save_mb > 0 else float('inf'), rel_err=b['rel_err'],
                     bits=b['bitsL']))
rows.sort(key=lambda r: r['ratio'])
print(f'base (q02_e16_lrh on data-5) {base:.5f} nats/token')
print(f"{'group':12s} {'weights':>8s} {'L':>2s} {'d nats':>8s} {'loss MB':>8s} {'save MB':>8s} {'net MB':>8s} {'ratio':>6s} {'rel err':>7s} {'bits':>5s}")
for r in rows:
    print(f"{r['group']:12s} {r['weights']:8d} {r['levels']:2d} {r['d_nats']:+8.4f} {r['loss_mb']:8.3f} {r['save_mb']:8.3f} {r['net_mb']:+8.3f} {r['ratio']:6.2f} {r['rel_err']:7.4f} {r['bits']:5.2f}")
json.dump(dict(base=base, rows=rows), open(f'{RES}/sens_table.json', 'w'), indent=1)
