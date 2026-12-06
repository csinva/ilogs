"""Build the v1 weights file with the real export path and check it.
  1. export (CPU port of upstream pysrc/export_weights.py, as ../weight_sym/rewrite/rewrite.py; checked bit-identical on
     the shipped model) of: q02_e16_lrh, runs/freebytes/fp32bf16.tch, runs/v1/model.tch (make_checkpoint.py)
  2. check: export(v1) == export(fp32bf16) with the hidden units permuted at export level (the rewrite of rewrite.py),
     and un-permuting export(v1) gives export(fp32bf16) bit for bit; int4 codes and scales of fp32bf16 == q02_e16_lrh
  3. write OUT/q02_base.tfwc2 (stock coder), OUT/bf16_base.tfwc2 (fp32bf16, stock coder, stock decoder can read it),
     OUT/v1_ref.bin (uncompressed reference of the v1 tensors), OUT/v1.tfwc2 (wc4 coder), plus size-only variants
     (VARIANTS=1) that isolate each change; sizes to OUT/sizes.json
  4. decode OUT/v1.tfwc2 with the python decoder and compare with the v1 tensors
usage: python build_weights.py [OUT]   (CPU, about 5 min; default OUT /data20/chandan.singh/hutter/build/v1/weights)"""
import json, os, sys, numpy as np, torch
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/data20/chandan.singh/hutter/train/fx2-cmix-T')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../weight_sym/rewrite'))
from pysrc import weights_compress as wc
from pysrc.export_weights import (DTYPE_BF16_BITS, DTYPE_FLOAT32, DTYPE_INT8, write_tensor_file, read_tensor_file,
                                  quantize_weight_rows, bf16_bits, _ACTIVATION_SCALE_SUFFIXES)
import wc3, wc4
H = '/data20/chandan.singh/hutter/'; UP = H + 'train/fx2-cmix-T/'
OUT = sys.argv[1] if len(sys.argv) > 1 else H + 'build/v1/weights'
shipped = wc.read_tensor_file_v2(UP + 'models/6m-q4-fp32.tfwc2')


def export(path):
    sd = torch.load(path, map_location='cpu', weights_only=False); E = []
    sd = {k.removeprefix('_orig_mod.'): v for k, v in sd.items()}
    qk = {k for k in sd if k.endswith('.weight') and k[:-7] + '.quantize_weight.scale' in sd}
    for k, v in sd.items():
        if k in qk:
            ints, _ = quantize_weight_rows(v, sd[k[:-7] + '.quantize_weight.scale'])
            E.append((k + '.q', DTYPE_INT8, ints.numpy())); E.append((k + '.scale', DTYPE_BF16_BITS, bf16_bits(sd[k[:-7] + '.quantize_weight.scale'])))
        elif k.endswith('.quantize_weight.scale'): pass
        elif k.endswith(_ACTIVATION_SCALE_SUFFIXES): E.append((k, DTYPE_BF16_BITS, bf16_bits(v)))
        else: assert v.dtype == torch.float32; E.append((k, DTYPE_FLOAT32, v.numpy()))
    for n in ('rope.inv_freq', 'rope.sin', 'rope.cos', 'config.ints', 'config.kimi'): E.append((n, shipped[n][0], shipped[n][1]))
    return E


def same(A, B):
    assert list(A) == list(B) or set(A) == set(B)
    for n in A:
        assert A[n][0] == B[n][0] and A[n][1].shape == B[n][1].shape and A[n][1].dtype == B[n][1].dtype, n
        assert A[n][1].tobytes() == B[n][1].tobytes(), n
    return True


def groups_of(D):
    g = [(f'blocks.{b}.mlp.up.weight', f'blocks.{b}.mlp.down.weight.q') for b in range(12)]
    return g + [(f'blocks.{b}.attention.{x}_gate_projection.up.weight', f'blocks.{b}.attention.{x}_gate_projection.down.weight.q')
                for b in range(12) if f'blocks.{b}.attention.forget_gate_projection.up.weight.q' in D for x in ('forget', 'output')]


def scale_first(EP, ups):
    EC = []
    for n, c, a in EP:
        if n.endswith('.q') and n[:-2] in ups: EC += [(n[:-2] + '.scale', DTYPE_BF16_BITS, dict((x[0], x[2]) for x in EP)[n[:-2] + '.scale']), (n, c, a)]
        elif n.endswith('.scale') and n[:-6] in ups: pass
        else: EC.append((n, c, a))
    return EC


def job(a):
    kind, path, E, kw = a
    if kind == 'stock': wc.write_tensor_file_v2(path, E)
    elif kind == 'wc3': wc3.write(path, E, **kw)
    else: wc4.write(path, E, **kw)
    return os.path.basename(path), os.path.getsize(path)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    E0 = export(UP + 'models/6m-q4-fp32.tch')
    assert [e[0] for e in E0] == list(shipped) and same({n: (c, a) for n, c, a in E0}, shipped)
    print('CPU exporter reproduces models/6m-q4-fp32.tfwc2 from models/6m-q4-fp32.tch')
    Eq = export(H + 'runs/qat/q02_e16_lrh/model.tch'); Eb = export(H + 'runs/freebytes/fp32bf16.tch'); Ev = export(H + 'runs/v1/model.tch')
    Dq = {n: (c, a) for n, c, a in Eq}; Db = {n: (c, a) for n, c, a in Eb}; Dv = {n: (c, a) for n, c, a in Ev}
    # bf16 rounding leaves every int4 code and scale untouched, and makes every other fp32 tensor bf16-representable
    nq = [n for n in Dq if Dq[n][0] != DTYPE_FLOAT32]; assert all(Dq[n][1].tobytes() == Db[n][1].tobytes() for n in nq)
    f32 = [n for n in Db if Db[n][0] == DTYPE_FLOAT32 and not n.startswith('rope.')]
    assert all(wc4.f32_is_bf16(Db[n][1]) for n in f32)
    print(f'fp32bf16 vs q02: {len(nq)} int/bf16 tensors bit-identical; {len(f32)} fp32 tensors ({sum(Db[n][1].size for n in f32)} values) all bf16-representable')
    # export-level rewrite of fp32bf16 (rewrite.py) == export of the v1 checkpoint (state-dict-level rewrite)
    G = groups_of(Db); P = {n: a for n, (c, a) in Db.items()}; perms = {}
    for up, dn in G:
        q = P[up + '.q'].astype(np.int64); s = P[up + '.scale'].astype(np.int64)
        perm = np.lexsort([q[:, j] for j in range(q.shape[1] - 1, -1, -1)] + [s]); perms[up] = perm
        P[up + '.q'] = P[up + '.q'][perm]; P[up + '.scale'] = P[up + '.scale'][perm]; P[dn] = P[dn][:, perm]
    assert same({n: (Db[n][0], P[n]) for n in Db}, Dv)
    U = {n: a for n, (c, a) in Dv.items()}
    for up, dn in G:
        inv = np.argsort(perms[up]); U[up + '.q'] = U[up + '.q'][inv]; U[up + '.scale'] = U[up + '.scale'][inv]; U[dn] = U[dn][:, inv]
    assert same({n: (Dv[n][0], U[n]) for n in Dv}, Db)
    changed = [n for n in Db if Db[n][1].tobytes() != Dv[n][1].tobytes()]
    touched = {x for up, dn in G for x in (up + '.q', up + '.scale', dn)}
    assert set(changed) <= touched
    print(f'export(runs/v1/model.tch) == export(fp32bf16) with {len(G)} unit groups sorted; un-permuting it gives export(fp32bf16) bit for bit; '
          f'{len(changed)} tensors differ, all of them up codes / up scales / down codes of the groups (no fp32 tensor is indexed by a hidden unit)')
    ups = {up for up, _ in G}; kw = dict(delta_names={u + '.scale' for u in ups}, tied_names={u + '.q' for u in ups})
    ECv = scale_first(Ev, ups)
    Pq = {n: a for n, (c, a) in Dq.items()}
    for up, dn in G:  # q02 with the rewrite only (same permutation: codes and scales are those of fp32bf16)
        perm = perms[up]; Pq[up + '.q'] = Pq[up + '.q'][perm]; Pq[up + '.scale'] = Pq[up + '.scale'][perm]; Pq[dn] = Pq[dn][:, perm]
    ECq = scale_first([(n, c, Pq[n]) for n, c, a in Eq], ups)
    write_tensor_file(f'{OUT}/v1_ref.bin', ECv)
    jobs = [('stock', f'{OUT}/q02_base.tfwc2', Eq, {}), ('stock', f'{OUT}/bf16_base.tfwc2', Eb, {}), ('wc4', f'{OUT}/v1.tfwc2', ECv, kw)]
    if os.environ.get('VARIANTS'):
        V = f'{OUT}/variants'; os.makedirs(V, exist_ok=True)
        jobs += [('wc3', f'{V}/q02_rewrite.tfwc2', ECq, kw), ('wc3', f'{V}/bf16_rewrite.tfwc2', ECv, kw),
                 ('wc4', f'{V}/q02_rewrite_coder.tfwc2', ECq, kw),
                 ('wc4', f'{V}/q02_coder.tfwc2', Eq, {}), ('wc4', f'{V}/bf16_coder_plane.tfwc2', Eb, dict(f32='plane')),
                 ('wc4', f'{V}/v1_f32plane.tfwc2', ECv, dict(kw, f32='plane')), ('wc4', f'{V}/v1_f32shared.tfwc2', ECv, dict(kw, f32='shared'))]
        jobs += [('wc4', f'{V}/v1_p{pb}_s{sh}.tfwc2', ECv, dict(kw, pb=pb, sh=sh)) for pb, sh in ((16, 8), (16, 10), (15, 9), (15, 8), (14, 8), (12, 6))]
    with ProcessPoolExecutor(len(jobs)) as ex: sizes = dict(ex.map(job, jobs))
    for k, v in sizes.items(): print(f'{k:28s} {v:9d} B  ({v - sizes["q02_base.tfwc2"]:+d} vs q02_base)')
    old = json.load(open(f'{OUT}/sizes.json')) if os.path.exists(f'{OUT}/sizes.json') else {}
    json.dump({**old, **sizes}, open(f'{OUT}/sizes.json', 'w'), indent=1)
    assert same(wc.read_tensor_file_v2(f'{OUT}/bf16_base.tfwc2'), Db)
    dec = wc4.read(f'{OUT}/v1.tfwc2'); assert same(dec, Dv) and same(read_tensor_file(f'{OUT}/v1_ref.bin'), Dv)
    assert [n for n in dec] == [e[0] for e in ECv]
    print('python decode of v1.tfwc2 == export(runs/v1/model.tch), all', len(dec), 'tensors bit for bit; v1_ref.bin too')
