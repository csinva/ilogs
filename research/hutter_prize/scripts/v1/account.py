"""Exact byte accounting of v1 against the record build and against q02_e16_lrh without the three changes -> results/v1.json.
S = compressor (run/cmix = cmix_orig + comp_dict + comp_order + comp_tfweights + header.dat) + archive9; archive9 embeds
the decompressor (cmix_orig) and the weights again, so weights and decoder code count twice.
Run after build_weights.py, the cmix build, run_infer.sh and roundtrip_small.sh (see README.md).  python account.py"""
import hashlib, json, math, os
H = '/data20/chandan.singh/hutter/'; V = H + 'build/v1/'; REC = H + 'build/fx2-cmix-T/run/'
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/')
sz = os.path.getsize; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
parts = lambda d: {f: sz(d + f) for f in ('cmix_orig', 'comp_dict', 'comp_order', 'comp_tfweights', 'header.dat')}
rec, v1 = parts(REC), parts(V + 'src_tree/run/')
assert sum(rec.values()) == sz(REC + 'cmix') and sum(v1.values()) == sz(V + 'src_tree/run/cmix')
assert md5(V + 'ref_tree/run/cmix') == md5(REC + 'cmix')  # unmodified source rebuilt next to v1 == the record build
assert md5(V + 'src_tree/run/comp_tfweights') == md5(V + 'weights/v1.tfwc2')
W = json.load(open(V + 'weights/sizes.json')); q02w = W['q02_base.tfwc2']
q02 = dict(rec, comp_tfweights=q02w)  # q02_e16_lrh in the unmodified record build: only the weights file differs
sc = {r['tag']: r for r in map(json.loads, open(RES + 'score.jsonl')) if r.get('tag')}
n = {k: sc[t]['nats_per_token'] for k, t in (('record', 'w_6mq4'), ('q02', 'qat_q02_e16_lrh'), ('v1', 'fb_fp32bf16'))}
if 'w_v1' in sc: n['v1_scored'] = sc['w_v1']['nats_per_token']
T = sc['w_6mq4']['predicted_tokens']; code = lambda a, b: (n[a] - n[b]) * T / math.log(2) / 8
S_REC = json.load(open(RES + 'prize_rules.json'))['record']['S']
def vs(ref, refname):
    dw, dd = v1['comp_tfweights'] - ref['comp_tfweights'], v1['cmix_orig'] - ref['cmix_orig']
    dc = code('v1', refname)
    return dict(compressor_bytes=sum(v1.values()) - sum(ref.values()), weights_per_copy_bytes=dw, decoder_code_per_copy_bytes=dd,
                S_exact_part_bytes=2 * (dw + dd), transformer_code_bytes_at_passthrough_1=round(dc),
                S_total_estimate_bytes_at_passthrough_1=round(2 * (dw + dd) + dc),
                S_total_estimate_pct_of_record=round(100 * (2 * (dw + dd) + dc) / S_REC, 3))
R = V + 'roundtrip_small/'; rtxt = open(R + 'result.txt').read()
rt = dict(input_bytes=sz(R + 'in'), input='first 798,564 bytes of the stream -e feeds the predictor + 204 vocabulary bytes; cmix -n / -d --transformer, token indices as in enwik9',
          roundtrip_pass='ROUNDTRIP_PASS' in rtxt and md5(R + 'in') == md5(R + 'c_v1/back'),
          compressed_bytes_v1=sz(R + 'c_v1/out.cmix'), compressed_bytes_record_binary_shipped_weights=sz(R + 'c_rec/out.cmix'),
          embedded_weights='run/cmix -e extracts .tfweights byte-identical to weights/v1.tfwc2 and .decomp_bin == cmix_orig (checked on a run that then failed: -e segfaults on an enwik9 prefix, record build too)')
inf = open(V + 'check/infer_result.txt').read()
out = dict(
    what='v1 = q02_e16_lrh + fp32 tensors rounded to bf16 + exact unit-sort rewrite + int4 code model with 16-bit probabilities, shift 9',
    checkpoint=H + 'runs/v1/model.tch', build=V + 'src_tree', compressor=V + 'src_tree/run/cmix', compressor_md5=md5(V + 'src_tree/run/cmix'),
    weights_file=V + 'weights/v1.tfwc2', weights_md5=md5(V + 'weights/v1.tfwc2'),
    parts=dict(record_build=dict(rec, cmix=sum(rec.values())), q02_no_changes=dict(q02, cmix=sum(q02.values())), v1=dict(v1, cmix=sum(v1.values()))),
    nats_per_token=n, predicted_tokens=T,
    v1_vs_record=vs(rec, 'record'), v1_vs_q02_no_changes=vs(q02, 'q02'),
    weights_steps_per_copy_bytes={  # each step measured with the real coder on the real export (build_weights.py VARIANTS=1)
        'q02_base (stock coder)': q02w,
        '+ fp32 as bf16, stock coder (ENC_PLANE4)': W['bf16_base.tfwc2'] - q02w,
        '+ exact rewrite (wc3 coder)': W['bf16_rewrite.tfwc2'] - W['bf16_base.tfwc2'],
        '+ int4 model 16-bit shift 9': W['v1_f32plane.tfwc2'] - W['bf16_rewrite.tfwc2'],
        '+ ENC_F32_BF16 (bf16 byte trees for the fp32 tensors)': W['v1.tfwc2'] - W['v1_f32plane.tfwc2'],
        'v1': W['v1.tfwc2'], 'v1 - q02_base': W['v1.tfwc2'] - q02w},
    coder_alternatives_v1_bytes={k: v for k, v in W.items() if k.startswith('v1_p')},
    decoder_code=dict(cmix_orig_record=rec['cmix_orig'], cmix_orig_v1=v1['cmix_orig'], growth_upx_bytes=v1['cmix_orig'] - rec['cmix_orig'],
                      note='upx-ucl -9 packed binary, PGO build; the unmodified source rebuilt in build/v1/ref_tree is md5-identical to the record build'),
    verification=dict(
        cpp_decode='check/bin/test_weights_compressed_v1 weights/v1_ref.bin weights/v1.tfwc2: OK, 434 tensors, 39,588,806 payload bytes bit-identical to the export of runs/v1/model.tch',
        python_checks='export(v1 checkpoint) == export(fp32bf16.tch) with units sorted; un-permuting gives export(fp32bf16.tch) bit for bit; python decode of v1.tfwc2 == export',
        cpp_inference=dict(tokens=736991, pass_='PASS' in inf,
                           sha256={l.split()[0].replace('.sha256', ''): l.split()[1] for l in inf.splitlines() if '.sha256' in l},
                           mean_loss={l.split(':')[0].split('/')[-1]: float(l.split('mean loss ')[1].split()[0]) for l in inf.splitlines() if 'mean loss' in l}),
        roundtrip_small=rt),
    not_measured='archive size of enwik9 with v1 (needs the replay: sweeps/score_v1.txt then ilhp01_replay.sbatch TAG=v1); python GPU vs C++ probabilities are not bit-comparable (GPU numerics), the whole-stream GPU score of runs/v1/model.tch should reproduce fb_fp32bf16')
json.dump(out, open(RES + 'v1.json', 'w'), indent=1); print(json.dumps(out, indent=1))
