#!/usr/bin/env python3
"""Turn a pc_sampler dump into time tables. usage: symbolize.py BINARY SAMPLES [--from F --to T] [--us-per-token X]
Tables: by family (rules below), by non-inlined function, by innermost inlined frame. --from/--to select a fraction
range of the samples (samples are in time order, 1 per 4 ms of CPU time), to compare early and late parts of a run."""
import argparse, collections, re, subprocess, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('binary'); ap.add_argument('samples')
ap.add_argument('--from', dest='f', type=float, default=0.0); ap.add_argument('--to', type=float, default=1.0)
ap.add_argument('--us-per-token', type=float, default=None); ap.add_argument('--top', type=int, default=45)
a = ap.parse_args()
pcs = np.fromfile(a.samples, np.uint64); n0 = len(pcs); pcs = pcs[int(a.f * n0):int(a.to * n0)]
uniq, cnt = np.unique(pcs, return_counts=True)
out = subprocess.run(['addr2line', '-f', '-i', '-C', '-e', a.binary], input='\n'.join(hex(int(u)) for u in uniq) + '\nffffffffffff\n',
                     capture_output=True, text=True).stdout.split('\n')
# addr2line -i prints (function, file:line) pairs innermost first, with no separator between addresses; the sentinel
# trick is not needed if we re-run per address, so instead ask for addresses too.
out = subprocess.run(['addr2line', '-a', '-f', '-i', '-C', '-e', a.binary], input='\n'.join(hex(int(u)) for u in uniq),
                     capture_output=True, text=True).stdout.split('\n')
frames = {}; cur = None
i = 0
while i < len(out):
    l = out[i]
    if l.startswith('0x'): cur = int(l, 16); frames[cur] = []; i += 1; continue
    if i + 1 < len(out) and cur is not None: frames[cur].append((l, out[i + 1])); i += 2
    else: i += 1
FAM = [  # (family, regex on "outer function | all frame files")
    ('T: dense matmul (qmat_dense)', r'qmat_dense|qgemv'), ('T: sparse matmul (mlp.down, prior)', r'qmat_sparse|qsparse'),
    ('T: SWA attention', r'attn\.'), ('T: KDA', r'kda'), ('T: glue (norm/quant/rope/head)', r'glue|vec_math'),
    ('T: model_opt / other', r'model_opt|cpp_infer'), ('ppmd', r'ppmd'), ('fxcm (paq-like models)', r'fxcmv1'),
    ('mixer', r'mixer/mixer|mixer-input|Mixer'), ('byte mixer / lstm', r'byte-mixer|lstm'), ('sse / apm', r'sse\.'),
    ('match / direct / indirect / bracket models', r'models/(match|direct|indirect|bracket|byte-model)'),
    ('contexts / states', r'contexts/|states/|context-manager'), ('coder', r'coder/'), ('predictor glue', r'predictor'),
    ('preprocess / runner / io', r'preprocess|runner|readalike'), ('libc / kernel / unknown', r'.')]
fam = collections.Counter(); outer = collections.Counter(); inner = collections.Counter()
for u, c in zip(uniq, cnt):
    fr = frames.get(int(u), []) or [('??', '??')]
    key = ' | '.join(f + ' ' + fl for f, fl in fr)
    for name, rx in FAM:
        if re.search(rx, key): fam[name] += c; break
    outer[fr[-1][0][:90]] += c
    inner[(fr[0][0][:70] + '  <' + fr[0][1].split('/')[-1].split(' ')[0] + '>')] += c
tot = cnt.sum(); k = (a.us_per_token or 100.0) / tot; unit = 'us/token' if a.us_per_token else '%'
print(f'{tot} samples ({a.f:.2f}-{a.to:.2f} of {n0})')
for title, C, top in (('family', fam, 99), ('non-inlined function', outer, a.top), ('innermost frame <file:line>', inner, a.top)):
    print(f'\n== by {title} ({unit}) ==')
    for name, c in C.most_common(top): print(f'{c * k:9.2f}  {100 * c / tot:5.1f}%  {name}')
