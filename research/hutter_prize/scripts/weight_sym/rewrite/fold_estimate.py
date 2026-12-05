# NOT exact, excluded from the rewrite: extra saving if KDA q/k/v row scales were folded into the fp32 conv weights and
# embedding row scales set to 1 (predictions move at ~1e-7). Emulated coder cost on out/base.bin (stock FX2TFWC2 models).
import sys, re, numpy as np
sys.path.insert(0, '..'); from common import *
from pysrc.export_weights import read_tensor_file
E = [(n, c, a) for n, (c, a) in read_tensor_file('out/base.bin').items()]; D = {n: a for n, c, a in E}
base = cost(E)[0]; ONE = np.uint16(0x3F80); F = dict(D); nf = 0
for n in D:
    m = re.match(r'(blocks\.\d+\.attention\.)(query|key|value)_projection\.weight\.scale', n)
    if m and m.group(1) + m.group(2) + '_convolution.weight' in D:
        cn = m.group(1) + m.group(2) + '_convolution.weight'
        F[cn] = (D[cn] * bf16_to_f32(D[n])[:, None]).astype(np.float32); F[n] = np.full_like(D[n], ONE); nf += D[n].size
t1 = cost([(n, c, F[n]) for n, c, a in E])[0]
F['embedding.weight.scale'] = np.full_like(D['embedding.weight.scale'], ONE)
t2 = cost([(n, c, F[n]) for n, c, a in E])[0]
print(f'emulated base {base:.0f} B (real file {__import__("os").path.getsize("out/base.tfwc2")})')
print(f'fold {nf} KDA q/k/v scales into conv: {t1 - base:+.0f} B/copy; plus embedding scales = 1: {t2 - base:+.0f} B/copy = {2 * (t2 - base) / 1e6:+.4f} MB of S')
