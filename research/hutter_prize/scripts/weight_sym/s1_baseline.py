# Weight-symmetry analysis of the shipped model (Fable 5.2 review, report 01 Sec. 5.3). CPU only.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with PYTHONPATH=<this dir> and /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
# Baseline: tensor inventory of the shipped weight file and coder cost by category.
from common import *
import re
E=load(); tot,hdr,out=cost(E)
print('emulated total',tot,'hdr',hdr,'file',2930652)
cat=collections.defaultdict(lambda:[0,0,0.0])
for n,c,a in E:
    k=(re.sub(r'blocks\.\d+\.','B.',n),str(a.dtype),out[n][0])
    cat[k][0]+=1; cat[k][1]+=a.size; cat[k][2]+=out[n][1]
for k,v in cat.items(): print(f'{k[0]:60s} {k[1]:8s} enc{k[2]} n={v[0]:3d} elems={v[1]:8d} bytes={v[2]:10.1f} bits/elem={8*v[2]/max(v[1],1):.3f}')
for n,c,a in E[:60]: print(n,c,a.dtype,a.shape)
