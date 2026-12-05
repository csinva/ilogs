# Weight-symmetry analysis of the shipped model (Fable 5.2 review, report 01 Sec. 5.3). CPU only.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with PYTHONPATH=<this dir> and /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
# Alternative zero-decoder-change orderings (unchanged FX2TFWC2 coder) and other permutation groups.
from common import *
import re
from math import lgamma, log
lg2f=lambda n: lgamma(n+1)/log(2)
E=load(); base,_,out0=cost(E); D={n:a for n,c,a in E}
def recost(D2,label):
    t,_,o=cost([(n,c,D2[n]) for n,c,a in E]); print(f'{label:60s} delta={t-base:+9.1f} B/copy'); return t,o
def mlp_sort(keyf,label):
    DC=dict(D)
    for b in range(12):
        up=f'blocks.{b}.mlp.up.weight'; dn=f'blocks.{b}.mlp.down.weight.q'
        key=keyf(D[up+'.q'].astype(int),D[up+'.scale'].astype(int),D[dn].astype(int))
        DC[up+'.scale']=D[up+'.scale'][key]; DC[up+'.q']=D[up+'.q'][key]; DC[dn]=D[dn][:,key]
    return recost(DC,label)
mlp_sort(lambda q,u,d: np.argsort(u,kind='stable'),'MLP sort by up scale')
mlp_sort(lambda q,u,d: np.argsort((q**2).sum(1),kind='stable'),'MLP sort by up-row code energy')
mlp_sort(lambda q,u,d: np.argsort((d**2).sum(0),kind='stable'),'MLP sort by down-col code energy')
mlp_sort(lambda q,u,d: np.lexsort(((q**2).sum(1),u)),'MLP sort by scale then up-row energy')
# other groups, unchanged coder: low-rank hidden sorted by up scale; vanilla v dims per head sorted by v scale; KDA key dims per head by forget-down scale
DO=dict(D)
for n in list(D):
    m=re.match(r'(blocks\.\d+\.attention\.(forget|output)_gate_projection)\.up\.weight\.scale',n)
    if m:
        p=m.group(1); key=np.argsort(D[n].astype(int),kind='stable')
        DO[n]=D[n][key]; DO[p+'.up.weight.q']=D[p+'.up.weight.q'][key]; DO[p+'.down.weight.q']=D[p+'.down.weight.q'][:,key]
for b in (3,7,11):
    a=f'blocks.{b}.attention.'; u=D[a+'value_projection.weight.scale'].astype(int)
    key=np.concatenate([h*64+np.argsort(u[h*64:(h+1)*64],kind='stable') for h in range(3)])
    DO[a+'value_projection.weight.scale']=D[a+'value_projection.weight.scale'][key]; DO[a+'value_projection.weight.q']=D[a+'value_projection.weight.q'][key]
    DO[a+'output_projection.weight.q']=D[a+'output_projection.weight.q'][:,key]
recost(DO,'low-rank hidden (18x64!) + vanilla v/o dims (9x64!) sorted')
# group sizes in bits
g={'MLP hidden 12 x 768!':12*lg2f(768),'gate low-rank hidden 18 x 64!':18*lg2f(64),'KDA key dims 27 heads x 64!':27*lg2f(64),
   'KDA value dims 9 x 64! (norm gain shared by heads)':9*lg2f(64),'KDA heads 9 x 3!':9*lg2f(3),'softmax v/o dims 9 heads x 64!':9*lg2f(64),
   'softmax heads 3 x 3!':3*lg2f(3),'softmax q/k RoPE-pair sign 3x96':288,'residual channels 192! (+192 signs)':lg2f(192)+192,
   'low-rank hidden signs 18x64':18*64,'row scale sign 25946':25946}
for k,v in g.items(): print(f'{k:55s} {v:9.0f} bits = {v/8:8.0f} B/copy = {v/4/1e3:6.2f} KB of S')
print('total excl. scale sign',sum(v for k,v in g.items() if 'row scale sign' not in k)/8)
