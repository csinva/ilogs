# Weight-symmetry analysis of the shipped model (Fable 5.2 review, report 01 Sec. 5.3). CPU only.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with PYTHONPATH=<this dir> and /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
# Exact rewrites of the shipped integer model, measured with the emulated FX2TFWC2 coder:
# (A) scale-sign canonicalisation, (B) folding redundant row scales, (C) MLP hidden-unit sorting, (E) dead rows/cols.
from common import *
import re, copy
from math import lgamma, log
lg2f=lambda n: lgamma(n+1)/log(2)
E=load(); base,_,out0=cost(E); D={n:a for n,c,a in E}
def recost(D2,label):
    t,_,o=cost([(n,c,D2[n]) for n,c,a in E]); print(f'{label:55s} total={t:11.1f}  delta={t-base:+9.1f} B/copy  => {2*(t-base)/1e3:+7.2f} KB of S'); return t,o
# ---------- A: signs
neg=collections.Counter(); tot=0
for n,c,a in E:
    if n.endswith('.weight.scale'):
        k=int((a>>15).sum()); tot+=a.size
        if k: neg[re.sub(r'blocks\.\d+\.','B.',n)]+=k
print('row scales',tot,'negative',sum(neg.values()),dict(neg))
DA=dict(D)
for n in D:
    if n.endswith('.weight.scale'):
        s=D[n]>>15
        if s.any():
            DA[n]=(D[n]&0x7FFF).astype(np.uint16); q=D[n[:-5]+'q'].copy(); q[s.astype(bool)]*=-1; DA[n[:-5]+'q']=q
recost(DA,'A scale sign canonical (s>0)')
# ---------- B: fold scales
ONE=np.uint16(0x3F80)
DB=dict(DA); nf=0
for n in D:
    m=re.match(r'(blocks\.\d+\.attention\.)(query|key|value)_projection\.weight\.scale',n)
    if m and m.group(1)+m.group(2)+'_convolution.weight' in D:
        cn=m.group(1)+m.group(2)+'_convolution.weight'
        DB[cn]=(D[cn]*bf16_to_f32(DA[n])[:,None]).astype(np.float32); DB[n]=np.full_like(D[n],ONE); nf+=D[n].size
t1,_=recost(DB,f'B1 fold {nf} KDA q/k/v row scales into fp32 conv')
DB2=dict(DB); DB2['embedding.weight.scale']=np.full_like(D['embedding.weight.scale'],ONE)
recost(DB2,'B2 + embedding row scales (rms_norm follows)')
# ---------- E: dead structure
for typ in ['mlp.up','mlp.down','attention.output_projection','attention.value_projection']:
    zr=zc=0
    for n in D:
        if n.endswith(typ+'.weight.q'): zr+=int((D[n]==0).all(1).sum()); zc+=int((D[n]==0).all(0).sum())
    print(typ,'all-zero rows',zr,'all-zero cols',zc)
mx=[np.abs(D[f'blocks.{b}.mlp.down.weight.q']).sum(0).min() for b in range(12)]; print('min L1 of mlp.down column per block',mx)
# gcd structure of down columns (power-of-two moves): columns whose codes are all even
ev=sum(int((D[f'blocks.{b}.mlp.down.weight.q']%2==0).all(0).sum()) for b in range(12)); print('mlp.down columns with all-even codes',ev)
# ---------- C: MLP sort
print('log2(768!) bits',lg2f(768),'=> per copy all 12 MLPs',12*lg2f(768)/8,'B')
DC=dict(DB2); ideal_ms=0; tie_bits=0; ndist=[]
class DeltaCost:
    def __init__(s): s.c=Cost(); s.t=[1024]*16; s.raw=[1024]*2; s.tc=[1024]*16
    def scales(s,u,c0):
        prev=0; pc=0
        for i,(v,x) in enumerate(zip(u.tolist(),c0.tolist())):
            d=v-prev if i else 15
            s.c.tree(s.t,4,min(d,15))
            if d>=15: s.c.bits+=16
            if i and d==0:  # tie: first code is sorted too, code its nonneg delta
                s.c.tree(s.tc,4,x-pc); s.saved+=1
            prev=v; pc=x
dc=DeltaCost(); dc.saved=0; c0bits_plain=0
for b in range(12):
    up=f'blocks.{b}.mlp.up.weight'; dn=f'blocks.{b}.mlp.down.weight.q'
    u=DC[up+'.scale'].astype(np.int64); q=DC[up+'.q']
    key=np.lexsort((q[:,2],q[:,1],q[:,0],u)); # sort by scale, ties by first codes
    DC[up+'.scale']=DC[up+'.scale'][key]; DC[up+'.q']=q[key]; DC[dn]=DC[dn][:,key]
    us=u[key]; vals,cnt=np.unique(us,return_counts=True); ndist.append(len(vals))
    tie_bits+=sum(lg2f(c) for c in cnt)
    dc.scales(us,q[key][:,0]+7)
t2,o2=recost(DC,'C1 + MLP units sorted by up scale, coder unchanged')
upsc=sum(o2[f'blocks.{b}.mlp.up.weight.scale'][1] for b in range(12))
upsc0=sum(out0[f'blocks.{b}.mlp.up.weight.scale'][1] for b in range(12))
print('mlp.up scale bytes: shipped',upsc0,'sorted+same coder',upsc,'sorted+delta coder (incl tie first-code model)',dc.c.bits/8)
print('distinct scale values per MLP',ndist,'; bits of leftover tie freedom',tie_bits,'=',tie_bits/8,'B')
# delta coder replaces scale cost; tie first-codes were also coded in int4 stream at ~3.84 bits each: remove that
tie_saved=dc.saved*3.84/8
tC=t2-upsc+dc.c.bits/8-tie_saved
print(f'C2 sorted + delta-coded scales + tie first-code delta: total={tC:.1f} delta vs base={tC-base:+.1f} B/copy => {2*(tC-base)/1e3:+.2f} KB of S (ties coded {dc.saved})')
print('C alone (vs B2):',tC-cost([(n,c,DB2[n]) for n,c,a in E])[0])
