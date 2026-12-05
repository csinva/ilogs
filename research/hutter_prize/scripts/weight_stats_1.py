# Weight statistics of the shipped model (Fable 5.2 review, report 01 Sec. 5.3): code entropy, context models, cross-layer cosine and matched-neuron similarity, effective rank.
# CPU only. Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
import torch, numpy as np, re, collections

def linear_sum_assignment(negS):
    # best match per row (not bijective): upper bound on matched similarity
    return np.arange(negS.shape[0]), negS.argmin(1)
torch.set_num_threads(8)
sd=torch.load('models/6m-q4-fp32.tch',map_location='cpu',weights_only=False)
def H(c,n=15,off=7):
    p=np.bincount((np.asarray(c).ravel()+off).astype(int),minlength=n)/np.asarray(c).size
    p=p[p>0]; return -(p*np.log2(p)).sum()
def Hc(c,ctx):
    c=np.asarray(c).ravel(); ctx=np.asarray(ctx).ravel(); tot=0
    for v in np.unique(ctx):
        m=ctx==v; tot+=m.sum()*H(c[m])
    return tot/c.size
codes={}; flt={}
for k,v in sd.items():
    if k.endswith('.weight') and k[:-6]+'quantize_weight.scale' in sd:
        s=sd[k[:-6]+'quantize_weight.scale'].to(torch.bfloat16).float()
        s=torch.where(s>=0,1.,-1.)*s.abs().clamp_min(1e-12)
        codes[k]=(v/s[:,None]).round().clamp(-7,7).numpy().astype(int); flt[k]=v.numpy()
allc=np.concatenate([c.ravel() for c in codes.values()])
print('n int4',allc.size,'global H',H(allc), 'hist',np.round(np.bincount(allc+7)/allc.size,4))
nf=sum(v.numel() for k,v in sd.items() if k not in codes and 'rope' not in k)
print('non-int4 non-rope elements',nf)
# by type
bt=collections.defaultdict(list)
for k,c in codes.items(): bt[re.sub(r'blocks\.\d+\.','',k)].append(c.ravel())
pt=0
for t,l in bt.items():
    a=np.concatenate(l); pt+=a.size*H(a)
    print(f'{t:55s} n={a.size:8d} H={H(a):.3f} zero={np.mean(a==0):.3f} sat={np.mean(abs(a)==7):.4f}')
print('per-type static H',pt/allc.size)
print('per-tensor static H',sum(c.size*H(c) for c in codes.values())/allc.size)
# row / column contexts
def qbin(x,nb):
    return np.searchsorted(np.quantile(x,np.linspace(0,1,nb+1)[1:-1]),x)
for nb in (4,8,16):
    tr=tc=trc=0
    for k,c in codes.items():
        r=qbin(np.abs(c).mean(1),nb); cc=qbin(np.abs(c).mean(0),nb)
        R=np.repeat(r[:,None],c.shape[1],1); C=np.repeat(cc[None],c.shape[0],0)
        tr+=c.size*Hc(c,R); tc+=c.size*Hc(c,C); trc+=c.size*Hc(c,R*nb+C)
    print(f'nb={nb} H|rowbin {tr/allc.size:.4f} H|colbin {tc/allc.size:.4f} H|row,col {trc/allc.size:.4f} (per tensor tables; ignores table cost)')
# pooled across tensors: context = (rowbin,colbin) global tables, bins from absolute mean|c|
for nb in (8,16):
    cs=[];xs=[]
    edges=np.linspace(0.8,3.2,nb-1)
    for k,c in codes.items():
        r=np.searchsorted(edges,np.abs(c).mean(1)); cc=np.searchsorted(edges,np.abs(c).mean(0))
        cs.append(c.ravel()); xs.append((r[:,None]*nb+cc[None]).ravel())
    print(f'global tables nb={nb} H|row,col {Hc(np.concatenate(cs),np.concatenate(xs)):.4f}; side info ~{sum(sum(c.shape) for c in codes.values())*np.log2(nb)/8/1e3:.1f} KB')
# neighbour contexts
t=0;t2=0
for k,c in codes.items():
    t+=(c.size)*Hc(c[1:],c[:-1])*(c.shape[0]-1)/c.shape[0]; 
print('H|code above (same col, prev row)',t/allc.size)
# dead / near-dead
dead=0;tot=0
for k,c in codes.items():
    dead+=(np.abs(c).sum(1)==0).sum()*c.shape[1]+(np.abs(c).sum(0)==0).sum()*c.shape[0]
print('weights in all-zero rows/cols',dead)
# proxies
z1=np.where(np.abs(allc)<=1,0,allc); print('round |c|<=1 -> 0: H',H(z1),'zero frac',np.mean(z1==0))
c3=np.clip(np.round(allc/2),-3,3).astype(int); print('3-bit proxy (c/2 round, 7 levels): H',H(c3))
c3=np.clip(np.round(allc/1.5),-5,5).astype(int); print('11 level proxy (c/1.5): H',H(c3))
# rate vs gaussian at coarser step
for k in ['blocks.5.mlp.up.weight','blocks.5.mlp.down.weight','blocks.5.attention.query_projection.weight']:
    w=flt[k]; s=np.linalg.svd(w,compute_uv=False); e=np.cumsum(s**2)/np.sum(s**2)
    print(k,'energy top 16/32/64/96 svs',np.round(e[[15,31,63,95]],3))
# cross layer
print('--- cross-layer (adjacent blocks) ---')
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
names=sorted(bt.keys())
for t in names:
    r=[]
    for l in range(11):
        a=f'blocks.{l}.'+t; b=f'blocks.{l+1}.'+t
        if a in flt and b in flt: r.append(cos(flt[a],flt[b]))
    if r: print(f'{t:50s} float cos adj: mean {np.mean(r):+.4f} max|.| {np.max(np.abs(r)):.4f} (chance sd {1/np.sqrt(flt["blocks.0."+t].size) if "blocks.0."+t in flt else 0:.4f})')
# MLP with hidden-neuron matching
print('--- MLP adjacent blocks with Hungarian matching of hidden neurons ---')
tH=0;tn=0;res=[]
for l in range(11):
    U0=flt[f'blocks.{l}.mlp.up.weight'];D0=flt[f'blocks.{l}.mlp.down.weight'].T
    U1=flt[f'blocks.{l+1}.mlp.up.weight'];D1=flt[f'blocks.{l+1}.mlp.down.weight'].T
    n=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-9)
    F0=np.concatenate([n(U0),n(D0)],1);F1=np.concatenate([n(U1),n(D1)],1)
    S=F1@F0.T/2
    ri,ci=linalg=linear_sum_assignment(-S)
    m=S[ri,ci]
    cu0=codes[f'blocks.{l}.mlp.up.weight'][ci];cu1=codes[f'blocks.{l+1}.mlp.up.weight'][ri]
    cd0=codes[f'blocks.{l}.mlp.down.weight'].T[ci];cd1=codes[f'blocks.{l+1}.mlp.down.weight'].T[ri]
    hu=Hc(cu1,cu0);hd=Hc(cd1,cd0)
    # relative residual energy of delta
    rel=np.linalg.norm(U1[ri]-U0[ci])**2/np.linalg.norm(U1)**2
    # random-match baseline
    rng=np.random.default_rng(0); S0=(n(rng.standard_normal(F1.shape))@n(rng.standard_normal(F0.shape)).T)
    r0,c0=linear_sum_assignment(-S0)
    res.append((m.mean(),S0[r0,c0].mean()))
    print(f'{l}->{l+1}: matched cos mean {m.mean():.3f} p90 {np.quantile(m,.9):.3f} max {m.max():.3f} (gaussian baseline {S0[r0,c0].mean():.3f}); H(up|prev) {hu:.4f} vs {H(cu1):.4f}; H(down|prev) {hd:.4f} vs {H(cd1):.4f}; delta/energy {rel:.2f}; +perm cost {np.sum(np.log2(np.arange(1,769)))/8:.0f} B')
