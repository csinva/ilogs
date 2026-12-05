# Weight statistics of the shipped model (Fable 5.2 review, report 01 Sec. 5.3): clipped vs unclipped quantization of the parent weights: entropy and relative MSE.
# CPU only. Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
import torch, numpy as np
torch.set_num_threads(8)
q=torch.load('models/6m-q4-fp32.tch',map_location='cpu',weights_only=False)
p=torch.load('models/6m.tch',map_location='cpu',weights_only=False)
if not isinstance(p,dict) or 'embedding.weight' not in p: print(type(p), list(p.keys())[:5] if isinstance(p,dict) else '')
def H(c):
    _,n=np.unique(c,return_counts=True); f=n/n.sum(); return -(f*np.log2(f)).sum()
keys=[k for k in q if k.endswith('.weight') and k[:-6]+'quantize_weight.scale' in q]
# 1) latent weights of shipped model
U=[]
for k in keys:
    s=q[k[:-6]+'quantize_weight.scale'].to(torch.bfloat16).float()
    U.append((q[k]/s[:,None]).numpy().ravel())
u=np.concatenate(U); c=np.clip(np.round(u),-7,7)
print('shipped latents: std of u',u.std(),'kurtosis',((u-u.mean())**4).mean()/u.var()**2,'frac |u|>7.5',np.mean(abs(u)>7.5),'frac>10',np.mean(abs(u)>10))
e=(u-c)**2; ov=abs(u)>7.5
print(' latent-vs-code MSE (step^2 units): total',e.mean(),'granular part',e[~ov].sum()/u.size,'overload part',e[ov].sum()/u.size,'(uniform granular = 0.0833)')
print(' if unclipped at same scale: H',H(np.round(u)),'vs',H(c),'; levels used',np.unique(np.round(u)).size)
# cosine between parent weights and shipped dequantized
num=den1=den2=0
# 2) parent bf16: per-row quantizers
W=[p[k].float().numpy() for k in keys if k in p]
print('parent tensors found',len(W),'of',len(keys))
rows=np.concatenate([w/np.sqrt((w**2).mean(1,keepdims=True)).clip(1e-12) for w in W if w.shape[1]==192 or True],0) if False else None
def evalq(step_fn,clip):
    cs=[];se=0;n=0;sw=0
    for w in W:
        sig=np.sqrt((w**2).mean(1,keepdims=True)).clip(1e-12)
        x=w/sig; d=step_fn(x)
        cc=np.round(x/d)
        if clip: cc=np.clip(cc,-clip,clip)
        se+=((x-cc*d)**2).sum(); n+=x.size; cs.append(cc.ravel())
    return H(np.concatenate(cs)), se/n
x_all=np.concatenate([(w/np.sqrt((w**2).mean(1,keepdims=True)).clip(1e-12)).ravel() for w in W])
print('parent row-normalised weights: kurtosis',(x_all**4).mean()/(x_all**2).mean()**2,'frac>2.5sd',np.mean(abs(x_all)>2.5),'frac>4sd',np.mean(abs(x_all)>4))
print('A) 15-level clipped, one global step ratio d (in row-sd units): d, H, relMSE')
best=None
for d in (0.22,0.26,0.30,0.34,0.38,0.42):
    h,m=evalq(lambda x:d,7); print(f'   d={d:.2f} H={h:.3f} relMSE={m:.5f}')
print('A2) 15-level clipped, per-row MSE-optimal step')
def rowopt(x):
    cands=np.linspace(0.18,0.6,22); best=np.full((x.shape[0],1),np.inf); bd=np.zeros((x.shape[0],1))
    for d in cands:
        e=((x-np.clip(np.round(x/d),-7,7)*d)**2).mean(1,keepdims=True); m=e<best; best[m]=e[m]; bd[m]=d
    return bd
h,m=evalq(rowopt,7); print(f'   H={h:.3f} relMSE={m:.5f}')
print('B) unclipped uniform (entropy coded): d, H, relMSE')
for d in (0.20,0.24,0.28,0.30,0.32,0.36,0.40,0.48):
    h,m=evalq(lambda x:d,0); print(f'   d={d:.2f} H={h:.3f} relMSE={m:.5f}')
print('C) 31-level clip')
for d in (0.24,0.28,0.30,0.32,0.36):
    h,m=evalq(lambda x:d,15); print(f'   d={d:.2f} H={h:.3f} relMSE={m:.5f}')
# D) RDO rounding (rate-penalised) on unclipped grid
print('D) unclipped + rate-penalised rounding (lam in step^2 per bit)')
for d in (0.24,0.28,0.32):
  for lam in (0.03,0.06,0.1):
    x=x_all/d; cc=np.round(x)
    for it in range(4):
        v,n=np.unique(cc,return_counts=True); bits=dict(zip(v,-np.log2(n/n.sum())))
        lo=np.floor(x); hi=lo+1
        bl=np.array([bits.get(a,20.) for a in np.unique(lo)]); bl=bl[np.searchsorted(np.unique(lo),lo)]
        bh=np.array([bits.get(a,20.) for a in np.unique(hi)]); bh=bh[np.searchsorted(np.unique(hi),hi)]
        cc=np.where((x-lo)**2+lam*bl<=(x-hi)**2+lam*bh,lo,hi)
    print(f'   d={d:.2f} lam={lam}: H={H(cc):.3f} relMSE={((x-cc)**2).mean()*d*d:.5f} zero={np.mean(cc==0):.3f}')
