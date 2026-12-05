# Weight statistics of the shipped model (Fable 5.2 review, report 01 Sec. 5.3): rate proxies (zeroing |c|<=1, 7/11 levels, rate-penalised rounding).
# CPU only. Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
import torch, numpy as np, re, collections
torch.set_num_threads(8)
q=torch.load('models/6m-q4-fp32.tch',map_location='cpu',weights_only=False)
rng=np.random.default_rng(0)
def er(w):
    s=np.linalg.svd(w,compute_uv=False)**2; p=s/s.sum(); c=np.cumsum(p)
    return np.exp(-(p*np.log(p+1e-30)).sum()), np.searchsorted(c,0.9)+1, np.searchsorted(c,0.99)+1
out=collections.defaultdict(list)
for k,v in q.items():
    if k.endswith('.weight') and k[:-6]+'quantize_weight.scale' in q and k.startswith('blocks'):
        out[re.sub(r'blocks\.\d+\.','',k)].append(er(v.numpy()))
for t,l in out.items():
    a=np.array(l); shp=q['blocks.0.'+t].shape
    r=er(rng.standard_normal(shp))
    print(f'{t:45s} {tuple(shp)} eff-rank(entropy) mean {a[:,0].mean():.0f} min {a[:,0].min():.0f}; rank@90% {a[:,1].mean():.0f}; rank@99% {a[:,2].mean():.0f} | gaussian: {r[0]:.0f} {r[1]} {r[2]}')
# q k product for the softmax blocks and KDA
for l in (0,3,5,7,11):
    Q=q[f'blocks.{l}.attention.query_projection.weight'].numpy();K=q[f'blocks.{l}.attention.key_projection.weight'].numpy()
    print(l,'Q^T K eff rank',er(Q.T@K))
# sizes of non-int4 payload
n=collections.Counter()
for k,v in q.items():
    if 'rope' in k: continue
    if k.endswith('.scale'): n['scales' if 'quantize_weight' in k else 'act scales']+=v.numel()
    elif not (k.endswith('.weight') and k[:-6]+'quantize_weight.scale' in q): n[re.sub(r'blocks\.\d+\.','',k)]+=v.numel()
print(n)
