# Weight statistics of the shipped model (Fable 5.2 review, report 01 Sec. 5.3): non-int4 payload: fp32 tensors, scales, names.
# CPU only. Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
import torch, numpy as np
q=torch.load('models/6m-q4-fp32.tch',map_location='cpu',weights_only=False)
for l in range(12):
    Q=q[f'blocks.{l}.attention.query_projection.weight'].numpy();K=q[f'blocks.{l}.attention.key_projection.weight'].numpy()
    e=np.sort((np.linalg.norm(Q,axis=1)*np.linalg.norm(K,axis=1)))[::-1]; c=np.cumsum(e)/e.sum()
    e2=np.sort((np.linalg.norm(Q,axis=1)**2*np.linalg.norm(K,axis=1)**2))[::-1]; c2=np.cumsum(e2)/e2.sum()
    s=np.linalg.svd(Q.T@K,compute_uv=False)**2; cs=np.cumsum(s)/s.sum()
    print(l,'rows (q/k dims) for 90/99/99.9% of |q_i||k_i|:',np.searchsorted(c,[.9,.99,.999])+1,' of squared:',np.searchsorted(c2,[.9,.99,.999])+1,' QtK svd rank 99/99.9%:',np.searchsorted(cs,[.99,.999])+1)
