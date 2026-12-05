# Weight-symmetry analysis of the shipped model (Fable 5.2 review, report 01 Sec. 5.3). CPU only.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with PYTHONPATH=<this dir> and /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
# Continuous residual-stream rotation: is there a basis where reader/writer weights are anisotropic or sparse (transform coding gain)?
# Uses shipped int4 codes (tfwc2) and the bf16 parent models/6m.tch. CPU only.
from common import *
import torch, re
E=load(); D={n:a for n,c,a in E}
def gain(ev): ev=np.clip(ev,1e-12,None); return 0.5*np.log2(ev.mean()/np.exp(np.log(ev).mean()))
def kurt(x): x=x-x.mean(); return float((x**4).mean()/(x**2).mean()**2-3)
R=[D[n].astype(np.float64) for n in D if re.search(r'(query|key|value)_projection\.weight\.q|gate_projection\.up\.weight\.q|mlp\.up\.weight\.q|unembedding\.weight\.q',n)]
W=[D[n].astype(np.float64) for n in D if re.search(r'output_projection\.weight\.q|mlp\.down\.weight\.q|^embedding\.weight\.q',n)]
M=np.concatenate(R); ev,V=np.linalg.eigh(M.T@M/len(M))
print('shipped codes, readers stacked',M.shape,'col-cov eig min/max',ev.min(),ev.max(),'transform coding gain bits/weight',gain(ev),'vs diag-only gain',gain(np.diag(M.T@M/len(M))))
print(' kurtosis codes',kurt(M.ravel()),'in PCA basis',kurt((M@V).ravel()))
# per-matrix optimum (each reader gets own basis: not a symmetry, upper bound only)
print(' per-tensor own-basis gain (not realisable jointly):',np.mean([gain(np.linalg.eigvalsh(m.T@m/len(m))) for m in R]))
sd=torch.load('/data20/chandan.singh/hutter/train/fx2-cmix-T/models/6m.tch',map_location='cpu',weights_only=False)
sd=sd.get('model',sd) if isinstance(sd,dict) else sd
ks=[k for k in sd if hasattr(sd[k],'ndim') and sd[k].ndim==2]
Rp=[sd[k].float().numpy().astype(np.float64) for k in ks if re.search(r'(query|key|value)_projection\.weight|gate_projection\.up\.weight|mlp\.up\.weight|unembedding\.weight',k) and sd[k].shape[1]==192]
Rp=[m/np.sqrt((m**2).mean(1,keepdims=True)+1e-20) for m in Rp]
Mp=np.concatenate(Rp); ev,V=np.linalg.eigh(Mp.T@Mp/len(Mp))
print('bf16 parent readers (row-normalised)',Mp.shape,'gain bits/weight',gain(ev),'eig max/min',ev.max()/ev.min(),'kurtosis orig',kurt(Mp.ravel()),'PCA basis',kurt((Mp@V).ravel()))
# writers: rows index residual; rotation mixes rows. Row energies in orig vs PCA basis
Wp=[sd[k].float().numpy().astype(np.float64) for k in ks if re.search(r'output_projection\.weight|mlp\.down\.weight',k) and sd[k].shape[0]==192]
C=sum(w@w.T/w.shape[1] for w in Wp)/len(Wp); ev=np.linalg.eigvalsh(C)
print('bf16 parent writers: output-cov gain bits/weight',gain(ev),'diag-only',gain(np.diag(C)),'eig max/min',ev.max()/ev.min())
