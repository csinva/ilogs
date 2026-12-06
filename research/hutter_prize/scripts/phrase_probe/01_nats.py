"""Per-position nats of the shipped model over the whole stream.
nats[i] = -ln P[i-1, sym[i]] (row k of the probs file is the distribution of token k+1); 0 at each article's first symbol.
Output: nats.f32 (float32 [n])."""
import numpy as np, sys
from multiprocessing import Pool
V=205; D='/data20/chandan.singh/hutter/'
PROBS=D+'probs/6mq4.v2.f16'; SYM=D+'train_data/ppmd-bytes.uint8'
n=586459020; CH=2_000_000
def work(s):
    sym=np.memmap(SYM,dtype=np.uint8,mode='r'); P=np.memmap(PROBS,dtype=np.float16,mode='r').reshape(-1,V)
    e=min(s+CH,n-1); idx=np.arange(s,e)
    q=P[s:e][np.arange(e-s),sym[s+1:e+1]].astype(np.float32)
    out=np.memmap('nats.f32',dtype=np.float32,mode='r+'); out[s+1:e+1]=-np.log(np.maximum(q,1e-7)); out.flush()
    return (q==0).sum()
if __name__=='__main__':
    out=np.memmap('nats.f32',dtype=np.float32,mode='w+',shape=(n,)); del out
    with Pool(48) as p: z=sum(p.imap_unordered(work,range(0,n-1,CH)))
    out=np.memmap('nats.f32',dtype=np.float32,mode='r+'); b=np.fromfile(D+'train_data/article-boundaries.int32',dtype=np.int32)
    out[b[:-1]]=0; out.flush()
    print('zero-prob',z,'total nats',out.sum(dtype=np.float64),'mean per predicted',out.sum(dtype=np.float64)/(n-len(b)+1))
