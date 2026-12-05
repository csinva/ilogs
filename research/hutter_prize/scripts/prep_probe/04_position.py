"""Loss by position inside an article (cold start) and by article length."""
import numpy as np
D='/data20/chandan.singh/hutter/train_data/'
b=np.fromfile(D+'article-boundaries.int32',dtype=np.int32).astype(np.int64); N=b[-1]
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
L=np.diff(b); print('chunks',len(L),'median len',np.median(L),'mean',L.mean(),'max',L.max(),'last 3',L[-3:])
ctx=np.memmap('ctx.u8',dtype=np.uint8,mode='r')
# main-body articles only (exclude the tail chunk(s))
tail_start=b[-3]

main=np.arange(len(L)-2)
edges=np.array([0,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,1<<17,1<<30])
cs=np.zeros(len(edges)-1); cn=np.zeros(len(edges)-1)
csum=np.cumsum(np.asarray(nats,dtype=np.float64)); csum=np.concatenate([[0],csum])
for k in range(len(edges)-1):
    a=np.minimum(b[main]+edges[k],b[main+1]); e=np.minimum(b[main]+edges[k+1],b[main+1])
    cs[k]=(e-a).sum(); cn[k]=(csum[e]-csum[a]).sum()
tot=cn.sum()/cs.sum(); print('main body mean nats/sym %.4f'%tot)
steady=cn[8:].sum()/cs[8:].sum()
for k in range(len(edges)-1): print(f'pos {edges[k]:6d}-{edges[k+1]:10d} syms {cs[k]/1e6:8.2f}M  nats/sym {cn[k]/cs[k]:.3f}  excess over >=4096 level: {(cn[k]-steady*cs[k])/1e6:7.2f}M nats')
print('steady',steady)
# by article length
for a,e in [(0,256),(256,1024),(1024,4096),(4096,16384),(16384,1<<30)]:
    m=main[(L[main]>=a)&(L[main]<e)]; s=L[m].sum(); n=(csum[b[m+1]]-csum[b[m]]).sum(); print(f'len {a}-{e}: articles {len(m)} syms {s/1e6:.1f}M nats/sym {n/s:.3f} nats {n/1e6:.1f}M')
