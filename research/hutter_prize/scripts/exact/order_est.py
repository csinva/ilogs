"""Estimate the cost of new_article_order under a run/rank-gap model (static conditional entropies, a lower-ish estimate).
The order is 3,800 descending runs; inside a run the next article is the g-th unused article below the previous one."""
import numpy as np, math, collections, sys
a=np.loadtxt('/data20/chandan.singh/hutter/build/exact/tree/src/readalike_prepr/data/new_article_order',dtype=np.int64)
n=len(a); M=int(a.max())+1
class BIT:
    def __init__(s,n): s.n=n; s.t=[0]*(n+1)
    def add(s,i,v):
        i+=1
        while i<=s.n: s.t[i]+=v; i+=i&-i
    def sum(s,i):
        r=0
        while i>0: r+=s.t[i]; i-=i&-i
        return r
b=BIT(M)
for x in a.tolist(): b.add(x,1)
gaps=[]; start_bits=0.0; prev=None
for x in a.tolist():
    if prev is None or x>prev:
        start_bits+=math.log2(b.sum(M))
        if prev is not None: gaps.append(0)
    else: gaps.append(b.sum(prev)-b.sum(x))
    b.add(x,-1); prev=x
g=np.array(gaps)
def bucket(v): return 0 if v==0 else int(math.log2(v))+1
bk=np.array([bucket(v) for v in g])
mant=sum(max(0,k-1) for k in bk)  # uniform mantissa bits
def condH(sym,ctx):
    c=collections.Counter(zip(ctx,sym)); t=collections.Counter(ctx)
    return -sum(v*math.log2(v/t[k[0]]) for k,v in c.items())
p1=np.r_[0,bk[:-1]]; p2=np.r_[0,0,bk[:-2]]
# position in run
pos=[];k=0
for v in g:
    pos.append(min(k,3)); k=0 if v==0 else k+1
pos=np.array(pos)
for name,ctx in [('none',[0]*len(bk)),('p1',p1.tolist()),('p1,p2',list(zip(p1,p2))),('p1,p2,pos',list(zip(p1,p2,pos)))]:
    h=condH(bk.tolist(),ctx)
    print(f'{name:12s} bucket bits {h/8:9.0f} B + mantissa {mant/8:.0f} B + starts {start_bits/8:.0f} B = {(h+mant+start_bits)/8:.0f} B, contexts {len(set(ctx))}')
