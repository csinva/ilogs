"""Header stream by zone: records whose revision id is in time order (new ids) vs ids reassigned in page order (old ids).
Shipped-model bits on the revision-id and timestamp lines against simple predictors (causal, in stream order)."""
import numpy as np, bisect, datetime, math
R='/data20/chandan.singh/hutter/train_data/ppmd_run/'
src=np.memmap(R+'.ready4cmix',dtype=np.uint8,mode='r'); MAIN=934209251-39272077; HDR=24698753
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
so=np.memmap('src.u32',dtype=np.uint32,mode='r')
tail=bytes(src[MAIN:MAIN+HDR+40]); p=tail.index(b'\n',tail.index(b'\n')+1)+1; hdr=tail[p:p+HDR]; h0=MAIN+p
i0=int(np.searchsorted(so,np.uint32(h0))); i1=int(np.searchsorted(so,np.uint32(h0+HDR)))
cs=np.concatenate([[0],np.cumsum(np.asarray(nats[6+i0:6+i1],dtype=np.float64))]); sl=np.asarray(so[i0:i1])
def cost(a,e): return cs[np.searchsorted(sl,np.uint32(a))]-cs[np.searchsorted(sl,np.uint32(e))] if False else cs[np.searchsorted(sl,np.uint32(e))]-cs[np.searchsorted(sl,np.uint32(a))]
pid=[];rev=[];t=[];crev=[];cts=[];cpid=[];field=0;off=h0;cur=0
for ln in hdr.split(b'\n'):
    L=len(ln)+1
    if ln.startswith(b'>'): cur+=int(ln[1:]); pid.append(cur); cpid.append(cost(off,off+L))
    elif ln.startswith(b'revision>'): field=0
    elif ln.startswith(b'contributor>'): field=1
    elif ln.startswith(b'id>') and field==0: rev.append(int(ln[3:])); crev.append(cost(off,off+L))
    elif ln.startswith(b'timestamp>'):
        y=int(ln[10:12]); d,s=ln[12:].split(b':'); d=int(d)
        t.append(int((datetime.datetime(2001+y,d//31+1,d%31+1)-datetime.datetime(2001,1,1)).total_seconds())+int(s)); cts.append(cost(off,off+L))
    off+=L
pid,rev,t,crev,cts,cpid=map(np.array,(pid,rev,t,crev,cts,cpid)); n=len(rev); B=lambda x: x/math.log(2)
print('records',n,'page ids: first',pid[0],'max',pid.max())
print('shipped model bits/record: page id %.1f, rev id %.1f, timestamp %.1f; total KB %.0f / %.0f / %.0f'%(B(cpid.mean()),B(crev.mean()),B(cts.mean()),B(cpid.sum())/8e3,B(crev.sum())/8e3,B(cts.sum())/8e3))
def bits_each(r):
    a=np.abs(r); b=np.where(a==0,0,np.floor(np.log2(np.maximum(a,1))).astype(int)+1)
    c=np.bincount(b); pr=c/c.sum(); return -np.log2(pr[b])+np.maximum(b-1,0)+(a>0)
def causal(x,y):
    keys=[];vals=[];res=np.zeros(len(x),np.int64)
    for q,(a,b) in enumerate(zip(x.tolist(),y.tolist())):
        k=bisect.bisect_left(keys,a)
        if len(keys)>=2:
            i,j=(0,1) if k==0 else (k-2,k-1) if k==len(keys) else (k-1,k)
            x0,x1,y0,y1=keys[i],keys[j],vals[i],vals[j]; pr=y0 if x1==x0 else y0+(y1-y0)*(a-x0)/(x1-x0); res[q]=b-int(round(pr))
        else: res[q]=b
        keys.insert(k,a); vals.insert(k,b)
    return res
# find the id threshold above which time is monotone in rev id
o=np.argsort(rev); v=np.flatnonzero(np.diff(t[o])<-60); thr=rev[o][v[int(len(v)*0.999)]] if len(v) else 0
new=rev>thr; print('threshold rev id',thr,'new-id records %d (%.0f%%), old-id %d'%(new.sum(),100*new.mean(),(~new).sum()))
for nm,m in [('new ids',new),('old ids',~new)]:
    print(nm,': shipped bits/record rev %.1f ts %.1f | KB rev %.0f ts %.0f'%(B(crev[m].mean()),B(cts[m].mean()),B(crev[m].sum())/8e3,B(cts[m].sum())/8e3))
# new ids: timestamp from rev id
r=causal(rev[new],t[new]); be=bits_each(r); print('new ids: timestamp | rev id, causal interpolation: %.1f bits/record (median |r| %d s) -> %.0f KB vs shipped %.0f KB'%(be.mean(),np.median(np.abs(r)),be.sum()/8e3,B(cts[new].sum())/8e3))
# old ids: rev id from page id, timestamp from ?
m=~new; o2=np.argsort(pid[m]); print('old ids: rev id monotone in page id? violations',int((np.diff(rev[m][o2])<0).sum()),'of',m.sum())
r=causal(pid[m],rev[m]); be=bits_each(r); print('old ids: rev id | page id, causal interpolation: %.1f bits/record (median |r| %d) -> %.0f KB vs shipped %.0f KB'%(be.mean(),np.median(np.abs(r)),be.sum()/8e3,B(crev[m].sum())/8e3))
r=causal(rev[m],t[m]); be=bits_each(r); print('old ids: timestamp | rev id: %.1f bits/record vs shipped %.1f'%(be.mean(),B(cts[m].mean())))
# is "old or new" itself predictable? the flag costs at most 1 bit/record = %d KB
print('zone flag upper cost %.0f KB'%(n/8e3))
