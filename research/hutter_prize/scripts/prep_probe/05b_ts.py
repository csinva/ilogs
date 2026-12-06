"""Timestamp given revision id, in detail (the header stream only; no nats needed)."""
import numpy as np, bisect
R='/data20/chandan.singh/hutter/train_data/ppmd_run/'
src=np.memmap(R+'.ready4cmix',dtype=np.uint8,mode='r'); MAIN=934209251-39272077; HDR=24698753
tail=bytes(src[MAIN:MAIN+HDR+40]); p=tail.index(b'\n',tail.index(b'\n')+1)+1; hdr=tail[p:p+HDR]
rev=[];t=[];field=0
for ln in hdr.split(b'\n'):
    if ln.startswith(b'revision>'): field=0
    elif ln.startswith(b'contributor>'): field=1
    elif ln.startswith(b'id>') and field==0: rev.append(int(ln[3:]))
    elif ln.startswith(b'timestamp>'):
        y=int(ln[10:12]); d,s=ln[12:].split(b':'); d=int(d); mo=d//31; day=d%31
        import datetime
        t.append(int((datetime.datetime(2001+y,mo+1,day+1)-datetime.datetime(2001,1,1)).total_seconds())+int(s))
rev=np.array(rev); t=np.array(t); print(len(rev),len(t))
o=np.argsort(rev); ts=t[o]; rs=rev[o]; v=np.flatnonzero(np.diff(ts)<0)
print('violations in id order',len(v)); print('examples',[(int(rs[i]),int(ts[i]),int(rs[i+1]),int(ts[i+1])) for i in v[:5]], [(int(rs[i]),int(ts[i]),int(rs[i+1]),int(ts[i+1])) for i in v[-5:]])
print('violations by rev decile:',np.histogram(rs[v],bins=np.percentile(rs,np.arange(0,101,10)))[0])
def bits(r):
    a=np.abs(r); b=np.where(a==0,0,np.floor(np.log2(np.maximum(a,1))).astype(int)+1)
    c=np.bincount(b); pr=c/c.sum(); H=-(pr[pr>0]*np.log2(pr[pr>0])).sum(); return H+np.mean(np.maximum(b-1,0))+np.mean(a>0)
# (1) non-causal: leave-one-out interpolation between sorted neighbours
pred=(ts[:-2]+ (ts[2:]-ts[:-2])*((rs[1:-1]-rs[:-2])/np.maximum(rs[2:]-rs[:-2],1))); r=ts[1:-1]-np.round(pred).astype(np.int64)
print('leave-one-out neighbour interpolation: %.1f bits; |r| median %d s, 90%% %d s'%(bits(r),np.median(np.abs(r)),np.percentile(np.abs(r),90)))
# (2) causal in stream order
keys=[];vals=[];res=[]
for a,b in zip(rev.tolist(),t.tolist()):
    k=bisect.bisect_left(keys,a)
    if len(keys)>=2:
        i,j=(0,1) if k==0 else (k-2,k-1) if k==len(keys) else (k-1,k)
        x0,x1,y0,y1=keys[i],keys[j],vals[i],vals[j]; pr=y0 if x1==x0 else y0+(y1-y0)*(a-x0)/(x1-x0)
        res.append(b-int(round(pr)))
    keys.insert(k,a); vals.insert(k,b)
res=np.array(res); n=len(res)
print('causal interpolation: %.1f bits overall; by fifth of the stream:'%bits(res),[round(bits(res[i*n//5:(i+1)*n//5]),1) for i in range(5)])
print('|r| quantiles 50/90/99:',np.percentile(np.abs(res),[50,90,99]))
# (3) static piecewise-linear map with K knots (table shipped in the binary)
for K in [64,256,1024,4096]:
    q=np.linspace(0,len(rs)-1,K).astype(int); pr=np.interp(rev,rs[q],ts[q]); r=t-np.round(pr).astype(np.int64)
    print('static %d-knot map: %.1f bits/record (+%.1f KB table)'%(K,bits(r),K*6/1e3))
