"""Header stream and interlanguage-link stream: what the shipped model pays, and what simple invertible transforms would pay.
(a) timestamp given revision id (causal interpolation from records already coded); (b) interlanguage link titles equal to the page title."""
import numpy as np, re, bisect, math, pickle
R='/data20/chandan.singh/hutter/train_data/ppmd_run/'
src=np.memmap(R+'.ready4cmix',dtype=np.uint8,mode='r'); S=len(src)
MAIN=934209251-39272077; HDR=24698753; LANG=14573306
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
so=np.memmap('src.u32',dtype=np.uint32,mode='r')
cs=np.concatenate([[0],np.cumsum(np.asarray(nats[6:],dtype=np.float64))])
def cost(a,e):  # nats of symbols whose source offset is in [a,e)
    i=np.searchsorted(so,np.uint32(a),'left'); j=np.searchsorted(so,np.uint32(e),'left'); return cs[j]-cs[i]
tail=bytes(src[MAIN:MAIN+HDR+LANG+40]); p=tail.index(b'\n',tail.index(b'\n')+1)+1
hdr=tail[p:p+HDR]; lang=tail[p+HDR:p+HDR+LANG]; h0=MAIN+p; l0=h0+HDR
# ---------- header
recs=[]; off=0; cur=None; field=0
lines=hdr.split(b'\n'); 
for ln in lines:
    if ln.startswith(b'>'): cur={'pid':int(ln[1:])}; recs.append(cur)
    elif ln.startswith(b'revision>'): field=0
    elif ln.startswith(b'contributor>'): field=1
    elif ln.startswith(b'id>'):
        if field==0: cur['rev']=int(ln[3:])
        else: cur['uid']=int(ln[3:])
    elif ln.startswith(b'timestamp>'):
        y=int(ln[10:12]); d,s=ln[12:].split(b':'); cur['t']=((y*372+int(d))*86400+int(s)); cur['ts_off']=(h0+off,h0+off+len(ln)+1)
    elif ln.startswith(b'username>'): cur['user']=ln[9:]
    elif ln.startswith(b'ip>'): cur['ip']=ln[3:]
    off+=len(ln)+1
print('header records',len(recs),'with rev',sum('rev' in r for r in recs),'user',sum('user' in r for r in recs),'ip',sum('ip' in r for r in recs))
n=len(recs); ts_now=sum(cost(*r['ts_off']) for r in recs if 't' in r)
print('timestamp lines: shipped model %.2fM nats = %.1f bits/record = %.0f KB'%(ts_now/1e6, ts_now/n/math.log(2), ts_now/math.log(2)/8e3))
# causal interpolation: predict t from rev using earlier records
keys=[]; vals=[]; res=[]
for r in recs:
    if 't' not in r or 'rev' not in r: continue
    k=bisect.bisect_left(keys,r['rev'])
    if len(keys)>=2:
        if k==0: a,b=0,1
        elif k==len(keys): a,b=k-2,k-1
        else: a,b=k-1,k
        x0,x1,y0,y1=keys[a],keys[b],vals[a],vals[b]
        pred=y0 if x1==x0 else y0+(y1-y0)*(r['rev']-x0)/(x1-x0)
        if k>0 and k<len(keys): pred=min(max(pred,y0),y1)
        res.append(r['t']-int(round(pred)))
    keys.insert(k,r['rev']); vals.insert(k,r['t'])
res=np.array(res); 
print('monotone violations (t not monotone in rev):',int((np.diff(np.array(vals))<0).sum()),'of',len(vals))
a=np.abs(res); print('residual |r| quantiles (s): 50%% %d 90%% %d 99%% %d'%tuple(np.percentile(a,[50,90,99])))
# ideal cost of residuals: sign + log2 bucket (entropy coded, static) + mantissa bits; first half vs second half shows the causal learning curve
def bits(r):
    a=np.abs(r); b=np.where(a==0,0,np.floor(np.log2(np.maximum(a,1))).astype(int)+1)
    c=np.bincount(b); pr=c/c.sum(); H=-(pr[pr>0]*np.log2(pr[pr>0])).sum(); return H+np.mean(np.maximum(b-1,0))+np.mean(a>0)
print('residual coding: %.1f bits/record overall; first 10%% %.1f; last 50%% %.1f'%(bits(res),bits(res[:len(res)//10]),bits(res[len(res)//2:])))
print('  => timestamps would cost %.0f KB instead of %.0f KB'%(bits(res)*len(res)/8e3, ts_now/math.log(2)/8e3))
# user id given username: is it a function?
m={}; viol=0
for r in recs:
    if 'user' in r:
        if r['user'] in m and m[r['user']]!=r.get('uid'): viol+=1
        m.setdefault(r['user'],r.get('uid'))
print('distinct users',len(m),'records with user',sum('user' in r for r in recs),'user->id violations',viol)
# ---------- lang links vs page title. Pages whose <text> has no </text> in main are the ones with a lang group, in order.
main=bytes(src[:MAIN])
titles=[]; 
for mm in re.finditer(rb'    <title>([^\n]*)</title>\n',main): titles.append((mm.start(),mm.group(1)))
print('pages',len(titles))
starts=np.array([t[0] for t in titles]+[MAIN])
closed=np.zeros(len(titles),bool); hastext=np.zeros(len(titles),bool)
for mm in re.finditer(rb'</text>',main): closed[np.searchsorted(starts,mm.start(),'right')-1]=True
for mm in re.finditer(rb'<text xml:space="preserve">',main): hastext[np.searchsorted(starts,mm.start(),'right')-1]=True
open_pages=np.flatnonzero(hastext&~closed)
groups=lang.split(b'</text>\n'); 
if groups[-1]==b'': groups=groups[:-1]
print('lang groups',len(groups),'pages with unclosed text',len(open_pages))
if len(groups)==len(open_pages):
    off=l0; tot=0; eq_n=0; eq_cost=0; eq_first=0; eq_first_cost=0; nlinks=0; title_cost=0; first_cost=0; prefix_cost=0; eq_ci=0; sub_cost=0; sub_n=0
    for g,pi in zip(groups,open_pages):
        T=titles[pi][1]; first=True
        for ln in (g+b'</text>').split(b'\n'):
            L=len(ln)+1
            mm=re.match(rb'\[([a-z\-]+):(.*)\](</text>)?$',ln)
            if mm:
                nlinks+=1; a=off+mm.start(2); e=off+mm.end(2); c=cost(a,e); title_cost+=c; prefix_cost+=cost(off,a)
                if first: first_cost+=c
                if mm.group(2)==T:
                    eq_n+=1; eq_cost+=c
                    if first: eq_first+=1; eq_first_cost+=c
                elif T in mm.group(2) and len(T)>=4: sub_n+=1; sub_cost+=c
                first=False
            off+=L
    print('lang links',nlinks,'title nats %.2fM (first link of group %.2fM), prefix+brackets nats %.2fM'%(title_cost/1e6,first_cost/1e6,prefix_cost/1e6))
    print('links whose title == page title: %d (%.0f%%), nats on them %.2fM = %.0f KB; of which first in group %d, %.2fM nats'%(eq_n,100*eq_n/nlinks,eq_cost/1e6,eq_cost/math.log(2)/8e3,eq_first,eq_first_cost/1e6))
    print('links whose title contains the page title (not equal): %d, nats %.2fM'%(sub_n,sub_cost/1e6))
    print('check: end offset',off,'expected',l0+LANG)
