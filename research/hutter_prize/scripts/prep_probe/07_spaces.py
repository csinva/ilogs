"""Space stuffing: how many spaces sit directly before a word (droppable if a word implies a leading space), how many words would need a 'no space' mark, and the nats now spent on those spaces."""
import numpy as np
lex=np.memmap('lex.u8',dtype=np.uint8,mode='r'); wrt=np.memmap('wrt.u8',dtype=np.uint8,mode='r')
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
N=len(lex); CH=100_000_000; R=dict(words=0,sp_before=0,nosp=0,nosp_after_word=0,nats_sp=0.0,nats_first_after_sp=0.0,nats_first_nosp=0.0,nosp_by_prev={})
prevtail=None
for s in range(0,N,CH):
    a=max(s-2,0); l=np.asarray(lex[a:s+CH]); w=np.asarray(wrt[a:s+CH]); x=np.asarray(nats[6+a:6+s+CH])
    flag=(l==6)|(l==7); first=(l==0)|(l==1)|(l==3)|(l==13)   # first symbol of a word body (partial words ignored)
    prev_flag=np.r_[False,flag[:-1]]
    start=np.where(first&prev_flag,False,first)|flag            # token start = flag if present else first body symbol
    start[: (s-a)]=False
    idx=np.flatnonzero(start); p=l[idx-1]; sp=p==16
    R['words']+=len(idx); R['sp_before']+=int(sp.sum()); R['nosp']+=int((~sp).sum())
    R['nats_sp']+=float(x[idx[sp]-1].sum()); R['nats_first_after_sp']+=float(x[idx[sp]].sum()); R['nats_first_nosp']+=float(x[idx[~sp]].sum())
    pw=w[idx[~sp]-1]; u,c=np.unique(pw,return_counts=True)
    for k,v in zip(u,c): R['nosp_by_prev'][int(k)]=R['nosp_by_prev'].get(int(k),0)+int(v)
tot_sp=127.75e6
print({k:v for k,v in R.items() if k!='nosp_by_prev'})
print('spaces before a word: %.1fM of %.1fM spaces; nats on them %.2fM; words not preceded by a space: %.1fM'%(R['sp_before']/1e6,tot_sp/1e6,R['nats_sp']/1e6,R['nosp']/1e6))
top=sorted(R['nosp_by_prev'].items(),key=lambda t:-t[1])[:14]; print('previous byte of no-space words:',[(chr(k) if k<128 else hex(k),round(v/1e6,2)) for k,v in top])
