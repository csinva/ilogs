"""Verify the re-encoded stream against ppmd-bytes.uint8 and attribute the shipped model's nats to lexical x context categories."""
import numpy as np, json
D='/data20/chandan.singh/hutter/train_data/'; N=586459020
sym=np.memmap(D+'ppmd-bytes.uint8',dtype=np.uint8,mode='r')
perm=np.memmap('perm.u8',dtype=np.uint8,mode='r'); lex=np.memmap('lex.u8',dtype=np.uint8,mode='r'); ctx=np.memmap('ctx.u8',dtype=np.uint8,mode='r')
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
vals=np.flatnonzero(np.bincount(perm,minlength=256)|np.bincount(np.frombuffer(bytes(sym[:6]),dtype=np.uint8)*0+0,minlength=256)*0)
print('distinct in body',len(vals),'header syms',sym[:6].tolist())
# vocab = distinct bytes of temp file incl. the 6 header bytes; try to find a consistent map
CH=50_000_000; ok=True; m=np.full(256,-1,int)
for s in range(0,N-6,CH):
    a=np.asarray(sym[6+s:6+s+CH]); b=np.asarray(perm[s:s+CH])
    key=np.unique(b.astype(np.int32)*256+a)
    for k in key:
        bb,aa=k>>8,k&255
        if m[bb]==-1: m[bb]=aa
        elif m[bb]!=aa: ok=False
print('consistent byte->index map:',ok, 'mapped',(m>=0).sum(),'monotone',bool(np.all(np.diff(m[m>=0])>0)))
np.save('byte2idx.npy',m)
LEX='code1 code2a code2b code3a code3b code3c capflag upflag endup escape u8lead u8cont escother oov1 oovrest digit space newline punct partletter hdr'.split()
CTX='prose link extlink url template table html math heading xmltag title comment redirect h_pageid h_revid h_ts h_user h_userid h_ip h_other lang intro coda catlink imglink entity'.split()
cnt=np.zeros((len(LEX),len(CTX))); tot=np.zeros_like(cnt); byt_c=np.zeros(256); byt_n=np.zeros(256)
wrt=np.memmap('wrt.u8',dtype=np.uint8,mode='r')
for s in range(0,N-6,CH):
    l=np.asarray(lex[s:s+CH]).astype(np.int64); c=np.asarray(ctx[s:s+CH]); x=np.asarray(nats[6+s:6+s+CH]).astype(np.float64)
    k=l*len(CTX)+c
    cnt+=np.bincount(k,minlength=cnt.size).reshape(cnt.shape); tot+=np.bincount(k,weights=x,minlength=cnt.size).reshape(cnt.shape)
    w=np.asarray(wrt[s:s+CH]); byt_c+=np.bincount(w,minlength=256); byt_n+=np.bincount(w,weights=x,minlength=256)
print('total nats',tot.sum(),'per sym',tot.sum()/N, 'hdr6 nats',float(nats[:6].sum()))
np.savez('attrib.npz',cnt=cnt,tot=tot,byt_c=byt_c,byt_n=byt_n,LEX=LEX,CTX=CTX)
