import numpy as np, csv
d=[l.rstrip('\n').split('\t') for l in open('dictwords.tsv')]
rank=np.array([int(x[0]) for x in d]); dc=np.array([int(x[2]) for x in d]); dn=np.array([float(x[3]) for x in d]); dw=[x[1] for x in d]
o=[l.rstrip('\n').split('\t') for l in open('oovwords.tsv')]
ow=[x[0] for x in o]; oc=np.array([int(x[1]) for x in o]); on=np.array([float(x[2]) for x in o]); ol=np.array([len(x) for x in ow])
print('dict: words',len(d),'never used',(dc==0).sum(),'used<5',(dc<5).sum(),'used<20',(dc<20).sum(),'used<50',(dc<50).sum())
for a,b,nm in [(0,80,'1-byte'),(80,3920,'2-byte'),(3920,len(d),'3-byte')]:
    print(nm,'words',b-a,'tokens %.2fM'%(dc[a:b].sum()/1e6),'nats/word %.3f'%(dn[a:b].sum()/dc[a:b].sum()),'min/median count',dc[a:b].min(),np.median(dc[a:b]))
print('OOV (count>=2) by length: len, types, tokens, nats, nats/word, nats/letter')
for L in range(1,13):
    m=ol==L if L<12 else ol>=12
    print(L,m.sum(),oc[m].sum(),'%.2fM'%(on[m].sum()/1e6),'%.2f'%(on[m].sum()/oc[m].sum()),'%.2f'%(on[m].sum()/(oc[m]*ol[m]).sum()))
# frequency-matched: nats per occurrence by count bucket
print('count bucket: 3-byte dict nats/word (n words) | 2-byte | OOV len>=3 nats/word (n types, tokens)')
edges=[2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000,10**7]
m3=rank>=3920; m2=(rank>=80)&(rank<3920); mo=ol>=3
for a,b in zip(edges[:-1],edges[1:]):
    s3=m3&(dc>=a)&(dc<b); s2=m2&(dc>=a)&(dc<b); so=mo&(oc>=a)&(oc<b)
    f=lambda n,c,s: '%.2f (%d)'%(n[s].sum()/max(c[s].sum(),1),s.sum())
    print(f'{a:6d}-{b:8d}  {f(dn,dc,s3):16s} {f(dn,dc,s2):16s} {f(on,oc,so):16s} tokens {oc[so].sum()/1e6:.2f}M nats {on[so].sum()/1e6:.2f}M  avglen {(oc[so]*ol[so]).sum()/max(oc[so].sum(),1):.1f}')
# what if top OOV words (len>=2) by count were in dict: count of tokens covered
idx=np.argsort(-oc); 
for K in [1000,5000,20000,50000,100000]:
    s=idx[:K]; print('top',K,'OOV types by count: tokens %.2fM letters %.2fM nats %.2fM; min count %d'%(oc[s].sum()/1e6,(oc[s]*ol[s]).sum()/1e6,on[s].sum()/1e6,oc[s].min()))
print('top OOV len>=3 by nats:',[(ow[i],int(oc[i]),round(on[i]/oc[i],2)) for i in np.argsort(-on) if ol[i]>=3][:60])
# 3-byte dict words that are least used
print('3-byte words with count<10: ',(m3&(dc<10)).sum(),' tokens',dc[m3&(dc<10)].sum())
# 2-byte-region words used less than the most-used 3-byte words (mis-assignment)
c2=np.sort(dc[m2]); c3=np.sort(dc[m3])[::-1]
k=0
while k<len(c2) and c2[k]<c3[k]: k+=1
print('swappable pairs (2-byte word rarer than a 3-byte word):',k,' tokens moved to shorter codes net: %.2fM'%((c3[:k].sum()-c2[:k].sum())/1e6))
c1=np.sort(dc[:80]); c2d=np.sort(dc[m2])[::-1]; k=0
while k<80 and c1[k]<c2d[k]: k+=1
print('1-byte swappable:',k,'net tokens %.2fM'%((c2d[:k].sum()-c1[:k].sum())/1e6), 'least used 1-byte:',sorted(zip(dc[:80],dw[:80]))[:10])
