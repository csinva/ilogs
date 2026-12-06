import numpy as np
z=np.load('attrib.npz'); cnt,tot=z['cnt'],z['tot']; LEX=list(z['LEX']); CTX=list(z['CTX']); N=cnt.sum(); T=tot.sum()
MB=lambda n: n/np.log(2)/8e6*0.76   # nats -> MB of S at pass-through 0.76
def row(name,c,t): print(f'{name:28s} {c/1e6:9.2f}M {100*c/N:6.2f}% {t/1e6:8.2f}Mn {100*t/T:6.2f}% {t/max(c,1):6.3f} n/s  {MB(t):6.2f}MB')
print('== by lexical type'); [row(LEX[i],cnt[i].sum(),tot[i].sum()) for i in range(len(LEX)) if cnt[i].sum()]
print('== by context'); [row(CTX[j],cnt[:,j].sum(),tot[:,j].sum()) for j in range(len(CTX)) if cnt[:,j].sum()]
print('== top cells'); 
o=np.argsort(-tot.ravel())[:45]
for k in o: i,j=divmod(k,len(CTX)); row(LEX[i]+'/'+CTX[j],cnt[i,j],tot[i,j])
print('== punctuation bytes (wrt byte values <0x80, non-alnum)')
bc,bn=z['byt_c'],z['byt_n']
for b in np.argsort(-bn)[:60]:
    if b<128 and not chr(b).isalnum(): row(repr(chr(b)),bc[b],bn[b])
