"""Aggregate greedy selections at K cutoffs. MB of S = nats * 0.76 / (8e6 ln 2); dictionary = xz -9e of the first K phrases
(len byte + symbols), counted once (the WRT dictionary travels once, cmix-compressed, inside archive9).
usage: python 04_table.py sel_U_L4 [more prefixes]"""
import sys, lzma, numpy as np
N=586459020; TOT=534390315.0; MBN=0.76/(8e6*np.log(2))
print('sel\tK\tocc(M)\tsym_cov(M)\t%stream\ttokens_removed%\tU_nats(M)\t%loss\tdict_KB\tU_net_MB\tB_nats(M)\tB_net_MB\tmeanlen')
for pre in sys.argv[1:]:
    t=np.loadtxt(pre+'.tsv',skiprows=1,ndmin=2); raw=open(pre+'.phr','rb').read()
    offs=[0]; 
    while offs[-1]<len(raw): offs.append(offs[-1]+1+raw[offs[-1]])
    for K in (100,1000,10000,100000):
        k=min(K,len(t)); x=t[:k]; occ=x[:,3].sum(); cov=(x[:,3]*x[:,1]).sum(); U=x[:,4].sum(); B=x[:,5].sum()
        d=len(lzma.compress(raw[:offs[k]],preset=9|lzma.PRESET_EXTREME))/1e6
        print(f'{pre}\t{k}\t{occ/1e6:.2f}\t{cov/1e6:.1f}\t{100*cov/N:.1f}\t{100*(cov-occ)/N:.1f}\t{U/1e6:.2f}\t{100*U/TOT:.1f}\t{d*1e3:.1f}\t{U*MBN-d:.2f}\t{B/1e6:.3f}\t{B*MBN-d:+.3f}\t{cov/occ:.1f}')
        if k<K: break
