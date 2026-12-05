"""Digits: nats by digit-run length and position, years, and the derivable numbers of the census-bot (rambot) town articles."""
import numpy as np, re, math
R='/data20/chandan.singh/hutter/train_data/ppmd_run/'
nats=np.memmap('/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_phrase/nats.f32',dtype=np.float32,mode='r')
lex=np.memmap('lex.u8',dtype=np.uint8,mode='r'); wrt=np.memmap('wrt.u8',dtype=np.uint8,mode='r'); ctx=np.memmap('ctx.u8',dtype=np.uint8,mode='r')
N=len(lex); MAINSYM=int(np.searchsorted(np.memmap('src.u32',dtype=np.uint32,mode='r'),np.uint32(934209251-39272077)))
d=(np.asarray(lex[:MAINSYM])==15); x=np.asarray(nats[6:6+MAINSYM],dtype=np.float64)
st=np.flatnonzero(d&~np.r_[False,d[:-1]]); en=np.flatnonzero(d&~np.r_[d[1:],False])+1; ln=en-st
cs=np.concatenate([[0],np.cumsum(np.where(d,x,0))]); rn=cs[en]-cs[st]
print('main body: digit runs %.2fM, digits %.2fM, nats %.2fM'%(len(st)/1e6,ln.sum()/1e6,rn.sum()/1e6))
for L in range(1,9):
    m=ln==L if L<8 else ln>=8; print('run len',L,'runs %.2fM nats %.2fM nats/run %.2f nats/digit %.2f'%(m.sum()/1e6,rn[m].sum()/1e6,rn[m].mean(),rn[m].sum()/ln[m].sum()))
m4=ln==4; f=np.asarray(wrt[st[m4]]); f2=np.asarray(wrt[st[m4]+1]); yr=((f==ord('1'))&(f2>=ord('5')))|((f==ord('2'))&(f2==ord('0')))
print('4-digit years 15xx-20xx: %.2fM runs, nats %.2fM, nats/year %.2f; per digit position:'%(yr.sum()/1e6,rn[m4][yr].sum()/1e6,rn[m4][yr].mean()),[round(float(x[st[m4][yr]+k].mean()),2) for k in range(4)])
del d,cs
# ---- rambot derivable numbers
src=np.memmap(R+'.ready4cmix',dtype=np.uint8,mode='r'); MAIN=934209251-39272077; main=bytes(src[:MAIN])
so=np.memmap('src.u32',dtype=np.uint32,mode='r'); c2=np.concatenate([[0],np.cumsum(x)])
def cost(a,e): return c2[np.searchsorted(so,np.uint32(e))]-c2[np.searchsorted(so,np.uint32(a))]
def f(s): return float(s.replace(b',',b''))
tot=0
# coordinates: DMS from decimal
n=0;ok=0;c=0
for m in re.finditer(rb'(\d+)&&\xc2\xb0(\d+)\'(\d+)" (North|South), (\d+)&&\xc2\xb0(\d+)\'(\d+)" (West|East) \((-?[\d.]+), (-?[\d.]+)\)',main):
    n+=1; c+=cost(m.start(1),m.end(8))
    def dms(v): v=abs(v); D=int(v); M=int((v-D)*60); S=int(round((v-D-M/60)*3600)); return D,M,S
    try:
        a=dms(float(m.group(9))); b=dms(float(m.group(10)))
        ok+= (a==(int(m.group(1)),int(m.group(2)),int(m.group(3)))) and (b==(int(m.group(5)),int(m.group(6)),int(m.group(7))))
    except: pass
print('coords DMS + decimal: %d, DMS exactly derivable (my rule) %d; nats on DMS part %.2fM = %.0f KB'%(n,ok,c/1e6,c/math.log(2)/8e3)); tot+=c
n=0;ok=0;c=0
for m in re.finditer(rb'([\d.,]+) (?:\[square kilometre\|)?km&&sup2;\]? \(([\d.,]+) (?:\[square mile\|)?mi&&sup2;',main):
    n+=1; c+=cost(m.start(2),m.end(2))
    try: ok+= abs(f(m.group(1))*0.386102-f(m.group(2)))<=0.1+1e-9
    except: pass
print('areas km2 (mi2): %d, mi2 within 0.1 of km2*0.3861: %d; nats on mi2 number %.2fM = %.0f KB'%(n,ok,c/1e6,c/math.log(2)/8e3)); tot+=c
n=0;ok=0;c=0
for m in re.finditer(rb'([\d.,]+)/km&&sup2; \(([\d.,]+)/mi&&sup2;\)',main):
    n+=1; c+=cost(m.start(2),m.end(2))
    try: ok+= abs(f(m.group(1))*2.589988-f(m.group(2)))<=0.25
    except: pass
print('densities /km2 (/mi2): %d, within 0.25: %d; nats on /mi2 number %.2fM = %.0f KB'%(n,ok,c/1e6,c/math.log(2)/8e3)); tot+=c
n=0;c=0
for m in re.finditer(rb'The total area is ([\d.]+)% water',main): n+=1; c+=cost(m.start(1),m.end(1))
print('%% water: %d, nats %.2fM = %.0f KB'%(n,c/1e6,c/math.log(2)/8e3)); tot+=c
print('rambot derivable total: %.2fM nats = %.0f KB coded = %.2f MB of S at 0.76'%(tot/1e6,tot/math.log(2)/8e3,tot/math.log(2)/8e6*0.76))
# whole rambot articles
n=0;c=0
for m in re.finditer(rb'As of the \[census\][^\n]*\n\n[^\n]*\n\n[^\n]*\n\n[^\n]*\n',main): n+=1; c+=cost(m.start(),m.end())
print('rambot demographics blocks: %d, nats %.2fM (%.1f nats each)'%(n,c/1e6,c/max(n,1)))
