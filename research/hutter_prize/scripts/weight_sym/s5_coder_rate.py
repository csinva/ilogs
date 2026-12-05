# Cost of the int4 codes of a weight file under the coder's adaptive 4-bit tree with other probability precision and
# adaptation rate (stock: 11-bit probabilities, shift 5; row 1 reproduces the int4 bytes of common.cost). CPU, about 2 min.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T:  python s5_coder_rate.py [file.tfwc2]
import sys, math, numpy as np
sys.path.insert(0,'.')
from pysrc import weights_compress as wc
F=sys.argv[1] if len(sys.argv)>1 else 'models/6m-q4-fp32.tfwc2'
d=wc.read_tensor_file_v2(F)
seen={}; syms=[]
from pysrc.export_weights import DTYPE_FLOAT32
for n,(c,a) in d.items():
    if wc._pick_encoding(n,c,np.ascontiguousarray(a),seen)==wc.ENC_INT4: syms.append(a.astype(np.int32).ravel()+7)
    if c==DTYPE_FLOAT32: seen[n]=a
x=np.concatenate(syms); N=x.size
p=np.bincount(x,minlength=16)/N; H=-(p[p>0]*np.log2(p[p>0])).sum()
print('n',N,'static bytes',N*H/8)
# the 4 binary decisions: node index and bit, vectorised per node (each node's sequence is independent)
node=np.ones(N,np.int64); nodes=[];bits=[]
for k in (3,2,1,0):
    b=(x>>k)&1; nodes.append(node.copy()); bits.append(b); node=(node<<1)|b
nodes=np.concatenate(nodes); bits=np.concatenate(bits)
def cost(P,sh,sh0=None):
    tot=0.0; one=1<<P
    for nd in np.unique(nodes):
        bs=bits[nodes==nd].tolist(); pr=one>>1; t=0.0; i=0
        for b in bs:
            s=sh if sh0 is None else min(sh, sh0+ (i.bit_length()>>1)); i+=1
            if b==0: t-=math.log2(pr/one); pr+=(one-pr)>>s
            else: t-=math.log2((one-pr)/one); pr-=pr>>s
        tot+=t
    return tot/8
for P,sh,sh0 in ((11,5,None),(12,6,None),(15,7,None),(16,8,None),(16,9,None),(16,10,4),(22,14,4)):
    c=cost(P,sh,sh0); base=c if (P,sh,sh0)==(11,5,None) else base
    print(f'prob bits {P} shift {sh} warm {sh0}: {c:,.0f} B  ({c*8/N:.4f} bits/weight, vs stock {c-base:+,.0f} B per copy)')
