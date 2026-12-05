# Weight-symmetry analysis of the shipped model (Fable 5.2 review, report 01 Sec. 5.3). CPU only.
# Run from /data20/chandan.singh/hutter/train/fx2-cmix-T with PYTHONPATH=<this dir> and /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.
# Shared helpers: load the shipped FX2TFWC2 weight file and emulate its adaptive coder's cost (bits) per tensor.
import sys, math, numpy as np, collections
sys.path.insert(0,'/data20/chandan.singh/hutter/train/fx2-cmix-T')
from pysrc import weights_compress as wc
from pysrc.export_weights import DTYPE_BF16_BITS, DTYPE_FLOAT32, DTYPE_INT8, DTYPE_INT32
F='/data20/chandan.singh/hutter/train/fx2-cmix-T/models/6m-q4-fp32.tfwc2'
def load():
    d=wc.read_tensor_file_v2(F)
    return [(n,c,a) for n,(c,a) in d.items()]
LOG=[-math.log2(p/2048) if p>0 else 99 for p in range(2049)]
class Cost:
    def __init__(s): s.bits=0.0
    def bit(s,probs,idx,bit):
        p=probs[idx]
        if bit==0: s.bits+=LOG[p]; probs[idx]=p+((2048-p)>>5)
        else: s.bits+=LOG[2048-p]; probs[idx]=p-(p>>5)
    def tree(s,probs,nbits,sym):
        node=1
        for k in range(nbits-1,-1,-1):
            b=(sym>>k)&1; s.bit(probs,node,b); node=(node<<1)|b
def cost(entries):
    """returns total bytes and per-tensor dict name->(encoding,bytes) emulating write_tensor_file_v2"""
    m=wc._Models(); out={}; seen={}; hdr=0.0
    for name,code,arr in entries:
        c=Cost(); data=np.ascontiguousarray(arr); e=name.encode()
        def pm(b): c.tree(m.meta_tree(),8,b); m.meta_prev=b
        pm(len(e)); c2=c1=0
        for ch in e: c.tree(m.name_tree(c2,c1),8,ch); c2,c1=c1,ch
        pm(code); pm(data.ndim)
        for d in data.shape:
            for k in range(4): pm((d>>(8*k))&0xFF)
        enc=wc._pick_encoding(name,code,data,seen); pm(enc); hdr+=c.bits; c.bits=0
        if enc==wc.ENC_INT4:
            for v in (data.astype(np.int32).ravel()+7).tolist(): c.tree(m.int4,4,v)
        elif enc==wc.ENC_BF16:
            for v in data.reshape(-1).tolist():
                hi=v>>8; c.tree(m.bf16_hi,8,hi); c.tree(m.bf16_lo_tree(hi),8,v&0xFF)
        elif enc==wc.ENC_PLANE4:
            for i,b in enumerate(data.tobytes()): c.tree(m.plane[i&3],8,b)
        elif enc in (wc.ENC_ROPE_SIN,wc.ENC_ROPE_COS): pass
        else:
            for b in data.tobytes(): c.tree(m.raw,8,b)
        if code==DTYPE_FLOAT32: seen[name]=data
        out[name]=(enc,c.bits/8)
    return hdr/8+sum(v[1] for v in out.values()), hdr/8, out
def bf16_to_f32(u): return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)
