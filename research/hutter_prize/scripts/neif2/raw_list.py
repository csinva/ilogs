#!/usr/bin/env python3
"""List the tensors of a decoded neif2 weight file (FX2TFW01 raw layout, from np2_container.py read)
grouped by canonical name: count, dtype, shapes, elements.  usage: raw_list.py <file.raw>"""
import re, struct, sys, collections
import numpy as np
DT = {0: np.int8, 1: np.uint16, 2: np.float32, 3: np.int32}
def read_raw(path):
    d = open(path, "rb").read(); assert d[:8] == b"FX2TFW01"
    n, = struct.unpack_from("<I", d, 8); p = 12; out = []
    for _ in range(n):
        l, = struct.unpack_from("<I", d, p); p += 4
        name = d[p:p+l].decode(); p += l
        code = d[p]; p += 1
        nd, = struct.unpack_from("<I", d, p); p += 4
        shape = struct.unpack_from("<%dI" % nd, d, p); p += 4 * nd
        cnt = int(np.prod(shape)) if nd else 1
        a = np.frombuffer(d, DT[code], cnt, p).reshape(shape); p += a.nbytes
        out.append((name, code, a))
    assert p == len(d)
    return out
if __name__ == "__main__":
    g = collections.OrderedDict(); tot = collections.Counter()
    for name, code, a in read_raw(sys.argv[1]):
        cn = re.sub(r"^blocks\.\d+\.", "blocks.#.", name)
        e = g.setdefault((cn, code), [0, set(), 0]); e[0] += 1; e[1].add(a.shape); e[2] += a.size
        tot[code] += a.size
    for (cn, code), (k, shapes, el) in g.items():
        print(f"{cn:60s} dt{code} x{k:3d} elems {el:9d} shapes {sorted(shapes)[:3]}")
    print("elements by dtype (0 int8, 1 bf16, 2 f32, 3 i32):", dict(tot))
