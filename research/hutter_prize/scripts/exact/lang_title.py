"""Interlanguage block: how much of it is the page's own title? (exact transform candidate, tail only)
Groups of the lang block (each ends with a line holding </text>) are matched in order to the body pages whose text has
no </text> (their tail was moved). For each link line '[xx:T]' with T == page title, the nats of the T symbols are the
gross saving of replacing T by nothing ('[xx:]'); the new cost is a binary decision per link, estimated with an adaptive
model with context (previous link of the group was equal / first link). All nats are the shipped transformer's."""
import re, sys, math, numpy as np, collections
import tail_lib as T
L = T.L
lines, kind, nats, elen = T.load()
li = np.nonzero(kind == 'lang')[0]
# per-symbol nats of the lang block
st_len = int(elen.sum()); na = np.memmap(T.NATS, dtype=np.float32, mode='r')
import os
n = os.path.getsize(T.WRT); sym = np.asarray(na[n - st_len + 6: n + 6], dtype=np.float64); off = np.r_[0, np.cumsum(elen)]
cd = L.Codec(L.english(), 'wrt')
# titles of pages whose tail was moved, in body order
titles = []; cur = None; has_text_end = False; in_page = False
f = open(T.R4, 'rb'); body_left = L.MAIN
buf = b''
def body_lines():
    left = L.MAIN; rem = b''
    while left > 0:
        b = f.read(min(1 << 26, left)); left -= len(b); ls = (rem + b).split(b'\n'); rem = ls.pop()
        for l in ls: yield l
    if rem: yield rem
npages = 0; st = None
for l in body_lines():
    if l.startswith(b'    <title>'):
        if st is not None and st[1] == 1 and st[2] == 0: titles.append(st[0])
        st = [l[11:l.rindex(b'</title>')], 0, 0]; npages += 1
    if st is None: continue
    if b'<text ' in l:
        st[1] += 1
        if b'<text xml:space="preserve" />' in l: st[2] += 1
    if b'</text>' in l: st[2] += 1
if st[1] == 1 and st[2] == 0: titles.append(st[0])
groups = []; g = []
for i in li:
    g.append(i)
    if b'</text>' in lines[i]: groups.append(g); g = []
print('pages', npages, 'pages with moved tail', len(titles), 'groups', len(groups), 'leftover lines', len(g))
assert len(titles) == len(groups)
LINK = re.compile(rb'^\[([a-z\-]+):(.*?)\](</text>)?\n$', re.S)
tot_link = eq = 0; gross = 0.0; new_bits = 0.0; cnt = collections.defaultdict(lambda: [0.5, 0.5]); eq_nats_line = 0.0; all_link_nats = 0.0
variants = collections.Counter(); first_eq = 0; nfirst = 0
for t, g in zip(titles, groups):
    prev = 2; neq_run = 0
    for i in g:
        m = LINK.match(lines[i])
        if not m: prev = 2; continue
        tot_link += 1; all_link_nats += nats[i]; e = int(m.group(2) == t)
        c = cnt[(prev, m.group(1), min(neq_run, 3))]; p = c[e] / (c[0] + c[1]); new_bits += -math.log(p); c[e] += 1
        if prev == 2: nfirst += 1; first_eq += e
        if e:
            eq += 1; eq_nats_line += nats[i]
            pre = cd.encode(b'[' + m.group(1) + b':'); full = cd.encode(lines[i]); suf = cd.encode(b']' + (m.group(3) or b'') + b'\n')
            if full.startswith(pre) and full.endswith(suf) and len(full) == elen[i]:
                s = sym[off[i] + len(pre): off[i + 1] - len(suf)]; gross += s.sum()
            else: variants['enc mismatch'] += 1
        neq_run = 0 if e else neq_run + 1
        prev = e
KB = T.KB
print(f'link lines {tot_link}, all link nats {all_link_nats/KB:.1f} KB; equal to page title {eq} ({eq/tot_link:.1%}); first link of group equal {first_eq}/{nfirst}')
print(f'nats of equal-title lines {eq_nats_line/KB:.1f} KB, of which the title symbols {gross/KB:.1f} KB; flag cost (adaptive, ctx = previous link equal, language, run of unequal links) {new_bits/KB:.1f} KB')
print(f'estimated net saving {(gross-new_bits)/KB:.1f} KB (transformer nats); encoding mismatches {dict(variants)}')
