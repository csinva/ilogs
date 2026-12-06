"""Find dictionary words whose code bytes the neif2 source hard-codes (hex byte arrays, long hex constants, string escapes).
Prints rank, word, file:line for every 2/3-byte code word found; 1-byte codes (band 1) are fixed in the regroup anyway.
usage: python3 find_hardcoded.py <neif2 src dir> <english.dic> [out.json]"""
import json, re, sys, os
src, dic = sys.argv[1], sys.argv[2]
words = re.findall(rb'[a-z]+', open(dic, 'rb').read())
N1, N2, N3 = 80, 3920, 44880
def code(r):
    if r < N1: return bytes([0x80 + r])
    if r < N2: return bytes([0xD0 + (r - N1) // 80, 0x80 + r % 80])
    if r < N3: k = r - N2; return bytes([0xF0 + k // 2560, 0xD0 + (k // 80) % 32, 0x80 + k % 80])
    k = r - N3; return bytes([0xF0 + k // 1280, 0xF0 + (k // 80) % 16, 0x80 + k % 80])
c2w = {code(r): r for r in range(len(words)) if r >= N1}
HEX = re.compile(r'0x([0-9a-fA-F]+)')
ESC = re.compile(r'(?:\\x[0-9a-fA-F]{2})+')
found = {}
for root, _, fs in os.walk(src):
    for f in fs:
        if not f.endswith(('.h', '.cpp', '.inc', '.cc')): continue
        p = os.path.join(root, f)
        for ln, line in enumerate(open(p, encoding='latin-1'), 1):
            seqs = []
            hx = HEX.findall(line)
            # a run of byte-sized literals on the line -> one sequence; each long constant -> its big-endian bytes
            bs = [int(h, 16) for h in hx if len(h) <= 2]
            if bs: seqs.append(bytes(bs))
            for h in hx:
                if len(h) > 2 and len(h) % 2 == 0: seqs.append(bytes.fromhex(h))
                elif len(h) > 2: seqs.append(bytes.fromhex('0' + h))
            for m in ESC.findall(line): seqs.append(bytes(int(x, 16) for x in m.split('\\x')[1:]))
            for s in seqs:
                for i in range(len(s)):
                    for L in (3, 2):
                        r = c2w.get(s[i:i + L])
                        if r is not None:
                            found.setdefault(r, set()).add(f'{os.path.relpath(p, src)}:{ln}'); break
out = sorted(found)
for r in out: print(r, words[r].decode(), sorted(found[r])[:3], len(found[r]))
print('words:', len(out))
if len(sys.argv) > 3: json.dump({words[r].decode(): sorted(found[r]) for r in out}, open(sys.argv[3], 'w'), indent=1)
