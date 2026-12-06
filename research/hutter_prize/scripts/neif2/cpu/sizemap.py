"""Function-level size map of the neif2 decompressor image from the lld map (cmix.unpacked.map).
usage: python3 sizemap.py <map> <out.json>.  Sections .text/.rodata/.data minus .encoder_only (cut out of the
decompressor by the packer) = the code the decompressor carries."""
import re, sys, json, collections
rows = []; sec = None
for ln in open(sys.argv[1]):
    f = ln.split(None, 4)
    if len(f) < 5 or not re.fullmatch(r'[0-9a-f]+', f[0]): continue
    ind = len(ln) - len(ln.lstrip(' '))
    size = int(f[2], 16); rest = ln[ln.index(f[3]) + len(f[3]):].strip()
    if not rest.startswith(('.', '<', '/')) and '(' not in rest: pass
    m = re.match(r'^(\S+?):\((\S+)\)$', rest)
    if re.match(r'^\.\S+$', rest): sec = rest; continue
    if m and size: rows.append((sec, m.group(1).split('/')[-1], m.group(2), size))
by_sec = collections.Counter(); by_obj = collections.Counter(); fn = []
for sec, obj, isec, sz in rows:
    by_sec[sec] += sz
    if sec in ('.text', '.rodata', '.data'): by_obj[(sec, obj)] += sz; fn.append((sz, sec, obj, isec))
fn.sort(reverse=True)
out = dict(by_section=dict(by_sec), by_object=[[s, o, n] for (s, o), n in by_obj.most_common(40)],
           top_input_sections=[list(x) for x in fn[:80]])
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print(dict(by_sec)); [print(x) for x in out['by_object'][:25]]
