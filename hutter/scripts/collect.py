"""Summarise one roundtrip run dir into <run>/result.json and print it.

S1 (compressor) = packaged run/cmix (+ head.blob for cmix-obias); S2 = archive9; S = S1 + S2, as in the prize rules
(comp9.exe + archive9.exe). Times are wall seconds; RSS is /usr/bin/time's max resident set (KB -> GiB)."""
import hashlib, json, os, re, sys

entry, run = sys.argv[1], sys.argv[2]
root = os.environ.get('HUTTER_ROOT', '/data20/chandan.singh/hutter')
build = f'{root}/build/{entry}/run'
size = lambda p: os.path.getsize(p) if os.path.exists(p) else None
r = {'entry': entry, 'input_bytes': size(f'{run}/enwik9')}
r['S1_parts'] = {'cmix': size(f'{build}/cmix')}
if entry == 'cmix-obias':
    r['S1_parts']['head.blob'] = size(f'{build}/head.blob')
r['S1'] = sum(r['S1_parts'].values())
r['S2_archive9'] = size(f'{run}/enc/archive9')
if r['S2_archive9']:
    r['S'] = r['S1'] + r['S2_archive9']
    r['archive9_sha256'] = hashlib.sha256(open(f'{run}/enc/archive9', 'rb').read()).hexdigest()
for m in ['enc', 'dec']:
    t = f'{run}/{m}.time'
    if not os.path.exists(t):
        continue
    s = open(t).read()
    g = lambda k: re.search(rf'{k}: (.*)', s).group(1).strip()
    r[m] = {'wall_s': float(open(f'{run}/{m}.wall').read()), 'user_s': float(g('User time \\(seconds\\)')),
            'sys_s': float(g('System time \\(seconds\\)')), 'max_rss_gib': int(g('Maximum resident set size \\(kbytes\\)')) / 2**20,
            'exit': int(g('Exit status')),
            'peak_dir_gb': max(int(x) for x in open(f'{run}/{m}.peak_disk').read().split()) / 1e9}
r['roundtrip_pass'] = os.path.exists(f'{run}/dec.pass')
hosts = {m: open(f'{run}/host_{m}.txt').read().strip() for m in ['enc', 'dec', 'both'] if os.path.exists(f'{run}/host_{m}.txt')}
r['hosts'] = hosts
json.dump(r, open(f'{run}/result.json', 'w'), indent=1)
print(json.dumps(r, indent=1))
