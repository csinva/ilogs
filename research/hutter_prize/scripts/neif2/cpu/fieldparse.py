"""Field labels for every byte of the neif2 coder stream head (metadata block, census line, text start).
Format: src/metablock_form.h (part A / part B), readalike_prepr/censblock_seite.h (census line), metablock.h.
labels(stream: bytes, skala_tsv) -> (numpy int16 label per byte, list of label names). Never prints text."""
import numpy as np

N = 243425
ODER = 87813            # part B ranks >= this are decimal deltas of seconds (metablock_form::Oben)
TYPEN = "kctvpsbx"
F_NAMES = ("X POP_I POP PV LAT LON LAT_D LAT_M LAT_S LON_D LON_M LON_S MLAT MLON TOT_KM TOT_MI LAND_KM LAND_MI "
           "WAT_KM WAT_MI WAT_PCT WAT_PCT2 DENS_KM DENS_MI HH HH2 FAM HU HUD_KM HUD_MI R0 R1 R2 R3 R4 R5 R6 HISP "
           "HH_KID HH_MAR HH_FEM HH_NF HH_IND HH_65 HHS FS A0 A1 A2 A3 A4 MED M100 M18 INC_PC INC_HH INC_FAM INC_M "
           "INC_F POV POV_FAM POV_U18 POV_65 KREIS GLIED NACHBAR").split()
assert len(F_NAMES) == 66


class Lab:
    def __init__(self):
        self.names, self.idx = [], {}

    def __call__(self, name):
        if name not in self.idx:
            self.idx[name] = len(self.names); self.names.append(name)
        return self.idx[name]


def labels(s, werte_tsv=None, stop=None):
    s = memoryview(s)
    n = len(s) if stop is None else min(stop, len(s))
    lab = np.full(n, -1, np.int16)
    L = Lab()
    pos = 0

    def line_end(p):
        q = bytes(s[p:p + 100000]).find(b'\n')
        assert q >= 0
        return p + q

    def put(a, b, name):
        lab[a:min(b, n)] = L(name)

    # header: 3 lines
    for _ in range(3):
        e = line_end(pos); put(pos, e + 1, 'head'); pos = e + 1
    # part A
    for i in range(N):
        e = line_end(pos); ln = bytes(s[pos:e])
        t = ln.find(b'\t'); fe = t if t >= 0 else len(ln)
        f = ln[:fe]
        m = f.find(b'+', 1 if f[:1] == b'-' else 0)
        if m >= 0:
            put(pos, pos + m, 'A.pageid_delta'); put(pos + m, pos + fe, 'A.revid_resid')
        else:
            put(pos, pos + fe - 4, 'A.pageid_delta'); put(pos + fe - 4, pos + fe, 'A.revid_fixed')
        if t >= 0: put(pos + t, e, 'A.restrictions')
        put(e, e + 1, 'A.nl'); pos = e + 1
    # part B (rank order)
    for k in range(N):
        e = line_end(pos); ln = bytes(s[pos:e])
        t = ln.find(b'\t')
        if k >= ODER: put(pos, pos + t, 'B.ts_delta')
        else:
            put(pos, pos + 1, 'B.ts_fixed_yy'); put(pos + 1, pos + 3, 'B.ts_fixed_daymonth')
            put(pos + 3, pos + 6, 'B.ts_fixed_sec')
        put(pos + t, pos + t + 1, 'B.tab1')
        rest = ln[t + 1:]
        t2 = rest.find(b'\t'); nm = rest if t2 < 0 else rest[:t2]
        a = pos + t + 1
        if len(nm) == 1 and nm in (b'\x03', b'\x05'):
            put(a, a + 1, 'B.author_mark_repeat' if nm == b'\x03' else 'B.author_mark_new')
        elif nm[:1] == b'\x04':
            put(a, a + len(nm), 'B.author_x04')
        elif nm[:1] == b'@':
            put(a, a + len(nm), 'B.author_at')
        else:
            put(a, a + len(nm), 'B.author_ip')
        if t2 >= 0: put(a + t2, e, 'B.uid')
        put(e, e + 1, 'B.nl'); pos = e + 1
        if pos >= n: return lab, L.names
    # census line
    c0 = pos
    put(pos, pos + 4, 'C.head'); p = pos + 4
    b = s

    def r(k):
        nonlocal p
        v = 0
        for j in range(k):
            v = v * 100 + (b[p + j] - 0x80)
        p += k; return v
    npos = []
    for ti in range(8):
        npv = r(2); npos.append(npv)
        for _ in range(npv):
            nv = r(2)
            for _ in range(nv):
                nl = r(1)
                for _ in range(nl):
                    l = r(1)
                    if l == 3: r(2)
    put(c0 + 4, p, 'C.head'); h0 = p
    r0 = r(3); cnt = r(3); sym = bytes(b[p:p + cnt]); p += cnt
    put(h0, p, 'C.page_symbols')
    pages = {ti: [r0 + j for j, c in enumerate(sym) if c == 0x80 + ti] for ti in range(8)}
    W = {}
    if werte_tsv:   # censpruef_skala.tsv: page, token index, field label, scale class (token order)
        for ln in open(werte_tsv):
            f = ln.split('\t'); W.setdefault(int(f[0]), []).append(int(f[2]))
    nrec = 0; bad = 0
    for ti in range(8):
        for pg in pages[ti]:
            q = p
            p += 2   # state, title code
            put(q, q + 1, 'C.state'); put(q + 1, q + 2, 'C.title_code')
            ninst = 0; f0 = p
            for _ in range(npos[ti]):
                fl = b[p] - 0x80; p += 1
                if fl == 99:
                    c = r(2); p += c; ninst += c
                elif fl > 0: ninst += 1
            put(f0, p, 'C.flags')
            g = -(-(ninst + 1) // 6); put(p, p + g, 'C.gaps'); p += g
            labs = W.get(pg)
            j = 0
            while b[p] != 0x0B:
                q = bytes(b[p:p + 4096]).find(b'\t'); assert q >= 0
                nm = 'C.v.' + (F_NAMES[labs[j]] if labs is not None and j < len(labs) else '?')
                put(p, p + q, nm); put(p + q, p + q + 1, 'C.tab.' + nm[4:]); p += q + 1; j += 1
            if labs is not None and j != len(labs): bad += 1
            put(p, p + 1, 'C.rec_end'); p += 1; nrec += 1
            if p >= n: break
    assert b[p] == 0x0A, hex(b[p])
    put(p, p + 1, 'C.nl'); p += 1
    census_info = dict(records=nrec, token_count_mismatch=bad, start=c0, end=p)
    # text start: 3 slots closed by 0x0B 0x0B
    for slot in (1, 2, 3):
        q = bytes(b[p:p + 4000000]).find(b'\x0b\x0b'); assert q >= 0
        put(p, p + q + 2, 'T.slot%d' % slot); p += q + 2
    lab_info = dict(census=census_info, text_start_end=p)
    return lab, L.names, lab_info
