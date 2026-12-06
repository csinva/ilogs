"""Learned-segmentation probe for fx2-cmix-T: build data dirs in which the record's WRT word dictionary is replaced
(not stacked on) by other segmentations of the SAME cleaned text, each with PPMd priors recomputed by the real cmix PPMd.

Text: the first PREFIX bytes of .ready4cmix (after article reorder + phda9, before the dictionary) = the 9,286 articles of data-5.
Every arm is a byte stream (<= 256 symbols), so it is something cmix could code as is. Code space of every dictionary arm =
WRT's: entries 0..79 one byte (0x80+i), next 3,840 two bytes, next 40,960 three bytes. Arms:
  wrt    control: english.dic as shipped (exact port of Dictionary::Encode; must equal data-5's symbols)
  raw    no dictionary at all (cleaned text bytes)
  wfreq  english.dic words, codes re-assigned by corpus frequency (same words, learned code lengths, hand-made clusters lost)
  wsub   english.dic with its N_EVICT rarest words replaced (+365 free slots) by pieces learned by BPE on the words WRT spells
         out; a word not in the dictionary is cut into entries / letters by a min-bytes DP
  wphr   english.dic with the same slots given to multi-word phrases ("United States"), chosen by symbols saved
  lsub   fully learned: BPE over all lowercase words of the corpus, 44,880 entries, codes by usage; WRT capital flags kept
  bpe    GPT-style BPE over the raw cleaned text (case, digits, punctuation, leading space inside tokens), no capital flags
  wcap, wcl2acap  wrt / wcl2a with implied capitals: where the text before a letter run makes a capital near certain (CAP_RULES:
         after ". ", at a paragraph start, in a heading, at a link start after markup, ...) the capital flag 0x40 of its first
         word is not sent and the decoder capitalises by default; a lowercase word there gets the marker 0x08 (NOCAP) in front,
         an all-caps word keeps 0x07. Both sides decide from the CAP_K = 8 text bytes before the run (the stream is taken to
         follow an article separator). Rule choice and rates: scripts/cap/cap_contexts.py; round-trip tests: scripts/cap/verify_cap.py
Vocabularies are learned on the WHOLE main body (895 MB), as a submission would, and applied to the prefix.

Steps (CPU; PY = /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python):
  PY make_lbpe_data.py counts --work W            # word / pre-token / phrase counts of the main body (parallel, ~5 min)
  PY make_lbpe_data.py dicts  --work W            # W/dict_<arm>.pkl + .txt (+ xz size) for every arm
  PY make_lbpe_data.py build  --work W --arm A [--cmix BIN]   # encode, round-trip check, cmix PPMd, /data20/.../data-lbpe-A + meta.json
  PY make_lbpe_data.py table  --work W            # token stats of all built arms and the sweep lines
Data dir = cmix's own --save-ppmd-bytes / --save-ppmd-probs output for the arm's stream (5 length-header symbols first,
kept as part of the first article like data-5's 6), plus article-boundaries.int32 at the same source positions in every arm.
Metric: result.json eval_nats / 29,321,929 (data-5's symbol count) + the dictionary cost in meta.json (dict_nats_equiv).
"""
import argparse, collections, heapq, json, lzma, os, pickle, re, shutil, subprocess, sys, time
import numpy as np

R = '/data20/chandan.singh/hutter'
SRC = f'{R}/train_data/ppmd_run/.ready4cmix'; DIC = f'{R}/train/fx2-cmix-T/dictionary/english.dic'
CMIX = f'{R}/build/fx2-cmix-T/run/cmix'
MAIN, PREFIX, SEP = 894937174, 43674797, b'  <page>\n    <title>'
N_REF, FULL = 29321929, 586459020  # data-5 symbols, whole-stream symbols
B1, B2, B3 = 80, 3920, 44880
N_EVICT = 4000
ARMS = ['wrt', 'raw', 'wfreq', 'wsub', 'wphr', 'lsub', 'bpe', 'wshuf', 'wcl1', 'wcl2', 'wcl2a', 'wcl2f', 'wcl2n', 'wcl2t', 'wcap', 'wcl2acap']
CAP_BASE = dict(wcap='wrt', wcl2acap='wcl2a')  # implied-capital arms: dictionary of the base arm
MODE = dict(wcap='wrt', wcl2acap='wrt', wshuf='wrt', wcl1='wrt', wcl2='wrt', wcl2a='wrt', wcl2f='wrt', wcl2n='wrt', wcl2t='wrt', wrt='wrt', wfreq='wrt', wphr='wrt', wsub='sub', lsub='sub', bpe='bpe', raw='raw')
TOK = re.compile(rb'[A-Za-z]+|[^A-Za-z]+')
WORD = re.compile(rb'[A-Z]{2,}|[A-Z]?[a-z]+|[A-Z]')  # WRT's words inside a letter run (ignores the length cap; counts only)
SIMPLE = re.compile(rb'[A-Z]?[a-z]+')
PRETOK = re.compile(rb' ?[A-Za-z]+| ?[0-9]+|[\x80-\xff]+|[^A-Za-z0-9 \x80-\xff]+| +')
ESC = re.compile(rb'[\x06\x07\x0c\x40\x80-\xff]')
STOK = re.compile(rb'\x0c.|[\xf0-\xff][\xd0-\xef][\x80-\xcf]|[\xd0-\xff][\x80-\xcf]|[\x80-\xcf]|[a-z]+|[\x40\x07\x06]|[^a-z\x0c\x40\x07\x06\x80-\xff]+', re.S)
# implied capitals. NOCAP: a byte absent from .ready4cmix and fixed by PERM (escaped with 0x0C if it ever occurs in the text)
NOCAP, CAP_K = 0x08, 8
ESC_CAP = re.compile(rb'[\x06\x07\x08\x0c\x40\x80-\xff]')
STOK_CAP = re.compile(rb'\x0c.|[\xf0-\xff][\xd0-\xef][\x80-\xcf]|[\xd0-\xff][\x80-\xcf]|[\x80-\xcf]|[a-z]+|[\x40\x07\x06\x08]|[^a-z\x0c\x40\x07\x06\x08\x80-\xff]+', re.S)
GEN = bytes(97 if 97 <= c <= 122 else 65 if 65 <= c <= 90 else 48 if 48 <= c <= 57 else 120 if c >= 128 else c for c in range(256))
# (name, regex on the END of the generalised tail (a-z -> a, A-Z -> A, 0-9 -> 0, >= 0x80 -> x), implied?, raw suffix also required).
# First match wins. Capital rates on the whole main body are in scripts/cap/README.md (all implied rules >= 95%).
CAP_RULES = [(n, re.compile(rx + rb'\Z'), imp, raw) for n, rx, imp, raw in [
    ('x_abbrev', rb'\.[Aa]\. +', False, None),       # "U.S. policy", "e.g. foo": not implied
    ('x_dots', rb'\.\. +', False, None),             # ".. foo", "... foo": not implied
    ('period', rb'\. +', True, None),                # sentence end: period, then spaces
    ('paragraph', rb'\n\n', True, None),             # first word after an empty line
    ('line', rb'[=.\]}]\n', True, None),              # line start after a heading, a sentence, a link or a template
    ('heading', rb'== ?', True, None),                # ==Heading / == Heading
    ('title', rb'<aaaaa>', True, b'<title>'),         # article title (also the start of the stream)
    ('text', rb'aaaaaa">', True, b'eserve">'),        # first word of an article text
    ('bold', rb"[\n>]'''", True, None),               # '''Bold at a line or text start
    ('link', rb'[\n*#|=:\]>]\[', True, None),         # link start right after markup
    ('link_sp', rb'[*#|=%.&] \[', True, None),        # link start after markup and a space
    ('initial', rb'A\.', True, None),                # "U.S", "J.R": letter right after capital + period
    ('comment', rb'/\* ', True, None),                # /* Section */ of an edit comment
    ('upload', rb'"\[:', True, None)]]               # uploaded "[:Image:...
CAP_START = SEP[-CAP_K:]  # text assumed before the stream


def cap_rule(tail, _c={}):
    """index of the CAP_RULES entry for the (<= CAP_K) text bytes before a letter run, -1 if none"""
    g = tail.translate(GEN); i = _c.get(g)
    if i is None: i = _c[g] = next((j for j, r in enumerate(CAP_RULES) if r[1].search(g)), -1)
    return -1 if i >= 0 and CAP_RULES[i][3] and not tail.endswith(CAP_RULES[i][3]) else i


def cap_implied(tail):
    i = cap_rule(tail); return i >= 0 and CAP_RULES[i][2]


BTOK = re.compile(rb'\x0c.|[\xf0-\xff][\xd0-\xef][\x80-\xcf]|[\xd0-\xff][\x80-\xcf]|[\x80-\xcf]|[^\x0c\x80-\xff]+', re.S)


def code(i):
    if i < B1: return bytes([0x80 + i])
    if i < B2: k = i - B1; return bytes([0xD0 + k // 80, 0x80 + k % 80])
    k = i - B2; return bytes([0xF0 + (k // 80) // 32, 0xD0 + (k // 80) % 32, 0x80 + k % 80])


def uncode(t):
    if len(t) == 1: return t[0] - 0x80
    if len(t) == 2: return (t[0] - 0xD0) * 80 + t[1] - 0x80 + B1
    return ((t[0] - 0xF0) * 32 + t[1] - 0xD0) * 80 + t[2] - 0x80 + B2


def clen(i): return 1 if i < B1 else 2 if i < B2 else 3


def perm_table():  # WRT's final byte permutation (an involution)
    t = []
    for c in range(256):
        if 0x7B <= c < 127: c += 0x50 - 0x7B
        elif 0x50 <= c < 0x54: c -= 0x50 - 0x7B
        elif 0x3A <= c <= 0x3F or 0x4A <= c <= 0x4F: c ^= 0x70
        if c in (0x58, 0x60): c ^= 0x58 ^ 0x60
        t.append(c)
    assert all(t[t[c]] == c for c in range(256))
    return bytes(t)


PERM = perm_table()
ENGLISH = None


def english():
    global ENGLISH
    if ENGLISH is None: ENGLISH = re.findall(rb'[a-z]+', open(DIC, 'rb').read())
    return ENGLISH


class Codec:
    """entries[i] gets code(i). mode wrt: exact WRT word path (+ optional verbatim phrase entries); sub: whole word, else
    min-bytes DP over entries of >= 2 letters, else letters; bpe: DP inside GPT-style pre-tokens, no flags; raw: identity."""

    def __init__(self, entries, mode, longest=None, cap=False):
        self.entries, self.mode, self.cap = entries, mode, cap; self.cachei = {}; assert not cap or mode == 'wrt'
        self.longest = longest or max(len(w) for w in english())
        self.map = {e: code(i) for i, e in enumerate(entries)}
        assert len(self.map) == len(entries) <= B3
        self.phr = {e for e in entries if b' ' in e} if mode == 'wrt' else set()
        self.phr2 = {tuple(e.split(b' ')[:2]) for e in self.phr}
        self.maxlen = max((len(e) for e in entries), default=0)
        assert not (cap and self.phr)
        self.cache = {}; self.use = collections.Counter()

    # ---------- encode
    def dp(self, w, lit):
        """min-bytes cut of w into entries (>= 2 bytes long) and literal bytes; ties prefer entries, then the longer last piece"""
        n = len(w); best = [0] * (n + 1); back = [0] * (n + 1); m = self.map; ML = self.maxlen
        for i in range(1, n + 1):
            b, bj = 1 << 30, -1
            for j in range(max(0, i - ML), i - 1):
                c = m.get(w[j:i])
                if c is not None and best[j] + len(c) < b: b, bj = best[j] + len(c), j
            l = best[i - 1] + lit(w[i - 1])
            if l < b: b, bj = l, -1
            best[i], back[i] = b, bj
        out = []; i = n
        while i > 0:
            j = back[i]
            if j < 0: c = w[i - 1]; out.append((b'\x0c' if lit(c) == 2 else b'') + bytes([c])); i -= 1
            else: out.append(m[w[j:i]]); i = j
        return b''.join(reversed(out))

    def body(self, w):
        c = self.map.get(w)
        if c is not None: return c
        if self.mode == 'sub': return self.dp(w, lambda c: 1)
        if len(w) > 7:  # WRT EncodeSubstring: a dictionary word of >= 7 letters as suffix, then as prefix
            size = min(len(w) - 1, self.longest)
            for k in range(size, 6, -1):
                c = self.map.get(w[-k:])
                if c is not None: return w[:-k] + c
            for k in range(size, 6, -1):
                c = self.map.get(w[:k])
                if c is not None: return c + w[k:]
        return w

    def run(self, r, imp=False):
        """one maximal letter run -> stream bytes (port of the word state machine of Dictionary::Encode).
        imp: implied-capital context; the first word then sends nothing if capitalised and NOCAP if lowercase"""
        cache = self.cachei if imp else self.cache; o = cache.get(r)
        if o is not None: return o
        out = []; word = bytearray(); nu = nl = 0; L = self.longest; first = [imp]

        def flush(next_lower):
            if first[0]: first[0] = False; out.append(b'\x07' if nu > 1 else b'' if nu == 1 else b'\x08')
            else: out.append(b'\x07' if nu > 1 else b'\x40' if nu == 1 else b'')
            out.append(self.body(bytes(word)))
            if nu > 1 and next_lower: out.append(b'\x06')
        for c in r:
            low = c >= 97
            if len(word) > L or (low and nu > 1) or (not low and nl > 0):
                flush(low); word = bytearray(); nu = nl = 0
            if low: nl += 1; word.append(c)
            else: nu += 1; word.append(c + 32)
        flush(False)
        o = cache[r] = b''.join(out)
        return o

    def pretok(self, t):
        o = self.cache.get(t)
        if o is None:
            c = self.map.get(t)
            o = self.cache[t] = c if c is not None else self.dp(t, lambda c: 2 if c >= 0x80 or c == 0x0C else 1)
        return o

    def encode(self, text):
        if self.mode == 'raw': return text
        if self.mode == 'bpe': return b''.join(map(self.pretok, PRETOK.findall(text))).translate(PERM)
        if self.cap: return self.encode_cap(text)
        toks = TOK.findall(text); out = []; i = 0; n = len(toks); run = self.run; phr, phr2, m = self.phr, self.phr2, self.map
        while i < n:
            t = toks[i]
            if t[0] | 32 in LETTERS:
                if phr and i + 2 < n and toks[i + 1] == b' ' and (t, toks[i + 2]) in phr2:
                    hit = 0
                    for k in (4, 3, 2):
                        e = i + 2 * k - 1
                        if e <= n and all(toks[q] == b' ' for q in range(i + 1, e, 2)):
                            key = b' '.join(toks[i:e:2])
                            if key in phr: out.append(m[key]); i = e; hit = 1; break
                    if hit: continue
                out.append(run(t))
            else: out.append(ESC.sub(lambda m: b'\x0c' + m.group(), t) if ESC.search(t) else t)
            i += 1
        return b''.join(out).translate(PERM)

    def encode_cap(self, text):
        out = []; run = self.run; K = CAP_K; esc = lambda m: b'\x0c' + m.group()
        for m in TOK.finditer(text):
            t = m.group()
            if t[0] | 32 in LETTERS:
                s = m.start(); out.append(run(t, cap_implied(text[s - K:s] if s >= K else (CAP_START + text[:s])[-K:])))
            else: out.append(ESC_CAP.sub(esc, t) if ESC_CAP.search(t) else t)
        return b''.join(out).translate(PERM)

    def decode_cap(self, s):
        E = self.entries; out = []; tail = CAP_START; K = CAP_K; cap = up = nocap = False
        for t in STOK_CAP.findall(s.translate(PERM)):
            c = t[0]
            if c == 0x0C: w = t[1:]; up = False
            elif c == 0x40: cap, up = True, False; continue
            elif c == 0x07: up = True; continue
            elif c == 0x06: up = False; continue
            elif c == NOCAP: nocap = True; continue
            elif c >= 0x80 or 97 <= c <= 122:
                w = E[uncode(t)] if c >= 0x80 else t
                if up: w = w.upper()
                elif cap or (not nocap and tail[-1] | 32 not in LETTERS and cap_implied(tail)): w = w[:1].upper() + w[1:]
                cap = nocap = False
            else: w = t; up = False
            out.append(w); tail = w[-K:] if len(w) >= K else (tail + w)[-K:]
        return b''.join(out)

    # ---------- decode
    def decode(self, s):
        if self.mode == 'raw': return s
        if self.cap: return self.decode_cap(s)
        s = s.translate(PERM); E = self.entries; out = []
        if self.mode == 'bpe':
            for t in BTOK.findall(s):
                c = t[0]
                out.append(t[1:] if c == 0x0C else E[uncode(t)] if c >= 0x80 else t)
            return b''.join(out)
        cap = up = False
        for t in STOK.findall(s):
            c = t[0]
            if c == 0x0C: out.append(t[1:]); up = False
            elif c == 0x40: cap, up = True, False
            elif c == 0x07: up = True
            elif c == 0x06: up = False
            elif c >= 0x80 or 97 <= c <= 122:
                w = E[uncode(t)] if c >= 0x80 else t
                if w in self.phr: out.append(w); continue
                if up: w = w.upper()
                elif cap: w = w[:1].upper() + w[1:]
                cap = False; out.append(w)
            else: out.append(t); up = False
        return b''.join(out)


LETTERS = frozenset(range(97, 123))


# ---------------------------------------------------------------- counts over the whole main body
def count_chunk(a):
    off, ln = a
    with open(SRC, 'rb') as f: f.seek(off); d = f.read(ln)
    words = collections.Counter(w.lower() for w in WORD.findall(d))
    pre = collections.Counter(PRETOK.findall(d))
    toks = TOK.findall(d); ph = collections.Counter(); n = len(toks); full = SIMPLE.fullmatch
    for i in range(n - 2):
        if toks[i + 1] == b' ' and full(toks[i]):
            key = toks[i]; j = i
            while j + 2 < n and j < i + 6 and toks[j + 1] == b' ' and full(toks[j + 2]):
                key = key + b' ' + toks[j + 2]; ph[key] += 1; j += 2
    return words, pre, collections.Counter({k: v for k, v in ph.items() if v >= 3})


def cmd_counts(a):
    from multiprocessing import Pool
    CH = 48 << 20; cuts = [0]
    with open(SRC, 'rb') as f:
        while cuts[-1] < MAIN:
            p = min(cuts[-1] + CH, MAIN)
            if p < MAIN: f.seek(p); p += f.read(1 << 16).index(b'\n') + 1
            cuts.append(p)
    W, P, H = collections.Counter(), collections.Counter(), collections.Counter()
    with Pool(min(24, len(cuts) - 1)) as pool:
        for w, p, h in pool.imap_unordered(count_chunk, [(s, e - s) for s, e in zip(cuts, cuts[1:])]): W.update(w); P.update(p); H.update(h)
    P = {k: v for k, v in P.items() if v >= 3}; H = {k: v for k, v in H.items() if v >= 200}
    pickle.dump(dict(words=dict(W), pretok=P, phrases=H), open(f'{a.work}/counts.pkl', 'wb'))
    print(f'words: {len(W)} types, {sum(W.values())} tokens; pre-token types (count>=3) {len(P)}; phrases (count>=200) {len(H)}')


# ---------------------------------------------------------------- BPE over a table of types
def learn_bpe(table, n_new, keep=lambda s: True, exist=frozenset()):
    """classic BPE on {type: count}; returns the first n_new merged strings that pass keep() and are not in exist"""
    words = [[bytes([c]) for c in w] for w in table]; freq = list(table.values())
    stats = collections.defaultdict(int); where = collections.defaultdict(set)
    for i, w in enumerate(words):
        for p in zip(w, w[1:]): stats[p] += freq[i]; where[p].add(i)
    heap = [(-c, p) for p, c in stats.items()]; heapq.heapify(heap); out = []; seen = set(exist); t0 = time.time(); nm = 0
    while len(out) < n_new and heap:
        c, p = heapq.heappop(heap)
        if stats.get(p, 0) != -c: continue
        if -c < 2: break
        a, b = p; new = a + b; touched = set(); nm += 1
        for i in list(where[p]):
            w = words[i]; f = freq[i]
            for q in zip(w, w[1:]): stats[q] -= f; where[q].discard(i); touched.add(q)
            nw = []; j = 0; n = len(w)
            while j < n:
                if j + 1 < n and w[j] == a and w[j + 1] == b: nw.append(new); j += 2
                else: nw.append(w[j]); j += 1
            words[i] = nw
            for q in zip(nw, nw[1:]): stats[q] += f; where[q].add(i); touched.add(q)
        for q in touched:
            if stats[q] > 0: heapq.heappush(heap, (-stats[q], q))
            else: stats.pop(q, None); where.pop(q, None)
        if new not in seen and keep(new): out.append(new); seen.add(new)
    print(f'  bpe: {nm} merges -> {len(out)} entries in {time.time() - t0:.0f}s', flush=True)
    return out


def rank_by_use(entries, table, mode, rounds=3):
    """order entries by how often the min-bytes segmentation of the corpus types uses them (most used -> shortest codes)"""
    for r in range(rounds):
        cd = Codec(entries, mode); use = collections.Counter(); inv = {v: k for k, v in cd.map.items()}
        tok = BTOK if mode == 'bpe' else STOK
        for w, f in table.items():
            s = cd.pretok(w) if mode == 'bpe' else cd.body(w)
            for t in tok.findall(s):
                if t[0] >= 0x80: use[inv[t]] += f
        entries = sorted(entries, key=lambda e: (-use[e], e))
    return entries, use


def xz(b): return len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME))


def cmd_dicts(a):
    C = pickle.load(open(f'{a.work}/counts.pkl', 'rb')); W = C['words']; eng = english(); engset = set(eng)
    base = xz(b'\n'.join(eng)); out = {}
    out['wrt'] = eng
    out['wfreq'] = sorted(eng, key=lambda w: -W.get(w, 0))
    evict = set(sorted(eng[B2:], key=lambda w: W.get(w, 0))[:N_EVICT]); n_new = N_EVICT + B3 - len(eng)
    slots = [i for i, w in enumerate(eng) if w in evict] + list(range(len(eng), B3))
    print(f'evicted {len(evict)} words holding {sum(W.get(w, 0) for w in evict)} tokens; {n_new} new entries')
    # wsub: BPE on the words WRT would spell out (incl. the evicted ones); only entries longer than their 3-byte code are kept
    oov = {w: c for w, c in W.items() if c >= 3 and (w not in engset or w in evict)}
    new = sorted(learn_bpe(oov, n_new, keep=lambda s: len(s) >= 4, exist=engset - evict))
    e = list(eng) + [b''] * (B3 - len(eng))
    for i, w in zip(slots, new): e[i] = w
    out['wsub'] = e
    # wphr: phrases by symbols saved against the WRT stream (3-byte code)
    cd = Codec(eng, 'wrt'); H = C['phrases']
    sav = sorted(((c * (len(cd.encode(p)) - 3), p) for p, c in H.items()), reverse=True)[:n_new]
    assert sav[-1][0] > 0
    print(f'phrases: top saving {sav[0]}, last {sav[-1]}, total symbols saved (upper bound, overlaps ignored) {sum(s for s, _ in sav)}')
    e = list(eng) + [b''] * (B3 - len(eng))
    for i, w in zip(slots, sorted(p for _, p in sav)): e[i] = w
    out['wphr'] = e
    # lsub: BPE over all lowercase words; bpe: BPE over raw pre-tokens; both ranked by use
    tw = {w: c for w, c in W.items() if c >= 3}
    out['lsub'], use = rank_by_use(learn_bpe(tw, B3), tw, 'sub')
    print('lsub: entries never used', sum(1 for x in out['lsub'] if use[x] == 0), 'first 30:', b' '.join(out['lsub'][:30]).decode())
    out['bpe'], use = rank_by_use(learn_bpe(C['pretok'], B3), C['pretok'], 'bpe')
    print('bpe: entries never used', sum(1 for x in out['bpe'] if use[x] == 0), 'first 30:', [x.decode('latin1') for x in out['bpe'][:30]])
    for arm, e in out.items():
        ser = (b'\x00' if arm == 'bpe' else b'\n').join(e); z = xz(ser)
        open(f'{a.work}/dict_{arm}.txt', 'wb').write(ser)
        pickle.dump(dict(entries=e, mode=MODE[arm], raw_bytes=len(ser), xz_bytes=z, xz_delta=z - base), open(f'{a.work}/dict_{arm}.pkl', 'wb'))
        print(f'{arm}: {len(e)} entries, {len(ser)} B, xz {z} B ({z - base:+d} vs english.dic {base})')


# ---------------------------------------------------------------- build one arm
def cmd_build(a):
    arm = a.arm; out = a.out or f'{R}/data-lbpe-{arm}'; wd = f'{a.work}/{arm}'; os.makedirs(wd, exist_ok=True); os.makedirs(out, exist_ok=True)
    with open(SRC, 'rb') as f: text = f.read(PREFIX)
    if a.limit: text = text[:text.rindex(SEP, 0, a.limit) + len(SEP)]
    assert text.endswith(SEP)
    cuts = [0] + [m.end() for m in re.finditer(re.escape(SEP), text)]  # article boundaries in the source (cmix: end of every separator)
    if cuts[-1] != len(text): cuts.append(len(text))
    if arm == 'raw': D = dict(entries=[], mode='raw', xz_bytes=0, xz_delta=-xz(b'\n'.join(english())))
    else: D = pickle.load(open(f'{a.work}/dict_{CAP_BASE.get(arm, arm)}.pkl', 'rb'))
    cd = Codec(D['entries'], D['mode'], cap=arm in CAP_BASE); t0 = time.time()
    parts = [cd.encode(text[s:e]) for s, e in zip(cuts, cuts[1:])]
    stream = b''.join(parts)
    assert D['mode'] == 'bpe' or cd.encode(text) == stream  # cutting at article boundaries does not change the encoding (bpe: pre-tokens end at a cut)
    assert cd.decode(stream) == text, 'round trip failed'
    assert all(cd.decode(p) == text[s:e] for p, (s, e) in zip(parts[:50], zip(cuts, cuts[1:])))
    print(f'{arm}: {len(text)} cleaned bytes -> {len(stream)} symbols ({len(stream) / len(text):.4f}), round trip ok, {time.time() - t0:.0f}s', flush=True)
    if arm == 'wrt' and not a.limit:  # the rebuilt control must be data-5's stream (after cmix's byte -> index map)
        s5 = np.fromfile(f'{R}/data-5/ppmd-bytes.uint8', dtype=np.uint8)[6:]; x = np.frombuffer(stream, np.uint8)
        assert len(x) == len(s5); pair = np.unique(x.astype(np.int32) * 256 + s5)
        assert len(pair) == len(np.unique(x)) and (np.diff(pair & 255) > 0).all(), 'control differs from data-5'
        print('wrt: identical to data-5 symbols (monotone byte -> index map)')
    open(f'{wd}/in.bin', 'wb').write(stream)
    if a.no_ppmd: return
    t0 = time.time()
    # cmix appends one row at a time (1-10 MB/s on NFS): send the rows through a FIFO and let dd write them in 64 MB blocks
    fifo = f'{wd}/probs.fifo'
    if os.path.exists(fifo): os.remove(fifo)
    os.mkfifo(fifo); dd = subprocess.Popen(['dd', f'if={fifo}', f'of={out}/ppmd-probs.float16', 'bs=64M', 'iflag=fullblock'], stderr=subprocess.DEVNULL)
    subprocess.run([a.cmix, '-n', 'in.bin', 'out.comp', '--ppmd-only', '--save-ppmd-bytes', 'ppmd-bytes.uint8', '--save-ppmd-probs', 'probs.fifo'],
                   cwd=wd, check=True, stdout=open(f'{wd}/cmix.log', 'w'), stderr=subprocess.DEVNULL)
    assert dd.wait() == 0; os.remove(fifo); shutil.copyfile(f'{wd}/ppmd-bytes.uint8', f'{out}/ppmd-bytes.uint8'); os.remove(f'{wd}/ppmd-bytes.uint8')
    ppmd_s = time.time() - t0
    tok = np.fromfile(f'{out}/ppmd-bytes.uint8', dtype=np.uint8); n = len(tok); H = n - len(stream); assert H == 5
    V = os.path.getsize(f'{out}/ppmd-probs.float16') // 2 // n; assert V * 2 * n == os.path.getsize(f'{out}/ppmd-probs.float16')
    vals = np.unique(np.frombuffer(stream, np.uint8)); assert tok.max() < V
    # cmix's indices = rank of the byte among the bytes present (header included): check it is a monotone relabelling of our stream
    pair = np.unique(np.frombuffer(stream, np.uint8).astype(np.int32) * 256 + tok[H:]); assert len(pair) == len(vals) and (np.diff(pair & 255) > 0).all()
    lens = np.array([len(p) for p in parts]); bnd = np.r_[0, H + np.cumsum(lens)]; bnd = np.delete(bnd, 1) if cuts[1] == 0 else bnd
    assert bnd[-1] == n; bnd.astype(np.int32).tofile(f'{out}/article-boundaries.int32')
    P = np.memmap(f'{out}/ppmd-probs.float16', dtype=np.float16, mode='r').reshape(n, V); nats = 0.0  # row i = distribution of symbol i+1
    for s in range(0, n - 1, 2_000_000):
        e = min(s + 2_000_000, n - 1); nats += float(-np.log(np.maximum(P[np.arange(s, e), tok[s + 1:e + 1]].astype(np.float64), 1e-9)).sum())
    x = np.frombuffer(stream.translate(PERM) if D['mode'] != 'raw' else stream, np.uint8); hi = x >= 0x80
    esc = np.r_[False, x[:-1] == 0x0C]
    dict_mb = D['xz_delta'] / 1e6
    meta = dict(arm=arm, mode=D['mode'], cleaned_bytes=len(text), n_symbols=len(stream), n_tokens=n, header_symbols=H, n_articles=len(bnd) - 1,
                vocabulary_size=int(V), distinct_bytes=len(vals), symbols_per_cleaned_byte=len(stream) / len(text), symbols_vs_wrt=len(stream) / (N_REF - 6),
                max_article_tokens=int(np.diff(bnd).max()), articles_over_131072=int((np.diff(bnd) > 131072).sum()),
                letters=int(((x >= 97) & (x <= 122) & ~esc).sum()) if D['mode'] != 'raw' else None,
                high_symbols=int((hi & ~esc).sum()), cap_flags=int(((x == 0x40) & ~esc).sum()) if D['mode'] in ('wrt', 'sub') else 0,
                ppmd_nats=nats, ppmd_nats_per_ref_symbol=nats / N_REF, ppmd_bits_per_cleaned_byte=nats / np.log(2) / len(text), ppmd_seconds=ppmd_s,
                dict_entries=len(D['entries']), dict_xz_bytes=D['xz_bytes'], dict_xz_delta_bytes=D['xz_delta'],
                dict_nats_equiv=dict_mb * 0.0124,  # nats per reference symbol that cost as much S as the dictionary change (1 MB = 0.0124)
                stream_md5=__import__('hashlib').md5(stream).hexdigest(), n_ref=N_REF)
    if arm in CAP_BASE: meta.update(base_arm=CAP_BASE[arm], nocap_marks=int(((x == NOCAP) & ~esc).sum()))
    json.dump(meta, open(f'{out}/meta.json', 'w'), indent=1); os.remove(f'{wd}/out.comp')
    print(json.dumps(meta))


def cmd_table(a):
    rows = [json.load(open(f'{R}/data-lbpe-{arm}/meta.json')) for arm in ARMS if os.path.exists(f'{R}/data-lbpe-{arm}/meta.json')]
    ref = next(r for r in rows if r['arm'] == 'wrt')
    print('arm    symbols     vs wrt  vocab  PPMd nats/ref sym (diff)  dict xz delta B  dict nats-eq  max article')
    for r in rows:
        print(f"{r['arm']:6s} {r['n_symbols']:10d} {100 * (r['n_symbols'] / ref['n_symbols'] - 1):+7.2f}% {r['vocabulary_size']:5d}  "
              f"{r['ppmd_nats_per_ref_symbol']:.4f} ({r['ppmd_nats_per_ref_symbol'] - ref['ppmd_nats_per_ref_symbol']:+.4f})      "
              f"{r['dict_xz_delta_bytes']:+9d}     {r['dict_nats_equiv']:+.5f}   {r['max_article_tokens']}")
    print('\n# sweep lines (sweeps/s_lbpe.txt)')
    for r in rows:
        for name, ep, seeds in [(r['arm'], 64, dict(wrt=3, raw=1).get(r['arm'], 2))] + ([('bpe88', 88, 1)] if r['arm'] == 'bpe' else []):
            for s in range(seeds):  # bpe88: bpe at the control's number of trained positions (64 * 29.32M / 21.39M epochs)
                print(f"lbpe_{name}_s{s}\t--epochs {ep} --seed {s} --pack 2 --data {R}/data-lbpe-{r['arm']} --set vocabulary_size={r['vocabulary_size']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['counts', 'dicts', 'build', 'table']); p.add_argument('--work', required=True)
    p.add_argument('--arm', choices=ARMS); p.add_argument('--out', default=''); p.add_argument('--limit', type=int, default=0, help='only about the first N cleaned bytes (test)')
    p.add_argument('--no-ppmd', action='store_true', help='encode and round-trip only')
    p.add_argument('--cmix', default=CMIX, help='cmix binary for the PPMd pass. The record build keeps PPMd memory in ./ppm.temp (mmap), which on NFS runs at 3k symbols/s; a build with mmap_to_disk = false in src/models/ppmd.cpp (same PPMd, memory in RAM) runs at 100k+')
    a = p.parse_args(); os.makedirs(a.work, exist_ok=True)
    dict(counts=cmd_counts, dicts=cmd_dicts, build=cmd_build, table=cmd_table)[a.cmd](a)
