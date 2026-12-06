"""One-to-one checks of the implied-capital codec (make_lbpe_data.py Codec(cap=True), arms wcap / wcl2acap).
  PY verify_cap.py unit           adversarial texts, exhaustive short texts and random texts: decode(encode(t)) == t and
                                  distinct texts -> distinct streams, both dictionaries
  PY verify_cap.py full [ARM]     whole main body (894,937,174 B, every article), in chunks cut at article separators, twice with
                                  different cuts: round trip of every chunk, same stream md5 for both cuts (the encoding does not
                                  depend on the cuts), round trip across chunk joins, symbol counts and the capital rate per rule
Dictionaries: W/dict_wrt.pkl, W/dict_wcl2a.pkl (W = scratch work dir below). Results: S/verify_<arm>.json."""
import collections, hashlib, itertools, json, pickle, random, re, sys, time
sys.path.insert(0, __file__.rsplit('/', 2)[0] + '/lbpe')
from make_lbpe_data import SRC, MAIN, SEP, Codec, CAP_BASE, CAP_RULES, CAP_K, CAP_START, cap_rule, english
S = '/home/chandan.singh/.claude/jobs/d590bc58/tmp/fable_cap'; W = f'{S}/work'
RUN = re.compile(rb'[A-Za-z]+')


def codec(arm, cap=True):
    D = pickle.load(open(f'{W}/dict_{CAP_BASE[arm]}.pkl', 'rb')); return Codec(D['entries'], D['mode'], cap=cap)


# ---------------------------------------------------------------- unit
CASES = [b'', b'a', b'A', b'AB', b'Ab', b'aB', b'the', b'The', b'THE', b'tHE', b'ThE', b'THe',
         b'It ended. The next', b'It ended. the next', b'It ended. THE next', b'It ended. THe next', b'It ended. tHE next', b'It ended.  The', b'It ended.  the',
         b'it. A', b'it. a', b'it. AB', b'it. Ab', b'it. aB', b'it. I am', b'it. i am', b'e.g. foo', b'e.g. Foo', b'i.e. the', b'U.S. policy', b'U.S. Policy', b'U.s. x', b'u.S. x',
         b'J.R.R. Tolkien', b'J. R. R. Tolkien', b'j. r. r. tolkien', b'see p. 3. then', b'3. the', b'3. The', b'1999. in', b'1999. In', b'wait... then', b'wait... Then', b'a.. b', b'a.. B',
         b'http://www.example.com/a.b. c', b'http://www.Example.com. see', b'www.foo.org. Bar', b'file.txt. next', b'x.y.z', b'X.Y.Z', b'X.y.Z', b'x.Y.z', b'A.b', b'A.B', b'A.BC', b'A.bc', b'a.B',
         b'end.\nNext', b'end.\nnext', b'end.\n\nNext', b'end.\n\nnext', b'end.\n\nNEXT', b'\n\nfoo', b'\n\nFoo', b'x\n\n\nfoo', b'==History==\nThe', b'==history==\nthe', b'== History ==', b'== history ==',
         b'===sub===', b'===Sub===', b'=x', b'= x', b'==  x', b'==  X', b'[link]', b'[Link]', b'\n[link]', b'\n[Link]', b'*[link]', b'*[Link]', b'* [link]', b'* [Link]', b'* [LINK]', b'a [link]', b'a [Link]',
         b'[a|[b]]', b'[A|[B]]', b'|[x', b'| [x', b'| [X', b'95% [white]', b'95% [White]', b"'''bold'''", b"'''Bold'''", b"\n'''bold'''", b"\n'''Bold'''", b">'''bold", b">'''BOLD", b"''it''",
         b'/* history */', b'/* History */', b'"[:image:x.jpg', b'"[:Image:X.jpg', b'<title>foo</title>', b'<title>Foo</title>', b'<small>foo</small>', b'<small>Foo</small>',
         b'<text xml:space="preserve">the', b'<text xml:space="preserve">The', b'<text xml:space="preserve">THE', b'reserve">the', b'x="observe">the', b'x="observe">The',
         b'  <page>\n    <title>', b'  <page>\n    <title>  <page>\n    <title>', b'a  <page>\n    <title>b  <page>\n    <title>C', b'</title>\n    <title>iPod</title>', b'eBay', b'iPod. eBay', b'. iPod', b'. IPod', b'. IPOD', b'. ipod',
         b'McDonald. McDonald', b'. McD', b'. mCd', b'. ABc', b'. aBC', b'. AbC', b'. abC',
         b'. \x08a', b'. \x08A', b'\x08', b'\x08\x08', b'.\x08 a', b'. a\x08', b'\x0c', b'\x0c\x08', b'\x40', b'. \x40a', b'. @A', b'. @a', b'@a', b'@A', b'\x06', b'\x07', b'. \x07a', b'. \x06A', b'\x07A\x06', b'. \x0ca', b'. \x0cA',
         b'. \xc3\xa9t\xc3\xa9', b'. \xc3\x89t\xc3\xa9', b'\xc3\xa9. Fin', b'\xc3\xa9. fin', b'. ' + b'a' * 70, b'. ' + b'A' + b'a' * 70, b'. ' + b'A' * 70, b'. ' + b'aB' * 40, b'.        The', b'.         The', b'.         the',
         b'. internationalisation', b'. Internationalisation', b'. xqzinternational', b'. Xqzinternational', b'. internationalxqz', b'. Internationalxqz', b'. INTERNATIONALxqz', b'. q', b'. Q', b'. qq', b'. Qq', b'. QQ', b'. qQ']
PIECES = [b'. ', b'.', b' ', b'\n', b'\n\n', b'==', b'= ', b'[', b'[[', b']', b'|', b'*', b'#', b':', b"'''", b"''", b'>', b'<title>', b'eserve">', b'/* ', b'"[:', b'%', b'&', b'-', b'(', b'?', b'!', b'3', b'0.5',
          b'\x08', b'\x0c', b'\x40', b'\x06', b'\x07', b'\xc3\xa9', b'\xff', b'a', b'A', b'I', b'the', b'The', b'THE', b'of', b'Of', b'x', b'X', b'e.g', b'U.S', b'iPod', b'zqxj', b'Zqxj', b'ZQXJ', b'international', b'International']


def cmd_unit():
    rnd = random.Random(0); texts = set(CASES)
    texts.update(b''.join(p) for n in range(1, 7) for p in itertools.product([b'a', b'B', b'.', b' ', b'\n', b'[', b'=', b'\x08'], repeat=n))  # 299,592 short texts
    texts.update(b''.join(p) for n in range(1, 5) for p in itertools.product([b'the', b'The', b'TH', b'. ', b'.', b'\n', b'[', b"'", b'|', b'\x40', b'\x0c', b'q'], repeat=n))
    texts.update(b''.join(rnd.choices(PIECES, k=rnd.randint(1, 12))) for _ in range(300000))
    texts.update(bytes(rnd.choices(range(256), k=rnd.randint(1, 24))) for _ in range(100000))
    with open(SRC, 'rb') as f: real = f.read(4 << 20)
    for _ in range(100000):  # real text with one piece inserted, deleted or case-flipped
        p = rnd.randrange(len(real) - 200); t = bytearray(real[p:p + rnd.randint(20, 160)]); q = rnd.randrange(len(t)); k = rnd.random()
        if k < .4: t[q:q] = rnd.choice(PIECES)
        elif k < .6: del t[q:q + rnd.randint(1, 3)]
        else: t[q:q + 1] = bytes(t[q:q + 1]).swapcase()
        texts.add(bytes(t))
    texts = sorted(texts); print(len(texts), 'distinct texts,', len(CASES), 'hand-written')
    for arm in CAP_BASE:
        cd = codec(arm); base = codec(arm, cap=False); enc = {}; shorter = longer = 0
        for t in texts:
            s = cd.encode(t); assert cd.decode(s) == t, (arm, t, s); enc[s] = t
            b = base.encode(t); assert base.decode(b) == t; shorter += len(s) < len(b); longer += len(s) > len(b)
        assert len(enc) == len(texts), 'two texts share a stream'
        for t in CASES[:40]:  # an article cut does not change the encoding: parts after a separator encode as in the whole
            for u in CASES[60:100]: assert cd.encode(t + SEP + u) == cd.encode(t + SEP) + cd.encode(u), (t, u)
        print(f'{arm}: round trip ok on {len(texts)} texts, {len(enc)} distinct streams (injective), {shorter} texts shorter and {longer} longer than without implied capitals; cut check ok')
    cd = codec('wcap'); print('examples (stream after the byte permutation):')
    for t in [b'It ended. The next', b'It ended. the next', b'It ended. THE next', b'e.g. foo', b'U.S. policy', b'3. the', b'* [link]', b'* [Link]']:
        print(f'  {t!r:24} -> {cd.encode(t)!r}   (wrt: {codec("wcap", cap=False).encode(t)!r})')


# ---------------------------------------------------------------- full main body
def cuts(n):
    """~n chunks of the main body, every cut at the end of an article separator"""
    c = [0]; step = MAIN // n + 1
    with open(SRC, 'rb') as f:
        while c[-1] < MAIN:
            p = min(c[-1] + step, MAIN)
            if p < MAIN:
                f.seek(p); d = f.read(8 << 20); j = d.find(SEP); p = p + j + len(SEP) if j >= 0 and p + j + len(SEP) < MAIN else MAIN
            c.append(p)
    return c


def work(a):
    arm, off, ln, stats = a
    with open(SRC, 'rb') as f: f.seek(off); text = f.read(ln)
    cd = codec(arm); s = cd.encode(text); ok = cd.decode(s) == text; r = dict(off=off, n=ln, ok=ok, stream=s, tmd5=hashlib.md5(text).hexdigest())
    if stats:
        r['base'] = len(codec(arm, cap=False).encode(text)); C = collections.Counter(); K = CAP_K
        for m in RUN.finditer(text):
            p = m.start(); c0 = text[p]
            C[(cap_rule(text[p - K:p] if p >= K else (CAP_START + text[:p])[-K:]), 1 if c0 >= 97 else 2 if m.end() - p > 1 and text[p + 1] < 97 else 0)] += 1
        r['rules'] = C; r['nocap'] = s.count(b'\x08'); r['lit08'] = text.count(b'\x08')
    return r


def cmd_full(arm):
    from multiprocessing import Pool
    res = {}; t0 = time.time()
    for n, stats in ((96, True), (61, False)):
        c = cuts(n); h = hashlib.md5(); ht = hashlib.md5(); tot = base = nocap = lit = 0; C = collections.Counter(); bad = 0; prev = None; joins = 0
        cd = codec(arm)
        with Pool(min(64, len(c) - 1)) as pool:
            for r in pool.imap(work, [(arm, s, e - s, stats) for s, e in zip(c, c[1:])]):
                bad += not r['ok']; h.update(r['stream']); tot += len(r['stream'])
                if stats: base += r['base']; C.update(r['rules']); nocap += r['nocap']; lit += r['lit08']
                if prev is not None and joins < 12:  # decode across a join: end of the previous chunk + start of this one
                    with open(SRC, 'rb') as f: f.seek(prev['off']); t2 = f.read(prev['n'] + r['n'])
                    assert cd.decode(prev['stream'] + r['stream']) == t2, 'join'; joins += 1
                prev = r if joins < 12 else None
        assert bad == 0 and c[-1] == MAIN
        print(f'{arm}: {len(c) - 1} chunks, {c[-1]} bytes, every chunk round trips, {joins} joins decoded as one stream; stream {tot} symbols, md5 {h.hexdigest()} ({time.time() - t0:.0f}s)', flush=True)
        res[n] = dict(chunks=len(c) - 1, bytes=c[-1], symbols=tot, md5=h.hexdigest())
        if stats:
            rules = []; sc = sl = 0
            for i, (name, _, imp, _) in enumerate(CAP_RULES):
                v = [C[(i, o)] for o in range(3)]; rules.append(dict(rule=name, implied=imp, cap=v[0], lower=v[1], upper=v[2], rate=100 * v[0] / max(v[0] + v[1], 1)))
                if imp: sc += v[0]; sl += v[1]
            v = [C[(-1, o)] for o in range(3)]; rules.append(dict(rule='(no rule)', implied=False, cap=v[0], lower=v[1], upper=v[2], rate=100 * v[0] / max(v[0] + v[1], 1)))
            assert lit == 0 and nocap == sl and base - tot == sc - sl, (lit, nocap, sl, base, tot, sc)  # every dropped flag and every marker is accounted for
            caps = sum(r['cap'] for r in rules)
            res.update(base_symbols=base, symbols=tot, removed=base - tot, removed_pct=100 * (base - tot) / base, flags_dropped=sc, nocap_marks=sl,
                       cap_words=caps, flags_dropped_pct_of_caps=100 * sc / caps, implied_rate=100 * sc / (sc + sl), rules=rules)
            print(f'  base {base} -> {tot} symbols: -{base - tot} ({100 * (base - tot) / base:.3f}%); {sc} flags dropped ({100 * sc / caps:.1f}% of {caps} capitalised first words), {sl} NOCAP marks; rate in implied contexts {100 * sc / (sc + sl):.2f}%')
            print('  rule       implied        cap      lower    upper  cap/(cap+lower)')
            for r in rules: print(f"  {r['rule']:10s} {str(r['implied']):7s} {r['cap']:10d} {r['lower']:10d} {r['upper']:8d}  {r['rate']:6.2f}%")
    assert len({(v['md5'], v['symbols']) for k, v in res.items() if isinstance(k, int)}) == 1, 'encoding depends on the cuts'
    print(f'{arm}: same stream for both cut sets')
    json.dump(res, open(f'{S}/verify_{arm}.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'unit': cmd_unit()
    else:
        for arm in sys.argv[2:] or list(CAP_BASE): cmd_full(arm)
