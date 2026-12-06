"""Exact lossless transform of the interlanguage block: a link whose text is the page's own title is written without it.

Layout of the cleaned text (.ready4cmix) as in scripts/fail/ts_transform.py. The interlanguage block holds, for every page
whose text ends with interlanguage links, the lines from the first such link to the line with </text> (one group per
page, in body order). A page has a group iff its body has a '<text ' line that is not '<text xml:space="preserve" />'
and no '</text>' (the end of its text was moved).
Rule (an involution, so forward == inverse and no escape is needed): a line of a group that matches
  \\[[a-z-]+:T\\](</text>)?   (T greedy)
is rewritten with T := '' if T == title, T := title if T == '', else unchanged; title = the bytes between
'    <title>' and '</title>' of the page's title line in the body (same cleaned form as the block).
The transformer never sees the title when it codes the block (the tail is a separate piece), so 244,176 of the 677,708
links (34,987 of them the first link of their group) lose their text.

Run:  PY lang_title_transform.py test             round trip of the whole text, counts
      PY lang_title_transform.py build --out DIR  DIR/in.bin (WRT stream of the edited text), DIR/meta.json, DIR/side.bin (empty):
          same layout as ts_transform.py build, so ilhp01_ts_ppmd.sbatch / ts_tail_data.py / the tail scoring apply unchanged
"""
import argparse, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'lbpe')); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'fail'))
import make_lbpe_data as L
from ts_transform import split_text
LINK = re.compile(rb'\[([a-z\-]+):(.*)\](</text>)?', re.S)


def moved_titles(body):
    """titles of the pages with a group, in body order"""
    out = []; st = None
    for l in body.split(b'\n'):
        if l.startswith(b'    <title>'):
            if st is not None and st[1] == 1 and st[2] == 0: out.append(st[0])
            st = [l[11:l.rindex(b'</title>')], 0, 0]
        if st is None: continue
        if b'<text ' in l:
            st[1] += 1
            if b'<text xml:space="preserve" />' in l: st[2] += 1
        if b'</text>' in l: st[2] += 1
    if st is not None and st[1] == 1 and st[2] == 0: out.append(st[0])
    return out


def swap_block(block, titles):
    lines = block.split(b'\n'); assert lines[-1] == b''; out = []; g = 0; n = 0
    for l in lines[:-1]:
        m = LINK.fullmatch(l)
        if m:
            t = titles[g]; T = m.group(2)
            if T == t: l = b'[' + m.group(1) + b':]' + (m.group(3) or b''); n += 1
            elif T == b'': l = b'[' + m.group(1) + b':' + t + b']' + (m.group(3) or b''); n += 1
        if b'</text>' in l: g += 1
        out.append(l)
    assert g == len(titles), (g, len(titles))
    return b'\n'.join(out) + b'\n', n


def transform(text):
    main, i2, hs, ls = split_text(text); titles = moved_titles(text[22:main])
    intro = text.index(b'<mediawiki', len(text) - 20000)
    assert i2 + hs + ls == intro
    blk, n = swap_block(text[i2 + hs:intro], titles)
    sizes = b'%d\n%d\n' % (hs, len(blk)); tsize = len(sizes) + hs + len(blk)
    return (b'%-21d\n' % tsize)[:22] + text[22:main] + sizes + text[i2:i2 + hs] + blk + text[intro:], n


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['test', 'build']); p.add_argument('--out', default='')
    a = p.parse_args()
    text = open(L.SRC, 'rb').read(); assert text[21:22] == b'\n'
    new, n = transform(text)
    if a.cmd == 'test':
        back, n2 = transform(new)
        print(f'text {len(text)} -> {len(new)} bytes ({len(new) - len(text):+d}), {n} link lines rewritten, inverse rewrote {n2}, '
              f'round trip byte-identical: {back == text}, md5 {hashlib.md5(text).hexdigest()} / {hashlib.md5(back).hexdigest()}')
        assert back == text and n == n2
    else:
        os.makedirs(a.out, exist_ok=True)
        main = split_text(new)[0]; assert main == L.MAIN and new[22:main] == text[22:main]
        C = L.Codec(L.english(), 'wrt'); old_stream = open('/data20/chandan.singh/hutter/fail/wrt_full.bin', 'rb').read()
        c1 = text.index(L.SEP, 22) + len(L.SEP); e_old1 = C.encode(text[:c1]); e_oldtail = C.encode(text[main:])
        assert old_stream.startswith(e_old1) and old_stream.endswith(e_oldtail)
        e_new1 = C.encode(new[:c1]); e_newtail = C.encode(new[main:])
        assert C.decode(e_newtail) == new[main:] and C.decode(e_new1) == new[:c1]
        stream = e_new1 + old_stream[len(e_old1):len(old_stream) - len(e_oldtail)] + e_newtail
        open(f'{a.out}/in.bin', 'wb').write(stream); open(f'{a.out}/side.bin', 'wb').write(b'')
        cl = new.rindex(L.SEP, 0, main) + len(L.SEP); cuts = [cl] + [m.end() for m in re.finditer(re.escape(L.SEP), new[main:])]
        cuts = [cl] + [main + c for c in cuts[1:]] + [len(new)]; pieces = [len(C.encode(new[s:e])) for s, e in zip(cuts, cuts[1:])]
        assert stream.endswith(C.encode(new[cl:])) and sum(pieces) == len(C.encode(new[cl:]))
        meta = dict(mode='lang_title', moved=n, side_bytes=0, text_bytes=len(new), stream_symbols=len(stream),
                    tail_start_symbol=len(stream) - len(e_newtail), tail_symbols=len(e_newtail),
                    art_start_symbol=len(stream) - sum(pieces), piece_symbols=pieces,
                    first_piece_changed=e_new1 != e_old1, stream_md5=hashlib.md5(stream).hexdigest(),
                    old_tail_symbols=len(e_oldtail))
        json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1); print(json.dumps(meta))
