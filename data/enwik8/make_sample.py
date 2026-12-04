"""Benchmark sample of enwik8 (https://mattmahoney.net/dc/textdata.html: the first 10^8 bytes of the English Wikipedia XML dump
enwik9, the Hutter Prize's former test file; MD5 a1fa5ffddb56f4953e226637dabbb36a).

enwik8 is read as the first 10^8 bytes of enwik9 (here /data20/chandan.singh/hutter/enwik9/enwik9, used read-only; the MD5 is
checked). The sample is N slices of SLICE bytes, slice k starting at the first "  <page>" line at or after k * 10^8 / N, cut back
to a line end, written to data/sample_texts/enwik8_<k>.xml. Set ids: enwik8-10k (first 10,000 bytes of each slice, report 01
Sec. 1), enwik8-full (the whole slices), enwik8-100k.
Run: .venv/bin/python data/enwik8/make_sample.py
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENWIK9 = Path("/data20/chandan.singh/hutter/enwik9/enwik9")
MD5 = "a1fa5ffddb56f4953e226637dabbb36a"
N, SLICE = 8, 100_000


def main():
    with open(ENWIK9, "rb") as f:
        data = f.read(10 ** 8)
    assert hashlib.md5(data).hexdigest() == MD5, "not enwik8"
    for k in range(N):
        a = data.index(b"  <page>", k * len(data) // N)
        b = data.rindex(b"\n", a, a + SLICE) + 1
        out = ROOT / "data/sample_texts" / f"enwik8_{k}.xml"
        out.write_bytes(data[a:b])
        title = data[a:b].split(b"<title>", 1)[1].split(b"</title>", 1)[0].decode()
        print(out.name, "offset", a, "bytes", b - a, "first article:", title)


if __name__ == "__main__":
    main()
