"""Convert the MongoDB sample data archive into one JSONL file per collection, as mongoexport writes it.

Source: https://www.mongodb.com/docs/manual/sample-data/ (download: https://atlas-education.s3.amazonaws.com/sampledata.archive,
a mongodump --archive file, 398,249,219 bytes, Last-Modified 2026-06-24). No MongoDB server is needed: the archive is parsed here.

Archive layout (mongo-tools archive format): magic 0x8199e26d; a prelude of BSON documents (archive header, then one metadata
document per collection: indexes and options) ended by an int32 -1 terminator; then blocks, each a namespace header BSON
document {db, collection, EOF, CRC} followed by that collection's BSON documents and an int32 -1 terminator. A collection may
span several blocks; its last block is an empty one whose header has EOF true.

Output, one line per document in archive order: relaxed Extended JSON v2 with compact separators and UTF-8 text, which is
mongoexport's default output (e.g. {"_id":{"$oid":"..."},"date":{"$date":"2017-01-01T00:00:00Z"},...}). Writes
<out>/collections/<db>.<collection>.jsonl and <out>/stats.json, then the benchmark sample (data/sample_texts/mongodb_*.jsonl):
the first whole lines of each SAMPLE collection up to SAMPLE_BYTES bytes.
Run: .venv/bin/python data/mongodb_sample/convert.py   (downloads the archive first if it is missing)
"""
import argparse, json, struct, subprocess
from pathlib import Path

from bson import decode_all
from bson.json_util import RELAXED_JSON_OPTIONS, dumps

ROOT = Path(__file__).resolve().parents[2]
URL = "https://atlas-education.s3.amazonaws.com/sampledata.archive"
OUT = Path("/data20/chandan.singh/data/mongodb_sample")
MAGIC = 0x8199E26D
# one collection per sample database for the short-input benchmark, chosen as the database's main collection
SAMPLE = ["sample_airbnb.listingsAndReviews", "sample_analytics.transactions", "sample_geospatial.shipwrecks",
          "sample_mflix.movies", "sample_restaurants.restaurants", "sample_supplies.sales",
          "sample_training.inspections", "sample_weatherdata.data"]
SAMPLE_BYTES = 100_000


def read_bson(f):
    """Next BSON document's raw bytes, or None at an int32 -1 terminator."""
    n = f.read(4)
    (size,) = struct.unpack("<i", n)
    if size == -1:
        return None
    return n + f.read(size - 4)


def parse(path):
    """{namespace: [raw BSON documents]} in archive order, plus the prelude metadata."""
    docs, meta = {}, []
    with open(path, "rb") as f:
        assert struct.unpack("<I", f.read(4))[0] == MAGIC, "not a mongodump archive"
        while (raw := read_bson(f)) is not None:
            meta.append(decode_all(raw)[0])
        while True:
            head = f.read(4)
            if not head:
                break
            (size,) = struct.unpack("<i", head)
            h = decode_all(head + f.read(size - 4))[0]
            ns = f"{h['db']}.{h['collection']}"
            lst = docs.setdefault(ns, [])
            while (raw := read_bson(f)) is not None:
                lst.append(raw)
    return docs, meta


def line(raw):
    return dumps(decode_all(raw)[0], json_options=RELAXED_JSON_OPTIONS, separators=(",", ":"), ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", default=str(OUT / "sampledata.archive")); a = ap.parse_args()
    arc = Path(a.archive)
    if not arc.exists():
        subprocess.run(["curl", "-sf", URL, "-o", str(arc)], check=True)
    docs, meta = parse(arc)
    (OUT / "collections").mkdir(parents=True, exist_ok=True)
    stats = {"archive_bytes": arc.stat().st_size, "header": {k: str(v) for k, v in meta[0].items()}, "collections": {}}
    for ns, lst in sorted(docs.items()):
        text = "".join(map(line, lst)).encode()
        (OUT / "collections" / f"{ns}.jsonl").write_bytes(text)
        stats["collections"][ns] = {"documents": len(lst), "bson_bytes": sum(map(len, lst)), "jsonl_bytes": len(text)}
        if ns in SAMPLE:
            out, n = [], 0
            for l in text.splitlines(keepends=True):
                if n + len(l) > SAMPLE_BYTES and out:
                    break
                out.append(l); n += len(l)
            (ROOT / "data/sample_texts" / f"mongodb_{ns.removeprefix('sample_').replace('.', '_')}.jsonl").write_bytes(b"".join(out))
        print(ns, stats["collections"][ns], flush=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    (ROOT / "data/mongodb_sample/stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
