"""Smoke check for env-flagged kernel probes (fk memo): zip + unzip 2 MB of enwik8 with VERSION under the current environment,
print the archive sha256 and the round trip. Compare the sha across flag settings (same integers => same archive).
Run: [FLAGS] .venv/bin/python data/benchmarks/fk_smoke.py VERSION"""
import hashlib, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(1, str(ROOT / "data" / "benchmarks"))
from ilogs import gb_archive, versions  # noqa: E402
from ilogs.engine_coder import EngineCoder  # noqa: E402
V = versions.VERSIONS[sys.argv[1]]; A = dict(V.get("archive", {})); A.pop("gains", None)
c = EngineCoder(V["model"], **V["coder"])
raw = open("/data20/chandan.singh/hutter/enwik9/enwik9", "rb").read(2 << 20)
x = [raw[i:i + (1 << 19)].decode("utf-8", "replace") for i in range(0, len(raw), 1 << 19)]
a = gb_archive.compress_archive(c, x, **A)
y = gb_archive.decompress_archive(c, a)
print("FKSMOKE", {k: v for k, v in os.environ.items() if k.startswith("ILOGS_")}, hashlib.sha256(a).hexdigest()[:16], len(a), "roundtrip", y == x, flush=True)
assert y == x
