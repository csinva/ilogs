"""The public API (ilogs/api.py, ilogs/cli.py) on CPU: container, frames, non-UTF-8 patches, checks and the command line.
The model coder is replaced by an identity fake, so these tests need no GPU or weights; the GPU round trip of the real
coder is the integration test at the end (skipped without CUDA and the default coder's weights)."""
import io
import os

import pytest

import ilogs
from ilogs import api, cli


@pytest.fixture
def fake(monkeypatch):
    """the model coder as the identity (UTF-8 bytes of the text), counting calls"""
    from ilogs import gb_archive
    calls = []
    monkeypatch.setattr(api, "_coder", lambda name: (None, {}))
    monkeypatch.setattr(api, "_ids", lambda name: (b"W" * 8, b"T" * 8))
    monkeypatch.setattr(api, "_env_text", lambda: "test env")
    monkeypatch.setattr(gb_archive, "compress_archive", lambda c, texts, **o: calls.append(texts) or texts[0].encode("utf-8"))
    monkeypatch.setattr(gb_archive, "decompress_archive", lambda c, b: [bytes(b).decode("utf-8")])
    monkeypatch.setattr(api, "SMALL", 0)  # keep the model frame even when xz is smaller
    return calls


CASES = [b"", b"plain text\n", "héllo wörld   <|endoftext|>\r\n﻿".encode(), b"\x00" * 10,
         b"log line \xff\xfe stray bytes\n" + b"x" * 1000, bytes(range(256)) * 4, b"tail \xe2\x82"]


@pytest.mark.parametrize("data", CASES)
def test_roundtrip(fake, data):
    blob = ilogs.compress(data)
    assert ilogs.decompress(blob) == data
    i = ilogs.info(blob)
    assert i["raw_bytes"] == len(data)
    assert i["coder"] == (api.DEFAULT_CODER if "model" in i["modes"] else None)  # format 3: no coder id without model frames


def test_modes(fake):
    assert ilogs.info(ilogs.compress(b"text\n"))["modes"] == ["model"]
    assert ilogs.info(ilogs.compress(b"a \xff b" + b"c" * 500))["modes"] == ["model"]  # one stray byte: a patch, not xz
    assert ilogs.info(ilogs.compress(bytes(range(256)) * 4))["modes"] == ["xz"]  # mostly not UTF-8
    assert ilogs.info(ilogs.compress(b""))["modes"] == ["stored"]


def test_small_header(fake, monkeypatch):
    """format 3: a tiny input costs at most 16 bytes more than xz (here: 6-byte header + 7-byte frame header + stored bytes)"""
    import lzma
    monkeypatch.setattr(api, "SMALL", 64 << 10)  # the shipped choice: the smaller of model and xz / stored
    for d in (b"", b"x", b"0123456789", b"some log line\n" * 7):
        blob = ilogs.compress(d)
        assert ilogs.decompress(blob) == d and len(blob) <= len(lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)) + 16
    assert api._read_header(io.BytesIO(api._header("research-coder-x"))) == "research-coder-x"  # unregistered: named


def test_format2_still_reads(fake):
    """archives written before format 3 (format byte 2, coder name, xz frames) decode"""
    import lzma
    import struct
    import zlib
    name = api.DEFAULT_CODER.encode()
    d = b"old archive text\n" * 3
    x = lzma.compress(d, preset=9 | lzma.PRESET_EXTREME)
    old = api.MAGIC + bytes([2, len(name)]) + name + b"\x01" + api._varint(len(d)) + struct.pack("<I", zlib.crc32(d)) + api._varint(len(x)) + x
    assert ilogs.decompress(old) == d and ilogs.info(old)["coder"] == api.DEFAULT_CODER
    m = d  # a model frame under the identity fake
    pay = b"W" * 8 + b"T" * 8 + api._varint(8) + b"test env" + api._varint(0) + m
    old = api.MAGIC + bytes([2, len(name)]) + name + b"\x00" + api._varint(len(d)) + struct.pack("<I", zlib.crc32(d)) + api._varint(len(pay)) + pay
    assert ilogs.decompress(old) == d


def test_patches_keep_text_valid(fake):
    ilogs.compress(b"ab\xffcd" + b"e" * 300 + b"\xc3")
    (text,) = fake[-1]
    assert text == "abcd" + "e" * 300 and text.encode("utf-8")


def test_frames(fake, monkeypatch):
    monkeypatch.setattr(api, "FRAME", 64)
    data = b"".join(b"line %d of the log\n" % i for i in range(40)) + b"no newline " * 20
    blob = ilogs.compress(data)
    i = ilogs.info(blob)
    assert i["frames"] > 5 and ilogs.decompress(blob) == data
    assert all(t[0].endswith("\n") for t in fake if "\n" in t[0])  # a frame ends at a newline when its window has one


def test_str_input(fake):
    assert ilogs.decompress(ilogs.compress("café")) == "café".encode()


def test_corruption(fake):
    blob = bytearray(ilogs.compress(b"some text\n"))
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(b"nope")
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(bytes(blob[:-3]))
    blob[-1] ^= 1
    with pytest.raises(ilogs.FormatError):
        ilogs.decompress(bytes(blob))
    newer = bytearray(blob)
    newer[4] = api.FORMAT + 1
    with pytest.raises(ilogs.FormatError, match="upgrade"):
        ilogs.info(bytes(newer))


def test_malformed(fake):
    """every damaged archive raises FormatError (never IndexError, LZMAError, UnicodeDecodeError), with bounded memory"""
    import lzma
    import struct
    import zlib
    good = ilogs.compress(b"line one\nline two\n" * 20)
    hdr = api._header(api.DEFAULT_CODER)
    bomb = lzma.compress(b"\0" * (50 << 20))
    bad = [b"", b"ILGZ", good[:7], good[:-1], api.MAGIC + bytes([api.FORMAT, 3]) + b"\xff\xfe\xfd",
           hdr + b"\x01\x05" + struct.pack("<I", 0) + b"\x03abc",  # xz frame that is not xz
           hdr + b"\x01\x01" + struct.pack("<I", zlib.crc32(b"\0")) + api._varint(len(bomb)) + bomb,  # bomb
           hdr + b"\x07\x01" + struct.pack("<I", 0) + b"\x00",  # unknown mode
           hdr + b"\x01" + b"\xff" * 12,  # endless varint
           hdr + b"\x01" + api._varint(api.FRAME + 1) + struct.pack("<I", 0) + b"\x00"]
    for b in bad:
        with pytest.raises(ilogs.FormatError):
            ilogs.decompress(b)


def test_malformed_format3(fake):
    """format-3 headers and frame modes 2 (stored) / 3 (raw LZMA2): damage raises FormatError with bounded memory"""
    import lzma
    import struct
    import zlib
    h0 = api.MAGIC + bytes([3, api.NO_CODER])
    hid = api._header(api.DEFAULT_CODER)
    l2bomb = lzma.compress(b"\0" * (50 << 20), format=lzma.FORMAT_RAW, filters=api._L2)
    fr = lambda mode, n, crc, p: bytes([mode]) + api._varint(n) + struct.pack("<I", crc) + api._varint(len(p)) + p
    bad = [h0 + fr(3, 1, zlib.crc32(b"\0"), l2bomb),  # raw LZMA2 inflating far past the declared length
           h0 + fr(3, 5, 0, b"\xff\xff\xff"),  # not LZMA2
           h0 + fr(2, 5, zlib.crc32(b"abcde"), b"abcd"),  # stored frame shorter than declared
           h0 + fr(2, 3, 0, b"abc"),  # stored frame with a wrong CRC
           h0 + fr(0, 3, zlib.crc32(b"abc"), b"abc"),  # model frame without a coder
           api.MAGIC + bytes([3, 200]) + fr(2, 1, zlib.crc32(b"a"), b"a"),  # unknown coder id
           api.MAGIC + bytes([3, api.NAMED]),  # named coder, name missing
           api.MAGIC + bytes([3, api.NAMED, 5]) + b"ab",  # named coder, name truncated
           api.MAGIC + bytes([4, 1])]  # newer format
    for b in bad:
        with pytest.raises(ilogs.FormatError):
            ilogs.decompress(b)
    assert ilogs.decompress(hid + fr(2, 3, zlib.crc32(b"abc"), b"abc")) == b"abc"  # stored frame under a coder id


def test_coder_ids_registry():
    """CODER_IDS is append-only: ids 1..7 keep their names (archives store only the id)"""
    first = {1: "ilogs-gpu-v20.3", 2: "ilogs-gpu-v20.2", 3: "ilogs-gpu-v20.1", 4: "ilogs-gpu-v20", 5: "ilogs-gpu-v20-12-layer",
             6: "ilogs-gpu-v19.10", 7: "ilogs-gpu-v19.9"}
    assert all(api.CODER_IDS[k] == v for k, v in first.items())
    assert len(set(api.CODER_IDS.values())) == len(api.CODER_IDS) and api.NO_CODER not in api.CODER_IDS
    assert api.NAMED not in api.CODER_IDS


def test_coder_mismatch(fake, monkeypatch):
    blob = ilogs.compress(b"text from another install\n" * 10)
    assert ilogs.info(blob)["written_by"] == ["test env"] and ilogs.info(blob)["weights"] == [(b"W" * 8).hex()]
    monkeypatch.setattr(api, "_ids", lambda name: (b"X" * 8, b"T" * 8))
    with pytest.raises(ilogs.CoderMismatch, match="weights"):
        ilogs.decompress(blob)


def test_verify_catches_engine_fault(fake, monkeypatch):
    from ilogs import gb_archive
    monkeypatch.setattr(gb_archive, "decompress_archive", lambda c, b: [bytes(b).decode("utf-8")[:-1]])
    with pytest.raises(RuntimeError, match="did not decode"):
        ilogs.compress(b"hello world\n" * 10, verify=True)
    ilogs.compress(b"hello world\n" * 10)  # default: no decode, the archive is returned


def test_research_flags(monkeypatch):
    monkeypatch.setenv("ILOGS_HEAD_WINDOWS", "1")
    monkeypatch.delenv("ILOGS_RESEARCH", raising=False)
    with pytest.raises(RuntimeError, match="research flags"):
        api._check_env()
    monkeypatch.setenv("ILOGS_RESEARCH", "1")
    api._check_env()
    monkeypatch.delenv("ILOGS_HEAD_WINDOWS"); monkeypatch.delenv("ILOGS_RESEARCH")
    monkeypatch.setenv("ILOGS_GPU_GB", "8")  # a memory cap does not change bytes: allowed
    api._check_env()


def test_fork_guard(monkeypatch):
    inherited = ("c", object(), {}, -1)  # loaded by another pid
    monkeypatch.setattr(api, "_cur", inherited)
    monkeypatch.setattr(api, "_orphans", [])
    with pytest.raises(RuntimeError, match="fork"):
        api._coder("c")
    assert api._cur is None and api._orphans == [inherited]  # kept alive: collecting it would run the parent's cleanup


def test_short_reads(fake, monkeypatch):
    class Trickle(io.RawIOBase):
        def __init__(self, b):
            self.b = io.BytesIO(b)

        def read(self, n=-1):
            return self.b.read(min(n, 7) if n and n > 0 else 7)
    monkeypatch.setattr(api, "FRAME", 100)
    data = b"".join(b"row %d\n" % i for i in range(200))
    assert b"".join(api._chunks(Trickle(data))) == data


def test_split_join_fuzz():
    import random
    rng = random.Random(0)
    pieces = [b"a", b"\n", "\u00e9".encode(), "\u65e5".encode(), "\U0001f680".encode(), b"\xff", b"\xc3", b"\xe2\x82",
              b"\x00", b"\xed\xa0\x80"]
    for _ in range(2000):
        d = b"".join(rng.choice(pieces) for _ in range(rng.randint(0, 40))) + b"x" * rng.choice([0, 500])
        sp = api._split(d)
        if sp is not None:
            assert api._join(*sp) == d
            sp[0].encode("utf-8")  # no surrogates left: valid UTF-8 text


def test_selftest_entries():
    """each stored self-test entry still matches its version (else a redefined version silently loses its check)"""
    for name, (ident, shas) in api.SELFTEST.items():
        assert len(ident) == 16 and all(len(h) == 16 for h in shas), name
        try:
            api._paths(name)
        except FileNotFoundError:
            continue  # weights not on this machine
        assert api._identity(name) == ident, f"{name} changed since its self-test hashes were measured: re-measure them"


def test_selftest_text_fixed():
    t = api._selftest_text()
    assert len(t) > 15000 and t == api._selftest_text() and "\u65e5" in t


def test_files(fake, tmp_path):
    src = tmp_path / "app.log"
    src.write_bytes(b"x = 1\n" * 100)
    dst = ilogs.compress_file(src)
    assert dst.name == "app.log.ilog" and src.exists()
    with pytest.raises(FileExistsError):
        ilogs.compress_file(src)
    src.rename(tmp_path / "orig.log")
    out = ilogs.decompress_file(dst)
    assert out == src and out.read_bytes() == (tmp_path / "orig.log").read_bytes()
    assert not list(tmp_path.glob("*.part"))
    assert ilogs.info(dst)["raw_bytes"] == 600


def test_cli(fake, tmp_path, capsys):
    f = tmp_path / "a.txt"
    f.write_bytes(b"hello\n" * 50)
    assert cli.main([str(f), "-v"]) == 0 and (tmp_path / "a.txt.ilog").exists() and f.exists()
    assert cli.main([str(f)]) == 1  # output exists: an error message, not a traceback
    assert "exists" in capsys.readouterr().err
    assert cli.main(["-l", str(tmp_path / "a.txt.ilog")]) == 0
    assert "ratio" in capsys.readouterr().out
    assert cli.main(["-t", str(tmp_path / "a.txt.ilog")]) == 0
    os.remove(f)
    assert cli.main(["-d", "--rm", str(tmp_path / "a.txt.ilog")]) == 0
    assert f.read_bytes() == b"hello\n" * 50 and not (tmp_path / "a.txt.ilog").exists()
    assert cli.main([str(tmp_path / "missing")]) == 1


def test_wheel_has_every_imported_module():
    """setup.py's wheel filter keeps every ilogs module that a shipped module imports (lazily included): a gap would break
    pip installs only on the code path that needs it (e.g. reading an archive that used a newer side stream)"""
    import ast
    import sys
    import types
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    fake = types.ModuleType("setuptools")
    fake.setup, fake.Extension = (lambda **k: None), (lambda *a, **k: None)
    cmd = types.ModuleType("setuptools.command")
    bp = types.ModuleType("setuptools.command.build_py")
    bp.build_py = type("build_py", (), {})
    saved = {k: sys.modules.get(k) for k in ("setuptools", "setuptools.command", "setuptools.command.build_py")}
    sys.modules.update({"setuptools": fake, "setuptools.command": cmd, "setuptools.command.build_py": bp})
    try:
        ns = {}
        exec(compile((root / "setup.py").read_text(), "setup.py", "exec"), ns)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    shipped = {}
    for f in (root / "ilogs").rglob("*.py"):
        rel = f.relative_to(root).with_suffix("")
        pkg, mod = ".".join(rel.parts[:-1]), rel.parts[-1]
        if "__pycache__" not in rel.parts and not ns["_skip"](pkg, mod):
            shipped[".".join(rel.parts) if mod != "__init__" else pkg] = f
    missing = []
    for name, f in shipped.items():
        base = name.split(".") if f.name == "__init__.py" else name.split(".")[:-1]
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                parts = base[:len(base) - node.level + 1] + (node.module.split(".") if node.module else [])
                targets = [".".join(parts)] if node.module else [".".join(parts + [a.name]) for a in node.names]
                for t in targets:
                    src = root / Path(*t.split("."))
                    native = not src.with_suffix(".py").exists() and not (src / "__init__.py").exists()  # a C extension
                    if t not in shipped and not native and t.split(".")[-1] != "__version__":
                        missing.append((name, t))
    assert not missing, f"wheel filter drops modules that shipped code imports: {sorted(set(missing))}"


def test_import_is_light():
    import subprocess
    import sys
    code = "import sys, ilogs; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


def _gpu_ready():
    try:
        import torch
        api._paths(api.DEFAULT_CODER)
        return torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > api.MIN_FREE_GB * 2**30
    except Exception:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _gpu_ready(), reason="needs CUDA and the default coder's weights")
def test_gpu_roundtrip():
    data = "".join(f'{{"step": {i}, "tool": "bash", "cmd": "ls -la /tmp/{i % 7}"}}\n' for i in range(3000)).encode()
    blob = ilogs.compress(data)
    assert ilogs.decompress(blob) == data and ilogs.info(blob)["modes"] == ["model"] and len(blob) < len(data) / 5
