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
    assert i["raw_bytes"] == len(data) and i["coder"] == api.DEFAULT_CODER


def test_modes(fake):
    assert ilogs.info(ilogs.compress(b"text\n"))["modes"] == ["model"]
    assert ilogs.info(ilogs.compress(b"a \xff b" + b"c" * 500))["modes"] == ["model"]  # one stray byte: a patch, not xz
    assert ilogs.info(ilogs.compress(bytes(range(256)) * 4))["modes"] == ["xz"]  # mostly not UTF-8
    assert ilogs.info(ilogs.compress(b""))["modes"] == ["xz"]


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
