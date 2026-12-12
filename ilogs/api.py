"""The public ilogs API: lossless compression of text and logs with a language model (one NVIDIA GPU).

    import ilogs
    blob = ilogs.compress(b"...")          # bytes or str in, bytes out
    data = ilogs.decompress(blob)          # the original bytes, exactly
    ilogs.compress_file("large_text.txt")  # writes large_text.txt.ilog (streams; any size)
    ilogs.decompress_file("large_text.txt.ilog")  # writes large_text.txt
    ilogs.info("large_text.txt.ilog")      # coder, sizes, ratio (reads headers only, no model)

Format 1: MAGIC | u8 format | u8 len(coder) | coder name (ascii) | frame*
  frame = u8 mode | varint raw bytes | u32 crc32(raw) | varint payload bytes | payload
  mode 0 (model): varint n | n patches (varint char offset delta, varint len, bytes) | ilogs GB archive (ilogs/gb_archive.py)
         of the frame's text; patches put back byte runs that are not UTF-8, so one stray byte does not cost the frame
  mode 1 (xz): the raw bytes, xz-compressed (empty input, mostly binary input, text the tokenizer cannot take, or small
         inputs where xz is smaller)
A frame holds at most FRAME bytes, cut after a newline, so memory stays bounded and a 1 GB log is one frame, the size the
benchmarks measure. decompress checks every frame's length and CRC32. The coder name picks the coder on decompress, so an
archive stays readable as long as its coder version (ilogs/versions.py) and weights exist.

Input bytes are coded as given (no JSON minification), as in the per-GB benchmarks.

Weights: a coder version needs its tokenizer + config dir, its integer model file and its token-pair dictionary, found in
a model bundle under $ILOGS_HOME when that is set, else at the paths in ilogs/versions.py, else in a bundle under
~/.cache/ilogs. `python -m ilogs.bundle VERSION DEST` writes a bundle; its directory names are part of the archive
fingerprint, so archives come out byte-identical either way.
"""
import io
import lzma
import os
import re
import struct
import threading
import warnings
import zlib
from pathlib import Path

MAGIC = b"ILGZ"
FORMAT = 1
SUFFIX = ".ilog"  # archive extension; ".ilg" (before 2026-12-12) still decompresses to the name without it
OLD_SUFFIXES = (".ilg",)
DEFAULT_CODER = "ilogs-gpu-v19.9"
FRAME = 1 << 30  # max raw bytes per frame
SMALL = 64 << 10  # below this, keep the smaller of the model archive and xz
MAX_PATCH = 0.01  # a frame with more non-UTF-8 bytes than this fraction goes to xz
MIN_FREE_GB = 12  # free GPU memory the coder needs (weights, kernels and a few hundred KV slots)
MODEL, XZ = 0, 1


class FormatError(ValueError):
    """Not an ilogs archive, a truncated or corrupted one, or a newer format."""


# --------------------------------------------------------------------------- the coder (one per process, loaded on first use)
_lock = threading.RLock()
_cur = None  # (coder name, EngineCoder, archive options)


def _home():
    return Path(os.environ.get("ILOGS_HOME", Path.home() / ".cache" / "ilogs"))


def _paths(name):
    """(model dir, int model file, pairs dir or None) of a coder version."""
    from .versions import VERSIONS
    if name not in VERSIONS:
        raise ValueError(f"unknown ilogs coder {name!r} (default {DEFAULT_CODER})")
    v = VERSIONS[name]
    if v.get("kind") != "engine" or not v["coder"].get("int_model"):
        raise ValueError(f"{name} is a research coder; the API runs integer-engine coders (default {DEFAULT_CODER})")
    model, imodel = Path(v["model"]), Path(v["coder"]["int_model"])
    b = _home() / imodel.parent.name
    bm, bi = b / model.name, b / imodel.parent.name / imodel.name
    found = [(bm, bi, b / "pairs")] if "ILOGS_HOME" in os.environ else []  # an explicit bundle wins
    for m, i, p in found + [(model, imodel, None), (bm, bi, b / "pairs")]:
        if (m / "config.json").exists() and i.exists():
            return m, i, p
    raise FileNotFoundError(f"weights of {name} not found: expected a model bundle at {b} (set ILOGS_HOME, or write one "
                            f"with `python -m ilogs.bundle {name} DEST` on a machine that has the weights)")


def _drop():
    global _cur
    if _cur is not None:
        _cur = None
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def _coder(name):
    """(coder, archive options) of a coder version; one coder per process (a coder sets process-wide kernel state and holds
    most of the GPU's memory), so loading another version frees the current one."""
    global _cur
    if _cur is not None and _cur[0] == name:
        return _cur[1], _cur[2]
    model, imodel, pairs_dir = _paths(name)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("ilogs needs an NVIDIA GPU with CUDA (its integer engine runs Triton kernels)")
    flags = sorted(k for k in os.environ if k.startswith("ILOGS_") and k != "ILOGS_HOME")
    if flags:
        warnings.warn(f"ilogs: research flags set ({', '.join(flags)}); they may change speed or archive bytes", stacklevel=3)
    _drop()
    from . import pairs
    from .engine_coder import EngineCoder
    from .versions import VERSIONS
    if pairs_dir is not None:
        pairs.PAIRS_DIR = str(pairs_dir)
    v = VERSIONS[name]
    kw = dict(v["coder"], int_model=str(imodel))
    free = torch.cuda.mem_get_info()[0] / 2**30  # KV slots are not part of the archive bytes: fit them to this GPU
    if free < MIN_FREE_GB:
        raise RuntimeError(f"ilogs needs about {MIN_FREE_GB} GB of free GPU memory; {free:.1f} GB is free")
    kw["kv_gb"] = min(float(kw.get("kv_gb", 40.0)), 0.6 * free)
    _cur = (name, EngineCoder(str(model), **kw), dict(v.get("archive", {})))
    return _cur[1], _cur[2]


def _model_call(name, fn):
    with _lock:
        coder, opts = _coder(name)
        try:
            return fn(coder, opts)
        except Exception as e:
            if not (isinstance(e, ValueError) and "does not survive tokenization" in str(e)):
                _drop()  # unknown coder state after a failure (e.g. CUDA out of memory)
            raise


# --------------------------------------------------------------------------- frames
_BAD = re.compile("[\udc80-\udcff]+")


def _varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _read_varint(f):
    n = shift = 0
    while True:
        c = f.read(1)
        if not c:
            raise FormatError("truncated ilogs archive")
        n |= (c[0] & 0x7F) << shift
        shift += 7
        if not c[0] & 0x80:
            return n


def _split(data):
    """(UTF-8 text, patches [(char offset in text, bytes)]) of data, or None when too much of it is not UTF-8."""
    try:
        return data.decode("utf-8"), []
    except UnicodeDecodeError:
        pass
    s = data.decode("utf-8", "surrogateescape")
    parts, patches, last, removed, nbad = [], [], 0, 0, 0
    for m in _BAD.finditer(s):
        raw = m.group().encode("utf-8", "surrogateescape")
        nbad += len(raw)
        parts.append(s[last:m.start()])
        patches.append((m.start() - removed, raw))
        removed += m.end() - m.start()
        last = m.end()
    if nbad > MAX_PATCH * len(data):
        return None
    parts.append(s[last:])
    return "".join(parts), patches


def _join(text, patches):
    out, last = [], 0
    for off, raw in patches:
        out.append(text[last:off].encode("utf-8"))
        out.append(raw)
        last = off
    out.append(text[last:].encode("utf-8"))
    return b"".join(out)


def _xz(data):
    return XZ, lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)


def _encode(data, name):
    """(mode, payload) of one frame."""
    sp = _split(data) if data else None
    if sp is None:
        return _xz(data)
    text, patches = sp
    rec = bytearray(_varint(len(patches)))
    prev = 0
    for off, raw in patches:
        rec += _varint(off - prev) + _varint(len(raw)) + raw
        prev = off
    from . import gb_archive
    try:
        payload = bytes(rec) + _model_call(name, lambda c, o: gb_archive.compress_archive(c, [text], **o))
    except ValueError as e:
        if "does not survive tokenization" not in str(e):
            raise
        return _xz(data)
    if len(data) < SMALL:
        x = _xz(data)
        if len(x[1]) < len(payload):
            return x
    return MODEL, payload


def _decode(mode, payload, name):
    if mode == XZ:
        return lzma.decompress(payload)
    if mode != MODEL:
        raise FormatError(f"unknown frame mode {mode}")
    f = io.BytesIO(payload)
    patches, off = [], 0
    for _ in range(_read_varint(f)):
        off += _read_varint(f)
        n = _read_varint(f)
        patches.append((off, f.read(n)))
    from . import gb_archive
    (text,) = _model_call(name, lambda c, o: gb_archive.decompress_archive(c, payload[f.tell():]))
    return _join(text, patches)


def _write_frame(w, data, name):
    mode, payload = _encode(data, name)
    w.write(bytes([mode]) + _varint(len(data)) + struct.pack("<I", zlib.crc32(data)) + _varint(len(payload)))
    w.write(payload)
    return len(data)


def _read_header(f):
    h = f.read(6)
    if len(h) < 6 or h[:4] != MAGIC:
        raise FormatError("not an ilogs archive")
    if h[4] != FORMAT:
        raise FormatError(f"ilogs archive format {h[4]}; this ilogs reads format {FORMAT} (upgrade ilogs)")
    name = f.read(h[5])
    if len(name) < h[5]:
        raise FormatError("truncated ilogs archive")
    return name.decode("ascii")


def _frames(f, skip=False):
    """(mode, raw length, crc32, payload or payload length) per frame."""
    while True:
        m = f.read(1)
        if not m:
            return
        n, crc = _read_varint(f), f.read(4)
        if len(crc) < 4:
            raise FormatError("truncated ilogs archive")
        k = _read_varint(f)
        if skip:
            f.seek(k, 1)
            yield m[0], n, None, k
            continue
        p = f.read(k)
        if len(p) < k:
            raise FormatError("truncated ilogs archive")
        yield m[0], n, struct.unpack("<I", crc)[0], p


def _chunks(r):
    """frames of at most FRAME bytes from a binary reader, each cut after its last newline when it has one."""
    tail = b""
    while True:
        buf = tail + r.read(FRAME - len(tail))
        if len(buf) < FRAME:
            if buf:
                yield buf
            return
        cut = buf.rfind(b"\n") + 1 or FRAME
        yield buf[:cut]
        tail = buf[cut:]


def _decompress_stream(r, w):
    name = _read_header(r)
    for mode, n, crc, payload in _frames(r):
        data = _decode(mode, payload, name)
        if len(data) != n or zlib.crc32(data) != crc:
            raise FormatError("ilogs archive check failed (length or CRC32 of the decoded data)")
        w.write(data)


def _header(name):
    b = name.encode("ascii")
    return MAGIC + bytes([FORMAT, len(b)]) + b


# --------------------------------------------------------------------------- public API
def compress(data, *, coder=DEFAULT_CODER):
    """Compress bytes (or a str, taken as UTF-8) losslessly; returns the archive."""
    data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    w = io.BytesIO()
    w.write(_header(coder))
    for c in _chunks(io.BytesIO(data)):
        _write_frame(w, c, coder)
    if not data:
        _write_frame(w, b"", coder)
    return w.getvalue()


def decompress(blob):
    """The exact bytes compress() was given (checked against the archive's lengths and CRC32s)."""
    w = io.BytesIO()
    _decompress_stream(io.BytesIO(bytes(blob)), w)
    return w.getvalue()


def _replace(tmp, dst, src=None):
    if src is not None:
        st = os.stat(src)
        os.chmod(tmp, st.st_mode & 0o777)
        os.utime(tmp, (st.st_atime, st.st_mtime))
    os.replace(tmp, dst)


def _out(src, dst, force, default):
    dst = Path(dst) if dst is not None else default
    if dst.exists() and not force:
        raise FileExistsError(f"{dst} exists (force=True to overwrite)")
    return dst


def compress_file(src, dst=None, *, coder=DEFAULT_CODER, force=False):
    """Compress a file to dst (default src + ".ilog"), streaming frame by frame; returns dst."""
    src = Path(src)
    dst = _out(src, dst, force, Path(str(src) + SUFFIX))
    tmp = dst.with_name(dst.name + ".part")
    try:
        with open(src, "rb") as r, open(tmp, "wb") as w:
            w.write(_header(coder))
            n = sum(_write_frame(w, c, coder) for c in _chunks(r))
            if not n:
                _write_frame(w, b"", coder)
            w.flush()
            os.fsync(w.fileno())
        _replace(tmp, dst, src)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def decompress_file(src, dst=None, *, force=False):
    """Decompress a file to dst (default: src without ".ilog", or the older ".ilg"); returns dst."""
    src = Path(src)
    if dst is None and src.suffix != SUFFIX and src.suffix not in OLD_SUFFIXES:
        raise ValueError(f"{src} does not end in {SUFFIX}; pass dst")
    dst = _out(src, dst, force, src.with_suffix(""))
    tmp = dst.with_name(dst.name + ".part")
    try:
        with open(src, "rb") as r, open(tmp, "wb") as w:
            _decompress_stream(r, w)
            w.flush()
            os.fsync(w.fileno())
        _replace(tmp, dst, src)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def info(archive):
    """dict(coder, frames, modes, raw_bytes, archive_bytes, ratio) of an archive (bytes or a path); reads headers only."""
    f = io.BytesIO(bytes(archive)) if isinstance(archive, (bytes, bytearray, memoryview)) else open(archive, "rb")
    with f:
        name = _read_header(f)
        fr = list(_frames(f, skip=True))
        size = f.seek(0, 2)
    raw = sum(n for _, n, _, _ in fr)
    return dict(coder=name, frames=len(fr), modes=sorted({("model", "xz")[m] if m < 2 else m for m, _, _, _ in fr}),
                raw_bytes=raw, archive_bytes=size, ratio=round(raw / size, 3) if size else 0.0)
