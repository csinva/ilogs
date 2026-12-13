"""The public ilogs API: lossless compression of text and logs with a language model (one NVIDIA GPU).

    import ilogs
    blob = ilogs.compress(b"...")          # bytes or str in, bytes out
    data = ilogs.decompress(blob)          # the original bytes, exactly
    ilogs.compress_file("large_text.txt")  # writes large_text.txt.ilog (streams; any size)
    ilogs.decompress_file("large_text.txt.ilog")  # writes large_text.txt
    ilogs.info("large_text.txt.ilog")      # coder, sizes, ratio, writer environment (reads headers only, no model)
    ilogs.doctor()                         # can this machine run ilogs? (versions, compiler, GPU, weights, self-test)

Format 3 (written since v20.3, 2026-12-13): MAGIC | u8 format (3) | u8 coder id | [u8 len(coder) | coder name, id 255 only] | frame*
  coder id: CODER_IDS below (append-only registry); 0 = no coder (the input is one frame and it is not a model frame, so tiny
  and binary inputs carry no coder name); 255 = an unregistered coder, its name follows
Format 2 (read only): MAGIC | u8 format (2) | u8 len(coder) | coder name (ascii) | frame*
  frame = u8 mode | varint raw bytes | u32 crc32(raw) | varint payload bytes | payload
  mode 0 (model): 8-byte sha256 prefix of the integer weights | 8-byte sha256 prefix of tokenizer.json | varint len, writer
         environment (ascii: ilogs, torch, triton versions, GPU) | varint n | n patches (varint char offset delta, varint
         len, bytes) | ilogs GB archive (ilogs/gb_archive.py) of the frame's text; patches put back byte runs that are not
         UTF-8, so one stray byte does not cost the frame
  mode 1 (xz): the raw bytes, xz-compressed (empty input, mostly binary input, text the tokenizer cannot take, or small
         inputs where xz is smaller); written by format 2 only, still read
  mode 2 (stored): the raw bytes (format 3; when no coder makes them smaller, e.g. inputs of a few bytes)
  mode 3 (lzma2): the raw bytes as a raw LZMA2 stream (format 3; preset 9e, no xz container: the frame's own length and
         CRC32 check it), used where format 2 used mode 1
A frame holds at most FRAME bytes, cut after a newline, so memory stays bounded and a 1 GB log is one frame, the size the
benchmarks measure. decompress checks every frame's length and CRC32, and checks the weight and tokenizer hashes before it
starts the model, so a mismatched install fails at once with a clear message instead of after a long decode.

Safety: a coder is self-tested on first load on each machine setup (a fixed text must give a known archive and decode
back; passes are cached), and compress(verify=True) decodes its own output before returning it (the CLI does so before --rm deletes
an input), so an archive that would not decode is never handed out. Research flags (ILOGS_* environment
variables) can change archive bytes and are refused unless ILOGS_RESEARCH=1.

Input bytes are coded as given (no JSON minification), as in the per-GB benchmarks.

Weights: a coder version needs its tokenizer + config dir, its integer model file and its token-pair dictionary, found in
a model bundle under $ILOGS_HOME when that is set, else at the paths in ilogs/versions.py, else in a bundle under
~/.cache/ilogs. `python -m ilogs.bundle VERSION DEST` writes a bundle; its directory names are part of the archive
fingerprint, so archives come out byte-identical either way.
"""
import hashlib
import io
import json
import lzma
import os
import re
import shutil
import struct
import sys
import threading
import zlib
from pathlib import Path

from . import __version__

MAGIC = b"ILGZ"
FORMAT = 3  # written; READ_FORMATS are read
READ_FORMATS = (2, 3)
# coder ids of format 3 (append-only: an id is never reused or renumbered)
CODER_IDS = {1: "ilogs-gpu-v20.3", 2: "ilogs-gpu-v20.2", 3: "ilogs-gpu-v20.1", 4: "ilogs-gpu-v20", 5: "ilogs-gpu-v20-12-layer",
             6: "ilogs-gpu-v19.10", 7: "ilogs-gpu-v19.9"}
NO_CODER, NAMED = 0, 255
SUFFIX = ".ilog"  # archive extension; ".ilg" (before 2026-12-12) still decompresses to the name without it
OLD_SUFFIXES = (".ilg",)
DEFAULT_CODER = "ilogs-gpu-v20.2"
FRAME = 1 << 30  # max raw bytes per frame
SMALL = 64 << 10  # below this, keep the smaller of the model archive and xz
MAX_PATCH = 0.01  # a frame with more non-UTF-8 bytes than this fraction goes to xz
MIN_FREE_GB = 12  # free GPU memory the coder needs (weights, kernels and a few hundred KV slots)
ALLOWED_ENV = {"ILOGS_HOME", "ILOGS_RESEARCH", "ILOGS_GPU_GB"}  # ILOGS_GPU_GB: cap on this process's KV cache (same bytes)
TESTED = dict(python="3.12", torch="2.15", triton="3.9", transformers="5.27", numba="0.68", gpu="NVIDIA H100 (sm90)")
# known-answer self-test, measured on H100 2026-12-12/13: coder -> (_identity: hash of its weights and its versions.py entry,
# sha256 prefixes of the archives of _selftest_text(), one per archive path: each size tier, then the default path, and for
# coders with a per-archive n-gram mixture choice (nmix_probe) the same paths again with the mixture forced on). An
# entry whose identity no longer matches (a version redefined) is ignored, and the self-test then checks the round trip only.
SELFTEST = {
    "ilogs-gpu-v20.3": ("e14407681ee0c5b8", ("845b6e212061bcf8", "81c456b773ce17f3", "4b850c23c0636e7d",  # probe: mixture off
                                         "f9ffc32a8fc03755", "d3636b4918e37def", "718dcf887c15d217")),  # forced = v20.2
    "ilogs-gpu-v20.2": ("b3546ae8a853aff4", ("f9ffc32a8fc03755", "d3636b4918e37def", "718dcf887c15d217")),  # = v20.1 bytes
    "ilogs-gpu-v20.1": ("db18b75b90ad3a1a", ("f9ffc32a8fc03755", "d3636b4918e37def", "718dcf887c15d217")),
    "ilogs-gpu-v20": ("cd886ed225400700", ("f9ffc32a8fc03755", "718dcf887c15d217")),
    "ilogs-gpu-v20-12-layer": ("cac279743afa19af", ("593148a7eb05b6c7", "37a8350244a26748")),
    "ilogs-gpu-v19.10": ("ecf513a699ac4b83", ("360f0fb2067fa48d", "0b78c4e1c2b4eb60")),
    "ilogs-gpu-v19.9": ("009a005ac70c30b4", ("0b78c4e1c2b4eb60",)),
}
MODEL, XZ, STORED, LZMA2 = 0, 1, 2, 3
_L2 = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


class FormatError(ValueError):
    """Not an ilogs archive, a truncated or corrupted one, or a newer format."""


class CoderMismatch(RuntimeError):
    """The archive's coder weights or tokenizer differ from the ones installed here."""


# --------------------------------------------------------------------------- the coder (one per process, loaded on first use)
_lock = threading.RLock()
_cur = None  # (coder name, EngineCoder, archive options, pid)
_kv_scale = [1.0]  # halved after a CUDA out-of-memory error (KV slots do not change archive bytes)
_orphans = []  # coders inherited through fork: kept alive, since collecting one would run the parent's cleanup


def _home():
    return Path(os.environ.get("ILOGS_HOME", Path.home() / ".cache" / "ilogs"))


def _cache_dir():
    for d in (_home(), Path.home() / ".cache" / "ilogs", Path(os.environ.get("TMPDIR", "/tmp")) / "ilogs"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            pass
    return None


def _cache(name, update=None):
    """read (update=None) or merge-and-write a small JSON cache file; best effort"""
    d = _cache_dir()
    p = d / name if d else None
    try:
        cur = json.loads(p.read_text()) if p and p.exists() else {}
    except (OSError, ValueError):
        cur = {}
    if update is not None and p:
        cur.update(update)
        try:
            tmp = p.with_name(p.name + f".{os.getpid()}")
            tmp.write_text(json.dumps(cur, indent=1))
            os.replace(tmp, p)
        except OSError:
            pass
    return cur


def _sha8(path):
    """8-byte sha256 prefix of a file, cached by (path, size, mtime)"""
    st = os.stat(path)
    key = f"{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"
    hit = _cache("hashes.json").get(key)
    if hit:
        return bytes.fromhex(hit)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    _cache("hashes.json", {key: h.hexdigest()[:16]})
    return h.digest()[:8]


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
        if (m / "config.json").exists() and (m / "tokenizer.json").exists() and i.exists():
            return m, i, p
    raise FileNotFoundError(f"weights of {name} not found: expected a model bundle at {b} (set ILOGS_HOME, or write one "
                            f"with `python -m ilogs.bundle {name} DEST` on a machine that has the weights)")


def _ids(name):
    """(weights sha8, tokenizer sha8) of the installed coder"""
    model, imodel, _ = _paths(name)
    return _sha8(imodel), _sha8(model / "tokenizer.json")


def _identity(name):
    """16 hex digits identifying a coder version: its integer weights and its versions.py entry (paths excluded)"""
    from .versions import VERSIONS
    v = {k: x for k, x in VERSIONS[name].items() if k != "model"}
    v["coder"] = {k: x for k, x in v["coder"].items() if k != "int_model"}
    return hashlib.sha256(_ids(name)[0] + repr(v).encode()).hexdigest()[:16]


def _check_env():
    flags = sorted(k for k in os.environ if k.startswith("ILOGS_") and k not in ALLOWED_ENV)
    if flags and os.environ.get("ILOGS_RESEARCH") != "1":
        raise RuntimeError(f"ilogs: research flags are set ({', '.join(flags)}); they can change archive bytes, so the API "
                           "refuses them (unset them, or set ILOGS_RESEARCH=1 to accept archives other installs may not read)")


def _env_text():
    import torch
    import triton
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"ilogs {__version__}; torch {torch.__version__}; triton {triton.__version__}; {p.name} sm{p.major}{p.minor}"


def _drop():
    global _cur
    if _cur is not None:
        same = _cur[3] == os.getpid()
        _cur = None
        if same:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()


def _selftest_text():
    """a fixed 20 KB mix of log lines, JSON, CJK, emoji and control characters (deterministic, no files)"""
    x, out = 12345, []
    words = "error warn info debug request user session token retry timeout cache disk agent tool call result".split()
    for i in range(240):
        x = (x * 1103515245 + 12345) % 2**31
        w = " ".join(words[(x >> k) % len(words)] for k in range(0, 24, 4))
        out.append(f'2026-12-12T{i % 24:02d}:{x % 60:02d}:{(x >> 6) % 60:02d}Z [{words[x % 4].upper()}] pid={x % 9973} {w}\n')
        if i % 10 == 0:
            out.append(json.dumps({"step": i, "tool": words[x % 16], "args": {"path": f"/tmp/{x:x}", "n": x % 1000}}) + "\n")
        if i % 40 == 0:
            out.append("日志压缩测试 café \U0001f680\U0001f9ea‍ tab\there\r\n")
    return "".join(out)


def _selftest(name, coder, opts):
    from . import gb_archive
    import torch
    key = f"{name}|{_env_text()}|cuda {torch.version.cuda}|{SELFTEST.get(name)}|{_identity(name)}"
    if _cache("selftest.json").get(key) == "ok":
        return
    text = _selftest_text()
    base = {k: v for k, v in opts.items() if k != "size_tiers"}  # each size tier forced (its bytes do not depend on the
    variants = [dict(base, size_tiers=[(1 << 62, t)]) for _, t in sorted(opts.get("size_tiers") or [], key=lambda x: x[0])]
    variants.append(base)  # limit), then the default path that the largest inputs take
    if base.get("nmix_probe"):  # a per-archive mixture choice may drop the n-gram mixture on this text: code every path
        variants += [dict(o, nmix_probe=False) for o in list(variants)]  # again with the mixture forced on
    got = []
    for o in variants:  # each archive path: the small-input tier, and the default path that larger inputs take
        blob = gb_archive.compress_archive(coder, [text], **o)
        (back,) = gb_archive.decompress_archive(coder, blob)
        if back != text:
            got = None
            break
        got.append(hashlib.sha256(blob).hexdigest()[:16])
    entry = SELFTEST.get(name)
    want = entry[1] if entry and entry[0] == _identity(name) else None
    if got is None or (want is not None and tuple(got) != tuple(want)):
        why = "round trip differs" if got is None else f"archives {got} != expected {list(want)}"
        raise RuntimeError(f"ilogs self-test failed for {name} on this machine ({_env_text()}): {why}; archives written "
                           "here may not decode on other machines, so ilogs will not run (please report this setup)")
    _cache("selftest.json", {key: "ok"})


def _coder(name):
    """(coder, archive options) of a coder version; one coder per process (a coder sets process-wide kernel state and holds
    most of the GPU's memory), so loading another version frees the current one."""
    global _cur
    if _cur is not None and _cur[3] != os.getpid():
        _orphans.append(_cur)  # forked child: the parent's CUDA context is unusable here, and the coder must not be
        _cur = None  # collected (its finalizers would stop the parent's workers and free its shared memory)
        raise RuntimeError("ilogs: the coder was loaded before this process forked; CUDA cannot be shared across fork "
                           "(load ilogs in each worker, or use the 'spawn' start method)")
    if _cur is not None and _cur[0] == name:
        return _cur[1], _cur[2]
    _check_env()
    model, imodel, pairs_dir = _paths(name)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("ilogs needs an NVIDIA GPU with CUDA (its integer engine runs Triton kernels); run "
                           "`ilogs --doctor` for details")
    if not _compiler():
        raise RuntimeError("ilogs needs a C compiler at run time (Triton builds its launchers with one): install gcc, "
                           "or set CC")
    _drop()
    if "NUMBA_CACHE_DIR" not in os.environ and not os.access(Path(__file__).parent, os.W_OK) and _cache_dir():
        os.environ["NUMBA_CACHE_DIR"] = str(_cache_dir() / "numba")  # site-packages may be read-only
    from . import pairs
    from .engine_coder import EngineCoder
    from .versions import VERSIONS
    if pairs_dir is not None:
        pairs.PAIRS_DIR = str(pairs_dir)
    v = VERSIONS[name]
    kw = dict(v["coder"], int_model=str(imodel))
    with _gpu_lock():  # processes sharing a GPU load one at a time, so each sees what the others really hold
        free = torch.cuda.mem_get_info()[0] / 2**30  # KV slots are not part of the archive bytes: fit them to this GPU
        if free < MIN_FREE_GB:
            raise RuntimeError(f"ilogs needs about {MIN_FREE_GB} GB of free GPU memory; {free:.1f} GB is free on "
                               f"{torch.cuda.get_device_name()} (pick another GPU with CUDA_VISIBLE_DEVICES)")
        total = torch.cuda.mem_get_info()[1] / 2**30
        share = 0.6 if free > 0.9 * total else 0.4  # another process holds memory on this GPU: leave room for more
        cap = float(os.environ.get("ILOGS_GPU_GB") or kw.get("kv_gb", 40.0))
        kw["kv_gb"] = max(2.0, min(float(kw.get("kv_gb", 40.0)), cap, share * free) * _kv_scale[0])
        coder, opts = EngineCoder(str(model), **kw), dict(v.get("archive", {}))
        _cur = (name, coder, opts, os.getpid())
        try:
            _selftest(name, coder, opts)
        except BaseException:
            _drop()
            raise
    return coder, opts


class _gpu_lock:
    """an exclusive lock file per GPU (by UUID) around model loading; a no-op where locking is unavailable"""

    def __enter__(self):
        self.f = None
        try:
            import fcntl
            import torch
            p = torch.cuda.get_device_properties(torch.cuda.current_device())
            d = _cache_dir()
            if d is not None:
                self.f = open(d / f"gpu-{getattr(p, 'uuid', p.name)}.lock".replace(" ", "_"), "w")
                fcntl.flock(self.f, fcntl.LOCK_EX)
        except (ImportError, OSError):
            self.f = None
        return self

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.close()  # releases the lock


def _model_call(name, fn):
    with _lock:
        for attempt in range(3):
            try:
                coder, opts = _coder(name)  # inside the try: loading and the self-test can run out of GPU memory too
                return fn(coder, opts)
            except ValueError as e:
                if "does not survive tokenization" not in str(e):
                    _drop()
                raise
            except BaseException as e:  # unknown coder state after a failure or an interrupt: reload on next use
                _drop()
                import torch
                if attempt < 2 and isinstance(e, torch.OutOfMemoryError):
                    _kv_scale[0] /= 2  # another process took GPU memory: retry with half the KV cache (same bytes)
                    continue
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
        if shift > 63:
            raise FormatError("corrupted ilogs archive (varint)")


def _read(f, n):
    b = f.read(n)
    if len(b) < n:
        raise FormatError("truncated ilogs archive")
    return b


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
        if not last <= off <= len(text):
            raise FormatError("corrupted ilogs archive (patch offset)")
        out.append(text[last:off].encode("utf-8"))
        out.append(raw)
        last = off
    out.append(text[last:].encode("utf-8"))
    return b"".join(out)


def _xz(data):
    """(mode, payload) of a frame without the model: raw LZMA2 (format 3), or the bytes as they are when that is not smaller"""
    p = lzma.compress(data, format=lzma.FORMAT_RAW, filters=_L2) if data else b""
    return (LZMA2, p) if len(p) < len(data) else (STORED, bytes(data))


def _meta(f):
    """(weights sha8, tokenizer sha8, writer environment) at the start of a model payload"""
    w, t = _read(f, 8), _read(f, 8)
    env = _read(f, _read_varint(f))
    return w, t, env.decode("ascii", "replace")


def _encode(data, name, verify):
    """(mode, payload) of one frame."""
    sp = _split(data) if data else None
    if sp is None:
        return _xz(data)
    text, patches = sp
    rec = bytearray()
    prev = 0
    for off, raw in patches:
        rec += _varint(off - prev) + _varint(len(raw)) + raw
        prev = off
    from . import gb_archive
    try:
        arch = _model_call(name, lambda c, o: gb_archive.compress_archive(c, [text], **o))
    except ValueError as e:
        if "does not survive tokenization" not in str(e):
            raise
        return _xz(data)
    w, t = _ids(name)
    env = _env_text().encode("ascii", "replace")
    payload = w + t + _varint(len(env)) + env + _varint(len(patches)) + bytes(rec) + arch
    if verify and _decode(MODEL, payload, name, len(data)) != data:
        _drop()
        raise RuntimeError("ilogs: the archive did not decode back to the input on this machine (engine fault); nothing "
                           "was written. Run `ilogs --doctor` and please report this setup")
    if len(data) < SMALL:
        x = _xz(data)
        if len(x[1]) < len(payload):
            return x
    return MODEL, payload


def _decode(mode, payload, name, n):
    if mode in (XZ, LZMA2):
        try:  # bounded: a corrupted frame cannot inflate far past its declared length
            d = lzma.LZMADecompressor() if mode == XZ else lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=_L2)
            return d.decompress(payload, max_length=n + 1)
        except lzma.LZMAError as e:
            raise FormatError(f"corrupted ilogs archive (xz frame: {e})") from None
    if mode == STORED:
        return bytes(payload)
    if mode != MODEL:
        raise FormatError(f"unknown frame mode {mode} (a newer ilogs?)")
    f = io.BytesIO(payload)
    w, t, env = _meta(f)
    hw, ht = _ids(name)
    if (w, t) != (hw, ht):
        raise CoderMismatch(f"this archive was written by {name} with weights {w.hex()} / tokenizer {t.hex()} ({env}); "
                            f"the installed {name} has {hw.hex()} / {ht.hex()}, so it cannot decode it")
    patches, off = [], 0
    for _ in range(_read_varint(f)):
        off += _read_varint(f)
        patches.append((off, _read(f, _read_varint(f))))
    from . import gb_archive
    (text,) = _model_call(name, lambda c, o: gb_archive.decompress_archive(c, payload[f.tell():]))
    return _join(text, patches)


def _frame(data, mode, payload):
    return bytes([mode]) + _varint(len(data)) + struct.pack("<I", zlib.crc32(data)) + _varint(len(payload)), payload


def _write_frames(w, chunks, name, verify):
    """header + every frame of chunks ((bytes, last) pairs, at least one); the header waits for the first frame, so a
    one-frame input coded without the model gets coder id 0 (no name). Returns the raw bytes written."""
    total = 0
    for i, (data, last) in enumerate(chunks):
        mode, payload = _encode(data, name, verify)
        if i == 0:
            w.write(_header(None if last and mode != MODEL else name))
        for b in _frame(data, mode, payload):
            w.write(b)
        total += len(data)
    return total


def _read_header(f):
    """the archive's coder name (None: a format-3 archive without model frames)"""
    h = f.read(6)
    if len(h) < 6 or h[:4] != MAGIC:
        raise FormatError("not an ilogs archive")
    if h[4] not in READ_FORMATS:
        raise FormatError(f"ilogs archive format {h[4]}; this ilogs ({__version__}) reads formats {READ_FORMATS}"
                          + (" (upgrade ilogs)" if h[4] > FORMAT else ""))
    k = h[5]
    if h[4] == 3:
        if k == NO_CODER:
            return None
        if k != NAMED:
            if k not in CODER_IDS:
                raise FormatError(f"unknown coder id {k} (a newer ilogs? upgrade ilogs)")
            return CODER_IDS[k]
        k = _read(f, 1)[0]
    try:
        return _read(f, k).decode("ascii")
    except UnicodeDecodeError:
        raise FormatError("corrupted ilogs archive (coder name)") from None


def _frames(f, skip=False):
    """(mode, raw length, crc32, payload) per frame; with skip, payload is the model metadata (or None) and the rest is
    seeked over"""
    while True:
        m = f.read(1)
        if not m:
            return
        n = _read_varint(f)
        if n > FRAME:
            raise FormatError("corrupted ilogs archive (frame length)")
        crc = struct.unpack("<I", _read(f, 4))[0]
        k = _read_varint(f)
        if skip:
            start = f.tell()
            meta = _meta(f) if m[0] == MODEL else None
            f.seek(start + k)
            yield m[0], n, crc, meta
        else:
            yield m[0], n, crc, _read(f, k)


def _fill(r, n):
    """up to n bytes from a reader, reading until n or end of input (raw streams may return short reads)"""
    parts, got = [], 0
    while got < n:
        b = r.read(n - got)
        if not b:
            break
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def _chunks(r):
    """frames of at most FRAME bytes from a binary reader, each cut after its last newline when it has one."""
    for c, _ in _chunks_last(r):
        if c:
            yield c


def _chunks_last(r):
    """(frame, last) pairs: frames of at most FRAME bytes from a binary reader, each cut after its last newline when it has
    one; last is True only where the reader is known to be exhausted (a short final read), else False. An empty input gives
    one empty frame."""
    tail, first = b"", True
    while True:
        buf = tail + _fill(r, FRAME - len(tail))
        if len(buf) < FRAME:
            if buf or first:
                yield buf, True
            return
        first = False
        cut = buf.rfind(b"\n") + 1 or FRAME
        yield buf[:cut], False
        tail = buf[cut:]


def _decompress_stream(r, w):
    name = _read_header(r)
    for mode, n, crc, payload in _frames(r):
        if mode == MODEL and name is None:
            raise FormatError("corrupted ilogs archive (model frame without a coder)")
        data = _decode(mode, payload, name, n)
        if len(data) != n or zlib.crc32(data) != crc:
            raise FormatError("ilogs archive check failed (length or CRC32 of the decoded data)")
        w.write(data)


_IDS = {v: k for k, v in CODER_IDS.items()}


def _header(name):
    """format-3 header of coder name (None: no model frames)"""
    if name is None:
        return MAGIC + bytes([FORMAT, NO_CODER])
    if name in _IDS:
        return MAGIC + bytes([FORMAT, _IDS[name]])
    b = name.encode("ascii")
    return MAGIC + bytes([FORMAT, NAMED, len(b)]) + b



# --------------------------------------------------------------------------- public API
def compress(data, *, coder=DEFAULT_CODER, verify=False):
    """Compress bytes (or a str, taken as UTF-8) losslessly; returns the archive. verify=True decodes each frame before
    returning (it costs a decode), so a faulty engine raises instead of handing out an unreadable archive."""
    data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    w = io.BytesIO()
    _write_frames(w, _chunks_last(io.BytesIO(data)), coder, bool(verify))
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


def compress_file(src, dst=None, *, coder=DEFAULT_CODER, force=False, verify=False):
    """Compress a file to dst (default src + ".ilog"), streaming frame by frame; returns dst. verify as in compress()."""
    src = Path(src)
    dst = _out(src, dst, force, Path(str(src) + SUFFIX))
    tmp = dst.with_name(dst.name + ".part")
    try:
        with open(src, "rb") as r, open(tmp, "wb") as w:
            _write_frames(w, _chunks_last(r), coder, bool(verify))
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
    """dict(coder, frames, modes, raw_bytes, archive_bytes, ratio, weights, tokenizer, written_by) of an archive (bytes
    or a path); reads headers only."""
    f = io.BytesIO(bytes(archive)) if isinstance(archive, (bytes, bytearray, memoryview)) else open(archive, "rb")
    with f:
        name = _read_header(f)
        fr = list(_frames(f, skip=True))
        size = f.seek(0, 2)
    raw = sum(n for _, n, _, _ in fr)
    metas = [m for _, _, _, m in fr if m]
    return dict(coder=name, frames=len(fr), modes=sorted({("model", "xz", "stored", "xz")[m] if m < 4 else m for m, _, _, _ in fr}),
                raw_bytes=raw, archive_bytes=size, ratio=round(raw / size, 3) if size else 0.0,
                weights=sorted({m[0].hex() for m in metas}), tokenizer=sorted({m[1].hex() for m in metas}),
                written_by=sorted({m[2] for m in metas}))


def _compiler():
    cc = os.environ.get("CC")
    return shutil.which(cc) if cc else (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"))


def doctor(coder=DEFAULT_CODER, selftest=True):
    """[(check, ok, detail)]: whether this machine can run ilogs (versions against the tested set, C compiler, native
    extensions, research flags, weights, GPU and free memory, and the coder self-test)."""
    out = []

    def add(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"{type(e).__name__}: {e}"
        out.append((name, ok, detail))
        return ok

    add("python", lambda: (sys.version_info >= (3, 11), f"{sys.version.split()[0]} (tested {TESTED['python']})"))

    def ver(mod):
        def f():
            m = __import__(mod)
            return True, f"{m.__version__} (tested {TESTED[mod]})"
        return f
    for mod in ("torch", "triton", "transformers", "numba"):
        add(mod, ver(mod))
    add("C compiler", lambda: (bool(_compiler()), _compiler() or "none found (Triton needs one at run time; set CC)"))

    def native():
        import importlib
        bad = []
        for m in ("_native", "_tok", "_dedupf"):
            try:
                importlib.import_module(f"ilogs.{m}")
            except ImportError as e:
                bad.append(f"{m}: {e}")
        return not bad, "ok" if not bad else "; ".join(bad)
    add("native extensions", native)

    def flags():
        set_ = sorted(k for k in os.environ if k.startswith("ILOGS_") and k not in ALLOWED_ENV)
        _check_env()
        return True, "none set" if not set_ else f"{', '.join(set_)} (accepted: ILOGS_RESEARCH=1)"
    add("research flags", flags)
    add("weights", lambda: (True, " | ".join(str(p) for p in _paths(coder) if p)))

    def gpu():
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA GPU"
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        free = torch.cuda.mem_get_info()[0] / 2**30
        note = "" if (p.major, p.minor) == (9, 0) else "; untested GPU type, the self-test checks it"
        return (free >= MIN_FREE_GB and p.major >= 8,
                f"{p.name} sm{p.major}{p.minor}, {free:.0f} GB free (needs {MIN_FREE_GB}){note}")
    add("GPU", gpu)
    if selftest and all(o for _, o, _ in out):
        def st():
            with _lock:
                _coder(coder)  # loads and self-tests (cached per machine setup)
            return True, f"passed ({_env_text()})"
        add("self-test", st)
    return out
