"""The ilogs command line (zstd-style: inputs are kept unless --rm).

    ilogs large_text.txt        # writes large_text.txt.ilog
    ilogs -d large_text.txt.ilog  # writes large_text.txt
    ilogs -c large_text.txt > a.ilog  # to stdout ("-" or a pipe: stdin)
    ilogs -l large_text.txt.ilog  # coder, sizes and ratio, without loading a model
    ilogs -t large_text.txt.ilog  # decompress and check, write nothing
    ilogs --doctor              # can this machine run ilogs?
"""
import argparse
import os
import sys
import time
from pathlib import Path

from . import __version__, api


def _one(a, f):
    t = time.time()
    if a.list:
        i = api.info(sys.stdin.buffer.read() if f == "-" else f)
        print(f"{f}\t{i['coder']}\t{i['raw_bytes']:,} -> {i['archive_bytes']:,} bytes\tratio {i['ratio']}"
              + (f"\t{'; '.join(i['written_by'])}" if a.verbose and i["written_by"] else ""))
        return
    if a.test:
        api.decompress(sys.stdin.buffer.read() if f == "-" else Path(f).read_bytes())
        print(f"{f}: OK", file=sys.stderr)
        return
    if f == "-" or a.stdout:
        src = sys.stdin.buffer.read() if f == "-" else Path(f).read_bytes()
        out = api.decompress(src) if a.decompress else api.compress(src, coder=a.coder, verify=a.verify)
        sys.stdout.buffer.write(out)
        n_in, n_out = len(src), len(out)
    else:
        fn = api.decompress_file if a.decompress else api.compress_file
        kw = {} if a.decompress else {"coder": a.coder, "verify": a.verify or a.rm or None}
        dst = fn(f, a.output, force=a.force, **kw)
        n_in, n_out = os.path.getsize(f), os.path.getsize(dst)
        if a.rm:
            os.remove(f)
    if a.verbose:
        raw, packed = (n_out, n_in) if a.decompress else (n_in, n_out)
        print(f"{f}: ratio {raw / max(1, packed):.2f}, {time.time() - t:.1f} s", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ilogs", description="Lossless text and log compression with a language model "
                                "(needs an NVIDIA GPU). Writes FILE.ilog next to each FILE and keeps FILE.")
    p.add_argument("files", nargs="*", help='input files ("-" or none: stdin)')
    p.add_argument("-d", "--decompress", action="store_true", help="decompress")
    p.add_argument("-c", "--stdout", action="store_true", help="write to stdout")
    p.add_argument("-o", "--output", help="output file (one input)")
    p.add_argument("-f", "--force", action="store_true", help="overwrite outputs")
    p.add_argument("--rm", action="store_true", help="remove each input after a successful, verified write")
    p.add_argument("--verify", action="store_true", default=None,
                   help="decode each archive before writing it (default: inputs up to 16 MB, and always with --rm)")
    p.add_argument("--doctor", action="store_true", help="check whether this machine can run ilogs, then exit")
    p.add_argument("-l", "--list", action="store_true", help="show the coder, sizes and ratio of archives")
    p.add_argument("-t", "--test", action="store_true", help="decompress and check archives, write nothing")
    p.add_argument("-v", "--verbose", action="store_true", help="print ratio and time per file")
    p.add_argument("--coder", default=api.DEFAULT_CODER, help=f"coder version (default {api.DEFAULT_CODER})")
    p.add_argument("-V", "--version", action="version", version=f"ilogs {__version__}")
    a = p.parse_args(argv)
    if a.doctor:
        res = api.doctor(coder=a.coder)
        for name, ok, detail in res:
            print(f"{'ok ' if ok else 'FAIL'}  {name:18s} {detail}")
        return 0 if all(ok for _, ok, _ in res) else 1
    files = a.files or ["-"]
    if files == ["-"] and sys.stdin.isatty():
        p.error("no input (give files, or pipe data to stdin)")
    if a.output and len(files) != 1:
        p.error("-o takes one input")
    if not (a.stdout or a.list or a.test) and "-" in files:
        a.stdout = True
    if a.stdout and not (a.decompress or a.list or a.test) and sys.stdout.isatty():
        p.error("refusing to write an archive to a terminal (redirect stdout)")
    rc = 0
    for f in files:
        try:
            _one(a, f)
        except (OSError, ValueError, RuntimeError) as e:
            print(f"ilogs: {f}: {e}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
