"""Build ilogs/cpu/invariant/kernels.c into _kernels.so (gcc, AVX-512, OpenMP) when missing or stale.

The library links libgomp by soname, so inside a process that already imported torch it shares torch's OpenMP
runtime and follows torch.set_num_threads."""
import ctypes
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "kernels.c"


def _lib():
    """_kernels.so next to the source, or under the ilogs cache when the package directory is read-only (site-packages)"""
    if os.access(HERE, os.W_OK):
        return HERE / "_kernels.so"
    d = Path(os.environ.get("ILOGS_HOME", Path.home() / ".cache" / "ilogs")) / "invariant"
    d.mkdir(parents=True, exist_ok=True)
    return d / "_kernels.so"


LIB = _lib()
FLAGS = ["-O3", "-std=gnu11", "-fPIC", "-shared", "-fopenmp", "-mavx512f", "-mavx512dq", "-mavx512vl", "-mavx512bw",
         "-mfma", "-fno-fast-math", "-ffp-contract=off", "-Wall"]


def build(force=False):
    if force or not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        tmp = LIB.with_suffix(f".so.{os.getpid()}.tmp")
        subprocess.run(["gcc", *FLAGS, str(SRC), "-o", str(tmp), "-lm"], check=True)
        tmp.replace(LIB)
    return LIB


def load():
    import torch  # noqa: F401  (load torch's libgomp first so the kernels share its OpenMP runtime)
    return ctypes.CDLL(str(build()))


if __name__ == "__main__":
    print(build(force=True))
