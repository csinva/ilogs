"""Build logpile/invariant/kernels.c into _kernels.so (gcc, AVX-512, OpenMP) when missing or stale.

The library links libgomp by soname, so inside a process that already imported torch it shares torch's OpenMP
runtime and follows torch.set_num_threads."""
import ctypes
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, LIB = HERE / "kernels.c", HERE / "_kernels.so"
FLAGS = ["-O3", "-std=gnu11", "-fPIC", "-shared", "-fopenmp", "-mavx512f", "-mavx512dq", "-mavx512vl", "-mavx512bw",
         "-mfma", "-fno-fast-math", "-ffp-contract=off", "-Wall"]


def build(force=False):
    if force or not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        tmp = LIB.with_suffix(".so.tmp")
        subprocess.run(["gcc", *FLAGS, str(SRC), "-o", str(tmp), "-lm"], check=True)
        tmp.replace(LIB)
    return LIB


def load():
    import torch  # noqa: F401  (load torch's libgomp first so the kernels share its OpenMP runtime)
    return ctypes.CDLL(str(build()))


if __name__ == "__main__":
    print(build(force=True))
