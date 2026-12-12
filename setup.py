from setuptools import Extension, setup
from setuptools.command.build_py import build_py

# The wheel leaves out research code that stays in the repo: finetuning (except the two integer-model reference modules the
# engine imports), report generators, the CPU arithmetic coder, old engine experiments and speculation studies. A denylist,
# so modules the runtime path adds later are shipped by default.
SKIP_PACKAGES = ("ilogs.finetune.spec", "ilogs.invariant", "ilogs.native")
KEEP_FINETUNE = ("__init__", "intv2_ref", "intv3_ref")
KEEP_SPECX = ("__init__", "cpu_draft")
SKIP = set("""
codec _batch _cache _experts _inference parallel prefill probability induction_lookup float_coding_demo minify
engine_gkv engine_stride gb_multi vocab_prune
""".split())


def _skip(pkg, mod):
    if pkg.startswith(SKIP_PACKAGES):
        return True
    if pkg == "ilogs.finetune":
        return mod not in KEEP_FINETUNE
    if pkg == "ilogs.specx":
        return mod not in KEEP_SPECX
    return pkg == "ilogs" and (mod in SKIP or mod.startswith("report_"))


class RuntimeOnly(build_py):
    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir) if not _skip(m[0], m[1])]


C11 = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"]
setup(
    cmdclass={"build_py": RuntimeOnly},
    ext_modules=[
        Extension("ilogs._native",  # range coder, CDF, bits, CPU drafts, copy parse
                  sources=[f"ilogs/native/{f}.c" for f in ("module", "cdf", "range", "bits", "draft", "dedup")],
                  extra_compile_args=C11 + ["-fno-fast-math", "-ffp-contract=off"]),
        Extension("ilogs._dedupf", sources=["ilogs/native/dedup_fast.c"],  # zip copy parse, prefetched table
                  extra_compile_args=["-O3", "-std=gnu11", "-Wall", "-Wextra"]),
        Extension("ilogs._tok", sources=["ilogs/native/tok.c"],  # zip tokenizer
                  extra_compile_args=C11, extra_link_args=["-pthread"]),
    ],
)
