from setuptools import Extension, setup
from setuptools.command.build_py import build_py

# The wheel leaves out research code that stays in the repo: finetuning (except the modules the engine and pairs.py import),
# report generators, old engine experiments and speculation studies. It ships the GPU engine and the CPU
# arithmetic coder (ilogs.ArithmeticCoder: ilogs/codec.py and its modules, ilogs/invariant). A denylist,
# so modules the runtime path adds later are shipped by default.
SKIP_PACKAGES = ("ilogs.finetune.spec", "ilogs.native")
KEEP_FINETUNE = ("__init__", "intv2_ref", "intv3_ref", "pairs")
KEEP_SPECX = ("__init__", "cpu_draft")
SKIP = set("""
float_coding_demo engine_gkv engine_stride gb_multi vocab_prune
""".split())


def _skip(pkg, mod):
    if pkg.startswith(SKIP_PACKAGES):
        return True
    if pkg == "ilogs.finetune":
        return mod not in KEEP_FINETUNE
    if pkg == "ilogs.specx":
        return mod not in KEEP_SPECX
    return pkg == "ilogs" and (mod in SKIP or mod.startswith("report_"))


RELEASED = {"ilogs-gpu-v21.1": "ilogs-lm", "ilogs-gpu-v21-long-window": "ilogs-lm-long"}  # = ilogs.api.CODER_IDS


def released_versions(src="ilogs/versions.py"):
    """the wheel's ilogs/versions.py: the released coders' entries only (the research registry stays in the repo), with
    their weight paths cut to the directory names the archive fingerprint uses (the API finds the weights on the Hub)"""
    import runpy
    from pathlib import Path
    allv = runpy.run_path(src)["VERSIONS"]
    out = {}
    for name, hub_dir in RELEASED.items():
        v = dict(allv[name])
        assert Path(v["coder"]["int_model"]).parent.name == hub_dir, name
        v["model"] = Path(v["model"]).name
        v["coder"] = dict(v["coder"], int_model=f"{hub_dir}/{Path(v['coder']['int_model']).name}")
        out[name] = v
    return ('"""The released ilogs coders (generated from the repo\'s ilogs/versions.py by setup.py; weights: api.HUB)."""\n'
            f"VERSIONS = {out!r}\n")


class RuntimeOnly(build_py):
    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir) if not _skip(m[0], m[1])]

    def build_module(self, module, module_file, package):
        out = super().build_module(module, module_file, package)
        if package in ("ilogs", ["ilogs"]) and module == "versions":
            from pathlib import Path
            Path(self.get_module_outfile(self.build_lib, ["ilogs"], "versions")).write_text(released_versions(module_file))
        return out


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
