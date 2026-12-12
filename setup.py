from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "ilogs._native",
            sources=[
                "ilogs/native/module.c",
                "ilogs/native/cdf.c",
                "ilogs/native/range.c",
                "ilogs/native/bits.c",
                "ilogs/native/draft.c",
                "ilogs/native/dedup.c",
            ],
            extra_compile_args=[
                "-O3",
                "-std=c11",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror=implicit-function-declaration",
            ],
        ),
        Extension(  # zip copy parse with a compact prefetched table (ilogs/native/dedup_fast.c, ILOGS_PARSE_FAST=1; same copies)
            "ilogs._dedupf",
            sources=["ilogs/native/dedup_fast.c"],
            extra_compile_args=["-O3", "-std=gnu11", "-Wall", "-Wextra"],
        ),
        Extension(  # native zip tokenizer (ilogs/tok_native.py, ILOGS_TOK_NATIVE=1)
            "ilogs._tok",
            sources=["ilogs/native/tok.c"],
            extra_compile_args=["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"],
            extra_link_args=["-pthread"],
        ),
    ]
)
