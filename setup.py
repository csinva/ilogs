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
        Extension(  # native zip tokenizer (ilogs/tok_native.py, ILOGS_TOK_NATIVE=1)
            "ilogs._tok",
            sources=["ilogs/native/tok.c"],
            extra_compile_args=["-O3", "-std=c11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"],
            extra_link_args=["-pthread"],
        ),
    ]
)
