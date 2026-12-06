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
    ]
)
