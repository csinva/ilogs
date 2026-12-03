from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "logpile._native",
            sources=[
                "logpile/native/module.c",
                "logpile/native/cdf.c",
                "logpile/native/range.c",
                "logpile/native/bits.c",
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
