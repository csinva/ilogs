# Exact symmetry rewrite of a QAT checkpoint (weights file only, predictions bit-identical)

Run from this directory, CPU only. Python: /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python.

1. `python rewrite.py [checkpoint.tch] [outdir]` (default: runs/qat/q02_e16_lrh/model.tch, ./out; about 4 min)
   - CPU port of upstream `pysrc/export_weights.py` (checked bit-identical against models/6m-q4-fp32.tfwc2).
   - `out/base.tfwc2`: baseline, upstream FX2TFWC2 coder. `out/c1.tfwc2`: hidden units sorted, upstream coder.
     `out/c2.tfwc2`: same tensors, extended coder (`wc3.py`). `out/base.bin`, `out/perm.bin`: uncompressed references.
   - Sorted groups: 12 MLPs (768 units) and 18 KDA gate low-rank pairs (64 units). Unit = up row + row scale + down column.
     Key: up-row bf16 scale bits, ties by the up-row codes lexicographically. `SYM_GROUPS=mlp` env restricts to the MLPs.
   - Checks: every file decodes to the expected tensors; un-permuting the decoded c2 file equals the original export.
2. `cd cpp_infer && make` builds, with the transformer flags of the cmix build and toolchain clang++-17:
   `bin/dump_probs_orig` (upstream decoder, `src/weights_io_compressed.orig.cpp`), `bin/dump_probs_new` (patched
   `src/weights_io_compressed.cpp`: ENC_BF16_DELTA = 6, ENC_INT4_TIED = 7), `bin/test_weights_compressed_new`.
   `diff src/weights_io_compressed.orig.cpp src/weights_io_compressed.cpp` is the whole C++ change. Everything else in
   `cpp_infer/src` is an unmodified copy of /data20/chandan.singh/hutter/build/fx2-cmix-T/cpp_infer/src, plus `opt/dump_probs.cpp`.
3. `cpp_infer/bin/test_weights_compressed_new out/perm.bin out/c2.tfwc2` (C++ decoder vs uncompressed reference).
4. `./run_infer.sh` streams the 737,247 tokens of /data20/chandan.singh/hutter/cpp_check/data-5_k256 through
   TransformerOpt for each (decoder, weights) pair and hashes all probabilities and logits; result in `out/infer_result.txt`.
5. `python fold_estimate.py`: saving of the excluded, not exact scale folds (emulated coder).
6. Decoder code growth: `upx-ucl -9` (as build_and_construct_comp.sh) on bin/dump_probs_orig vs bin/dump_probs_new.

Outputs of the run in report 01 (q02_e16_lrh): /data20/chandan.singh/hutter/rewrite/ (base/c1/c2 .tfwc2, infer_result.txt).
