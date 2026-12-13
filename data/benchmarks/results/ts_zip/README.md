# ts_zip baseline

- Code: ts_zip 2024-03-02 (https://bellard.org/ts_zip/, ts_zip-2024-03-02.tar.gz): binary only, RWKV 169M v4 with 8-bit weights (rwkv_169M_q8.bin), bf16 evaluation. The readme grants MIT-style permission to use and redistribute.
- GPU: `ts_zip --cuda c` does not compress on our H100s (driver 580): every block is stored raw (ratio 1.00). compute-sanitizer finds out-of-bounds shared-memory reads in LibNC's `cu_reduce_sum_i32`. Details and the workarounds tried are in `status.json`; the GPU smoke test (job 2679421) is summarized there.
- CPU (the measured numbers): `ts_zip -q -T 16 c <in> <out>` / `ts_zip -q -T 16 d <out> <back>` on the first 100,000 bytes (cut at a line end) of every input, 4 processes at once in a 64-core CPU-only job (Xeon Platinum 8468V). About 0.5 KB/s per process, so full 1 MB inputs were not run.
- Runner: `TSZ_THREADS=16 data/benchmarks/bellard_bench.py --tool ts_zip_cpu --set <set> --workers 4 --max-bytes 100000 --tag cpu100k` via `reports/slurm_scripts/il01_bellard.sh`.
- Timing: wall clock of each process; per GB = load + per-byte time x 1e9 / 4 processes. This extrapolates from 100 KB slices, and the ratio is measured on 100 KB slices (lower than on 1 MB inputs).
- Exactness claim (Bellard): results do not depend on the GPU or CPU model or on the thread count, so archives decode on other hardware. `<set>_cpu100k_xdec.json` (if present): archives decoded on another node with a different thread count.
