# LogReducer (Wei et al., USENIX FAST '21, "On the Feasibility of Parser-based Log Compression in Large-Scale Cloud Systems")

Code: github.com/THUBear-wjy/LogReducer @ 4000541 (2021-11-11). Licence: Apache-2.0.

Commands (README), run from a fresh copy of the repository per input:
```
python3 training.py -I in/input.log -T tpl/ -L <header length>        # templates and head format from a 0.1% sample
python3 LogReducer.py -I in/input.log -T tpl/ -O out/                 # defaults -TL 0 -P L -D D -E Z -TN 4 -B 100000, 7za -m0=LZMA
7za a tpl.7z tpl/* -m0=LZMA                                           # templates are needed to decode: packed and counted
--- unzip
7za x tpl.7z -otpl ; python3 LogRestore.py -I out/ -T tpl/ -O back/input.log
```
Header length (tokens before the message): LogShrink's per-system table for LogReducer (exp_shell_scripts/run_logreducer.py)
for Loghub; training.py's default 4 for enwik8 / PairLogs. PairLogs sessions have 54 to 980 lines, fewer than the sampler's
minimum (50 runs of 20 lines), so there the whole input is the training sample (`training.py -m Sam`, its own option).
Size = out/*.7z + tpl.7z. Built with its makefile (g++ 11, no -O flags, as shipped).

Driver: `data/benchmarks/logcomp_bench.py` (repo commit in each result file's `commit`); tool builds: `data/benchmarks/logcomp/setup.sh`
(clones under `/data20/chandan.singh/tools/<tool>/src`, Python 3.10 venv `/data20/chandan.singh/venvs/logcomp`, 7-Zip 24.09 built from source).
Slurm: `reports/slurm_scripts/il01_logcomp.sh` (CPU only, 8 cores, P4).

Sets: `enwik8` and `pairlogs` are Table 1's 1 MB files (`long_bench.inputs(part, "1m")`: 8 enwik8 slices, 6 PairLogsLong sessions);
`loghub` is t1_loghub (14 Loghub 2.0 systems, 384 KiB each, `/data20/chandan.singh/data/loghub/t1`).
Schema: as `results/cmix|nncp|ts_zip/<set>.json` (`data/benchmarks/bellard_bench.py`, itself modelled on `results/nacrith/enwik8.json`):
per-file `bytes, size, ratio, zip_s, unzip_s, roundtrip`, plus `size_archive` / `ratio_archive` (without side files),
`roundtrip_nows` (equal after deleting all whitespace) and `lines_equal` when not exact; top level `ratio_gm`, `ratio_pooled`,
`zip_s_per_MB`, `unzip_s_per_MB`, `zip_s_per_GB`, `unzip_s_per_GB`, `*_startup_s` (one stream: start-up + per byte x 1e9,
from a line through two sizes of each input, `fit_doc`: the main inputs and `<set>_rate.json`, which holds 4 MiB of each
Loghub system's rate text, or the first half of each enwik8 / PairLogs input), `roundtrip`, `cpu_s`. Inputs run one at a time
in the same job as their rate inputs; times are wall clock of the tool's own commands (process start included).
Status of each set: `status.json`.
