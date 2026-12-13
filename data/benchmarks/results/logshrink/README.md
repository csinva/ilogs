# LogShrink (Li et al., ICSE '24, arXiv 2309.09479)

Code: github.com/IntelligentDDS/LogShrink @ 59ce494 (2023-11-14). Licence: MIT.

Commands (README demo, the recommended setting), from a fresh copy per input:
```
python3 run.py -I in/ -ds input -E E -C -K lzma -V -P -wh 50 -th 10 -NC 16 -S -outdir out -TN 8 -L <header length>
7za a tpl.7z python_compression/template/input/* -m0=LZMA            # templates needed by the decoder: packed and counted
--- unzip (python_compression/decompression)
7za x tpl.7z ; python3 decompress_run.py -E E -K lzma -I out/input/ -T ../template/ -O restore
```
Header length: LogShrink's own table (exp_shell_scripts/run_logshrink.py) for Loghub, run.py's default 5 otherwise.
Patch (data/benchmarks/logcomp/logshrink_restore_empty.patch, 2 lines): restore.py read an empty load_failed / match_failed
file as one empty line and failed its own line-count assertion on every input; with the patch Apache decodes byte for byte.
README's `-T ./templates` is dropped (argparse reads it as -TN; the template path is fixed in run.py). Parser built with its makefile.
PairLogs: training.py's sampler needs at least 1,000 lines (sessions have 54 to 980) and run.py has no option to skip it, so
LogShrink does not run there (status.json).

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
