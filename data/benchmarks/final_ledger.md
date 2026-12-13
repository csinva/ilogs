# FINAL v1 look ledger

FINAL v1 is the frozen test set of `data/benchmarks/results/fable_overfit_critique.md` Sec. 3. Its files are listed (sha256,
bytes, type, source) in `data/benchmarks/final_manifest.json`; the texts live under `/data20/chandan.singh/data/final_eval_v1/`
and are not read, sampled, tokenized or profiled by any tuning session. Built once by `data/benchmarks/final_eval_build.py`
(CPU only; no coder was run on it). The only read after the build was the leak audit of
`data/benchmarks/type_panel/leak.py` (fingerprints against the training mixes v2-v6, DEV and the report 01 eval files; only
per-type totals and the list of dropped files are written).

Build history (before any look): the first draw (whole files, 70 files) failed the audit, 50 files over the window rule
(agent sessions copied or near-copied into training sources, synthetic files cut from them, base64 blobs made from DEV
downloads). v1 was rebuilt from 55,339 candidate whole sessions of the 16 v1 sources, each audited on its own (drop if more
than 0.5% of its sampled 32-token windows are in any training document of mixes v2-v6, uncapped, or more than 0.1% in at most 20
training documents, or more than 0.1% shared with DEV or the report 01 eval files); 49,373 sessions passed. The archive in
`gb/` holds every remaining clean session: 594 MB, not 1 GB (the clean pool of the v1 sources is that large). The
file-level audit of the rebuilt set is in `data/benchmarks/results/type_panel/leak.json` (`final`).

Rules (Sec. 3):

- A look is only for a named release candidate with a committed freeze manifest made before the run, paired with the current
  default in the same job (two reps, alternating order), and is scheduled by the coordinator (ilogs main session), not by the
  session that builds or tunes.
- Each look appends one row below: date (ET), commit, versions, who asked, result file. Only per-type and per-archive totals
  are written; no per-file or per-segment output.
- At most five looks for v1. After five looks, or after any look that changed a design choice, v1 is retired to DEV and v2 is
  drawn from the reserve sources (`reserve_sources_v2` in the manifest) and from content dated after the freeze.
- Promotion is decided on DEV; FINAL only confirms (exact everywhere, the per-type guardrail, the transfer rule).

| # | Date (ET) | Commit | Versions (candidate vs default) | Asked by | Result file | Outcome |
|---|---|---|---|---|---|---|
| - | - | - | - | - | - | no looks yet |
