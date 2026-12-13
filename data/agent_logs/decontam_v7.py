"""Decontamination filters for a future mix v7 (2026-12-13, il02-gen; approved by ilogs-main after the uncapped DEV-panel leak
audit, data/benchmarks/results/gen_panel/leak_audit_full.json). DRY RUN: writes counts, the would-be exclude lists and cut
spans; nothing reads them yet (prepare_zip is unchanged, so the v4 / v5 / v6 outputs stay byte-identical; this module is
separate from agent_train_xfilter.py on purpose).

Windows: ALL 32-token windows (the eval_overlap.fingerprints hash without its 1/16 sampling) of the minified training text
(tokens/qwen3_min or qwen3_min_tokonly, every document of the source, both splits).
Filters
  loghub    source hcompany_cu (agent traces that open Loghub files). Target: every Loghub file held
            (/data20/chandan.singh/data/loghub/raw/*.txt, the 8 MB prefixes, and raw_gb/*.txt, the GB-archive inputs), raw text
            and minify_exact text. Rule: drop a document that shares ANY window with the target.
  ra        sources posttrainbench, swe_chat, naturebench (agent sessions in the same harnesses as ResearchArena). Target: every
            document of the tokenizer-only source researcharena (all splits) and the blind cohort files
            (/data20/chandan.singh/data/blind_ra, minify_exact). Rules reported side by side:
              drop_any   drop a document with any shared window
              drop_rare  drop a document with a shared window that is rare in the target (in <= BOILER = 20 researcharena
                         documents; common windows are harness boilerplate: system prompts, tool schemas)
              cut_any / cut_rare   keep the document, cut every matched window plus MARGIN tokens on each side
Residual check: the leak audit's own measure (1/16-sampled panel windows of the matching DEV domain: loghub for hcompany_cu,
ra_blind for the ra sources) on what each option keeps (kept documents; for cut options, windows wholly inside kept spans).
Commands
  targets                 -> OUTD/loghub_full.npy, OUTD/ra_full.npy + ra_df.npy (sorted unique hashes, researcharena doc counts)
  scan                    -> data/benchmarks/results/gen_panel/decontam_v7_dryrun.json (+ .md table), OUTD/<rule>_exclude.json
Run: reports/slurm_scripts/il02_gen_decontam.sbatch (CPU, one node at most)
"""
import argparse, glob, hashlib, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p and str(Path(p).resolve()) != _HERE]  # the script dir's profile.py shadows the stdlib one
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ilogs.finetune import data as D  # noqa: E402
sys.path.append(_HERE)
import eval_overlap as E  # noqa: E402

TOK = Path("/data20/chandan.singh/data/agent_logs/tokens")
OUTD = Path("/data20/chandan.singh/data/agent_logs/decontam_v7")
RES = REPO / "data/benchmarks/results/gen_panel"
PANEL = Path("/data20/chandan.singh/results/gen_panel/leak_full/panel_fps.npz")
LOGHUB = Path("/data20/chandan.singh/data/loghub")
BLIND = Path("/data20/chandan.singh/data/blind_ra")
SOURCES = {"hcompany_cu": "loghub", "posttrainbench": "ra", "swe_chat": "ra", "naturebench": "ra"}
BOILER, MARGIN, N = 20, 64, 32


def full_hashes(t):
    """eval_overlap.fingerprints' window hash for every window (no sampling): (hashes uint64 [n - 31])."""
    n = len(t) - N + 1
    if n <= 0:
        return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64)
    h = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            h += t[j:j + n] * E.K[j]
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def root_of(s):
    return next(TOK / r for r in ("qwen3_min", "qwen3_min_tokonly") if (TOK / r / s).is_dir())


def _text_hashes(job):
    """unique full window hashes of bytes [a, b) of a file (b = None: to the end), raw and minify_exact text."""
    import general2 as G
    from ilogs.finetune.prepare import pieces
    from ilogs.minify import minify_exact
    path, a, b = job
    with open(path, "rb") as f:
        f.seek(a); raw = f.read() if b is None else f.read(b - a)
    tok = G.tokenizer()
    out = []
    for txt in {raw.decode("utf-8", "replace"), minify_exact(raw)[0].decode("utf-8", "replace")}:
        for p in pieces(txt):
            out.append(np.unique(full_hashes(np.asarray(tok(p, add_special_tokens=False)["input_ids"], np.uint32))))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.uint64)


def chunks(path, size=8 << 20):
    """(path, a, b) newline-aligned byte ranges of about size bytes."""
    n = Path(path).stat().st_size
    out, a = [], 0
    with open(path, "rb") as f:
        while a < n:
            b = min(n, a + size)
            if b < n:
                f.seek(b); line = f.readline(); b += len(line)
            out.append((path, a, b)); a = b
    return out


def _shard_doc_hashes(base):
    """concatenated per-document unique full hashes of one token shard (each document counted once per hash)."""
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    return np.concatenate([np.unique(full_hashes(t[o:o + n])) for o, n in zip(d["offset"], d["ntok"])] or [np.zeros(0, np.uint64)])


def cmd_targets(a):
    OUTD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = sorted(glob.glob(str(LOGHUB / "raw" / "*.txt"))) + sorted(glob.glob(str(LOGHUB / "raw_gb" / "*.txt")))
    with Pool(a.procs) as p:
        lh = np.unique(np.concatenate(p.map(_text_hashes, [c for f in files for c in chunks(f)], chunksize=1)))
    np.save(OUTD / "loghub_full.npy", lh)
    print(f"loghub: {len(files)} files, {len(lh):,} unique windows ({time.time() - t0:.0f} s)", flush=True)
    bases = [f[:-len(".docs.npy")] for f in sorted(glob.glob(str(root_of("researcharena") / "researcharena" / "part-*.docs.npy")))]
    blind = sorted(glob.glob(str(BLIND / "*" / "*.json")))
    with Pool(a.procs) as p:
        parts = p.map(_shard_doc_hashes, bases, chunksize=1) + p.map(_text_hashes, [(f, 0, None) for f in blind], chunksize=1)  # a blind file = one document
    h, df = np.unique(np.concatenate(parts), return_counts=True)
    np.save(OUTD / "ra_full.npy", h); np.save(OUTD / "ra_df.npy", np.minimum(df, 65535).astype(np.uint16))
    meta = dict(loghub_files=[dict(file=f, sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()) for f in files],
                loghub_windows=int(len(lh)), ra_shards=len(bases), blind_files=len(blind), ra_windows=int(len(h)),
                ra_rare_windows=int((df <= BOILER).sum()), seconds=round(time.time() - t0))
    (OUTD / "targets_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({k: v for k, v in meta.items() if k != "loghub_files"}, flush=True)


_T = {}


def _target(kind):
    if kind not in _T:
        if kind == "loghub":
            _T[kind] = (np.load(OUTD / "loghub_full.npy", mmap_mode="r"), None)
        else:
            _T[kind] = (np.load(OUTD / "ra_full.npy", mmap_mode="r"), np.load(OUTD / "ra_df.npy", mmap_mode="r"))
        z = np.load(PANEL)
        dom = "loghub" if kind == "loghub" else "ra_blind"
        _T[kind + "_panel"] = np.unique(np.concatenate([z[f"h{i}"] for i, k in enumerate(z["keys"]) if str(k).startswith(dom + "/")]))
    return _T[kind]


def member(arr, h):
    i = np.minimum(np.searchsorted(arr, h), len(arr) - 1)
    return np.asarray(arr[i]) == h, i


def cut_kept(n, pos):
    """bool [n] tokens kept after cutting each matched window start in pos (window + MARGIN each side)."""
    keep = np.ones(n, bool)
    if len(pos):
        delta = np.zeros(n + 1, np.int64)
        np.add.at(delta, np.maximum(pos - MARGIN, 0), 1)
        np.add.at(delta, np.minimum(pos + N + MARGIN, n), -1)
        keep = np.cumsum(delta[:n]) == 0
    return keep


def _scan_shard(args):
    src, kind, base = args
    tgt, df = _target(kind)
    panel = _T[kind + "_panel"]
    d = np.load(base + ".docs.npy")
    t = np.memmap(base + ".bin", dtype=np.uint32, mode="r")
    rows = []
    for k, (o, n) in enumerate(zip(d["offset"], d["ntok"])):
        x = np.asarray(t[o:o + n])
        h = full_hashes(x)
        m, i = member(tgt, h)
        pos_any = np.nonzero(m)[0]
        pos_rare = pos_any[np.asarray(df[i[pos_any]]) <= BOILER] if df is not None else pos_any
        pp, ph = E.fingerprints(x)  # the audit's sampled windows matching the DEV panel domain
        pm = member(panel, ph)[0]
        ppos = pp[pm]
        r = dict(sha1=int(d["sha1"][k]), split=int(d["split"][k]), ntok=int(n), any=int(len(pos_any)), rare=int(len(pos_rare)), panel=int(len(ppos)))
        for nm, pos in (("any", pos_any), ("rare", pos_rare)):
            keep = cut_kept(int(n), pos)
            r[f"cut_{nm}_removed"] = int((~keep).sum())
            if len(ppos):  # panel windows wholly inside kept tokens
                cs = np.concatenate([[0], np.cumsum(~keep)])
                r[f"cut_{nm}_panel_left"] = int(((cs[np.minimum(ppos + N, n)] - cs[ppos]) == 0).sum())
            else:
                r[f"cut_{nm}_panel_left"] = 0
        rows.append(r)
    return src, rows


def cmd_scan(a):
    t0 = time.time()
    jobs = [(s, kind, f[:-len(".docs.npy")]) for s, kind in SOURCES.items() for f in sorted(glob.glob(str(root_of(s) / s / "part-*.docs.npy")))]
    jobs.sort(key=lambda j: -Path(j[2] + ".bin").stat().st_size)
    per = {s: [] for s in SOURCES}
    with Pool(a.procs) as p:
        for s, rows in p.imap_unordered(_scan_shard, jobs, chunksize=1):
            per[s] += rows
    out = dict(label="dry run for mix v7 (nothing reads these lists yet)", window="all 32-token windows (eval_overlap hash, no sampling)",
               boiler=BOILER, margin=MARGIN, residual="1/16-sampled DEV panel windows (loghub domain for hcompany_cu, ra_blind for the ra sources)",
               sources={})
    md = ["| source | target | option | docs removed | tokens removed | share of tokens | panel windows before | after |", "|---|---|---|---|---|---|---|---|"]
    for s, rows in per.items():
        kind = SOURCES[s]
        T = sum(r["ntok"] for r in rows); P = sum(r["panel"] for r in rows)
        opts = {}
        rules = [("drop_any", "any")] + ([("drop_rare", "rare")] if kind == "ra" else [])
        for nm, key in rules:
            drop = [r for r in rows if r[key] > 0]
            opts[nm] = dict(docs_removed=len(drop), docs_share=round(len(drop) / len(rows), 5), tokens_removed=sum(r["ntok"] for r in drop),
                            tokens_share=round(sum(r["ntok"] for r in drop) / T, 5), panel_left=sum(r["panel"] for r in rows if r[key] == 0))
            (OUTD / f"{s}_{nm}_exclude.json").write_text(json.dumps(sorted(r["sha1"] for r in drop)) + "\n")
        for key in (["any", "rare"] if kind == "ra" else ["any"]):
            rem = sum(r[f"cut_{key}_removed"] for r in rows)
            opts[f"cut_{key}"] = dict(docs_touched=sum(1 for r in rows if r[key] > 0), tokens_removed=rem, tokens_share=round(rem / T, 5),
                                      panel_left=sum(r[f"cut_{key}_panel_left"] for r in rows))
        out["sources"][s] = dict(target=kind, docs=len(rows), tokens=T, panel_windows_before=P, options=opts)
        for nm, v in opts.items():
            md.append(f"| {s} | {kind} | {nm} | {v.get('docs_removed', v.get('docs_touched'))}{'' if 'docs_removed' in v else ' touched'} | "
                      f"{v['tokens_removed'] / 1e6:.1f}M | {100 * v['tokens_share']:.2f}% | {P} | {v['panel_left']} |")
        print(s, out["sources"][s], flush=True)
    out["seconds"] = round(time.time() - t0)
    (RES / "decontam_v7_dryrun.json").write_text(json.dumps(out, indent=1) + "\n")
    (RES / "decontam_v7_dryrun.md").write_text("Decontamination dry run for mix v7 (data/agent_logs/decontam_v7.py; counts only). "
                                               f"Cut options remove each matched window plus {MARGIN} tokens per side. 'panel windows' = the leak "
                                               "audit's sampled DEV-panel windows found in the source (before) and in what the option keeps (after).\n\n"
                                               + "\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("targets", "scan"):
        sub.add_parser(c).add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    dict(targets=cmd_targets, scan=cmd_scan)[a.cmd](a)


if __name__ == "__main__":
    main()
