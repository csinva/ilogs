"""Training units, packing and batches for the agent-log fine-tune (report 02 Sec. 4).

Unit = [EOS] + one coder segment: a document's tokens cut every SEG (8192) tokens from its start, which is what
ilogs/vllm_coder.py codes (prompt = start token + the segment's own earlier tokens, positions from 0). Units are packed
into rows of T tokens; positions restart and attention is masked per unit, so a packed row trains exactly the coder's
conditionals. Labels: every segment token (the EOS is never a target).
"""
import glob, json, threading, queue
from pathlib import Path

import numpy as np
import torch

TOK_ROOT = Path("/data20/chandan.singh/data/agent_logs/tokens/qwen3_min")  # minified text (data/agent_logs/minify.py)
TOKONLY_ROOT = TOK_ROOT.parent / "qwen3_min_tokonly"  # catalog.TOKENIZER_ONLY sources (tokenizer decisions only, never trained on)
NO_TOOLS_OK = {"rh_swarm", "mast", "societysim", "termgrade", "fineweb_edu"}  # multi-agent conversations, games, unit-test graders and Terminus-2 (commands as assistant JSON, terminal output in user turns) with no tool protocol; fineweb_edu is general text: keep sessions without tool markers
SESS_ROOT = Path("/data20/chandan.singh/data/agent_logs/sessions")
SEG = 8192


WIKI_MARKERS = ("from_wikipedia", "uses_material", "retrieved_from", "licence_note", "other_attribution", "url_filter_miss")


def check_no_wikipedia():
    """Refuse to train on FineWeb-Edu unless data/agent_logs/audit_wikipedia.py has audited the CURRENT build (same page count,
    audit newer than every session shard) and found no training page copied from Wikipedia (enwik8, a report 01 test set, is
    Wikipedia; report 02 Sec. 3.6). Rerun the audit after every rebuild of fineweb_edu; extend build.WIKI_URL / WIKI_TEXT if it flags pages."""
    import pyarrow.parquet as pq
    aud = Path(__file__).resolve().parents[2] / "data" / "agent_logs" / "results" / "wikipedia_audit.json"
    shards = sorted((SESS_ROOT / "fineweb_edu").glob("part-*.parquet"))
    if not aud.exists():
        raise RuntimeError(f"no Wikipedia audit of fineweb_edu ({aud}); run data/agent_logs/audit_wikipedia.py")
    r = json.loads(aud.read_text())
    pages = sum(pq.read_metadata(f).num_rows for f in shards)
    if r["pages"] != pages or aud.stat().st_mtime < max(f.stat().st_mtime for f in shards):
        raise RuntimeError(f"Wikipedia audit is stale ({r['pages']:,} pages audited, {pages:,} built); rerun data/agent_logs/audit_wikipedia.py")
    bad = {k: r["status_by_kind"].get(k, {}).get("train", 0) for k in WIKI_MARKERS}
    if any(bad.values()):
        raise RuntimeError(f"fineweb_edu training pages copied from Wikipedia: {bad}; fix build.WIKI_URL / WIKI_TEXT and rebuild")


class Corpus:
    """All docs of the chosen sources: dedupe (sha1, first source in `sources` order wins), drop secret-flagged docs."""

    def __init__(self, sources, root=TOK_ROOT):
        if "fineweb_edu" in sources:
            check_no_wikipedia()
        self.files, rows = [], []
        for s in sources:
            for f in sorted(glob.glob(str(root / s / "part-*.docs.npy"))):
                if not (SESS_ROOT / s / (Path(f).name[: -len(".docs.npy")] + ".parquet")).exists():
                    continue  # stale token shard of a rebuilt source
                d = np.load(f)
                self.files.append((s, f[: -len(".docs.npy")]))
                rows.append((len(self.files) - 1, d))
        self.mm = {}
        fid = np.concatenate([np.full(len(d), i, np.int32) for i, d in rows]) if rows else np.zeros(0, np.int32)
        d = np.concatenate([d for _, d in rows]) if rows else np.zeros(0)
        self.src = np.array([self.files[i][0] for i in fid]) if len(fid) else np.zeros(0, str)
        _, first = np.unique(d["sha1"], return_index=True)
        keep = np.zeros(len(d), bool); keep[first] = True
        self.n_dup, self.n_secret = int((~keep).sum()), int((keep & d["secret"]).sum())
        keep &= ~d["secret"] & (d["ntok"] > 0)
        if "agentic" in d.dtype.names:  # drop sessions with no tool call and no tool output (not agent traces)
            na = ~d["agentic"] & ~np.isin(self.src, list(NO_TOOLS_OK))
            self.n_nonagentic = int((keep & na).sum()); keep &= ~na
        else:
            self.n_nonagentic = 0
        ov = Path(__file__).resolve().parents[2] / "data" / "agent_logs" / "eval_overlap.json"  # report 01 eval overlap
        excl = np.array(json.loads(ov.read_text())["exclude_sha1"], np.int64) if ov.exists() else np.zeros(0, np.int64)
        self.n_eval_overlap = int((keep & np.isin(d["sha1"], excl)).sum())
        keep &= ~np.isin(d["sha1"], excl)
        self.fid, self.docs, self.src = fid[keep], d[keep], self.src[keep]

    def tokens(self, fid, off, n):
        if fid not in self.mm:
            self.mm[fid] = np.memmap(self.files[fid][1] + ".bin", dtype=np.uint32, mode="r")
        return self.mm[fid][off:off + n]

    def select(self, split, caps=None, seed=0):
        """Doc indices of a split; caps {source: max tokens} keeps a seeded random subset of whole docs per source."""
        idx = np.nonzero(self.docs["split"] == split)[0]
        if not caps:
            return idx
        rng = np.random.default_rng(seed)
        out = []
        for s in np.unique(self.src[idx]):
            ii = idx[self.src[idx] == s]
            cap = caps.get(s, caps.get("*"))
            if cap is None:
                out.append(ii); continue
            ii = ii[rng.permutation(len(ii))]
            c = np.cumsum(self.docs["ntok"][ii])
            out.append(ii[: max(1, int(np.searchsorted(c, cap)))])
        return np.sort(np.concatenate(out))

    def units(self, doc_idx):
        """[(fid, token offset, n)] for every segment of the docs, as an int64 array [U, 3]."""
        d = self.docs[doc_idx]
        nseg = (d["ntok"] + SEG - 1) // SEG
        rep = np.repeat(np.arange(len(d)), nseg)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(nseg) - nseg, nseg)
        off = d["offset"][rep] + k * SEG
        n = np.minimum(SEG, d["ntok"][rep] - k * SEG)
        return np.stack([self.fid[doc_idx][rep], off, n], 1).astype(np.int64)


def pack(units, T, seed=0):
    """Rows of unit indices, each with sum(n + 1) <= T. Sorted by length; each row starts with the longest unit left,
    adds further long units that fit, then fills the rest with the shortest units. Rows are shuffled (seeded)."""
    L = units[:, 2] + 1
    assert L.max() <= T
    order = np.argsort(-L, kind="stable")
    Ls = L[order].tolist()
    i, j, rows = 0, len(Ls) - 1, []
    while i <= j:
        row, rem = [order[i]], T - Ls[i]; i += 1
        while i <= j and Ls[i] <= rem:
            row.append(order[i]); rem -= Ls[i]; i += 1
        while i <= j and Ls[j] <= rem:
            row.append(order[j]); rem -= Ls[j]; j -= 1
        rows.append(row)
    perm = np.random.default_rng(seed).permutation(len(rows))
    return [rows[p] for p in perm]


def make_row(corpus, units, row, T, eos):
    ids = np.full(T, eos, np.int64); pos = np.zeros(T, np.int64); doc = np.full(T, len(row), np.int32)
    lab = np.full(T, -100, np.int64)
    p = 0
    for u, ui in enumerate(row):
        fid, off, n = units[ui]
        t = corpus.tokens(int(fid), int(off), int(n))
        ids[p + 1:p + 1 + n] = t
        pos[p:p + n + 1] = np.arange(n + 1)
        doc[p:p + n + 1] = u
        lab[p:p + n] = t
        p += n + 1
    pad = np.arange(T - p)
    pos[p:] = pad % (SEG + 1)
    doc[p:] = len(row) + pad // (SEG + 1)  # padding in pieces of at most SEG + 1 tokens (varlen max length)
    return ids, pos, doc, lab


def attn_pairs(units, row):
    """Causal (q, kv) pairs of a row (for attention FLOPs): sum over units of l(l+1)/2, l = n + 1."""
    L = units[row, 2] + 1
    return int((L * (L + 1) // 2).sum())


class Loader:
    """Background thread: rows -> pinned (ids, pos, doc, labels) [B, T] batches plus their real token / pair counts."""

    def __init__(self, corpus, units, rows, B, T, eos, depth=8):
        self.q = queue.Queue(depth)
        self.args = (corpus, units, rows, B, T, eos)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        corpus, units, rows, B, T, eos = self.args
        for s in range(0, len(rows) - B + 1, B):
            rs = rows[s:s + B]
            arr = [make_row(corpus, units, r, T, eos) for r in rs]
            out = [torch.from_numpy(np.stack(x)).pin_memory() for x in zip(*arr)]
            real = int(sum(units[r, 2].sum() + len(r) for r in rs))
            self.q.put((out, real, sum(attn_pairs(units, r) for r in rs)))
        self.q.put(None)

    def __iter__(self):
        while (x := self.q.get()) is not None:
            yield x


def text_units(tok, texts, eos=None):
    """Benchmark texts (not in the corpus) -> list of segment token arrays plus total bytes, for eval."""
    segs, nbytes = [], 0
    for t in texts:
        ids = np.asarray(tok(t, add_special_tokens=False)["input_ids"], np.uint32)
        segs += [ids[s:s + SEG] for s in range(0, len(ids), SEG)]
        nbytes += len(t.encode("utf-8"))
    return segs, nbytes
