"""Training units, packing and batches for the agent-log fine-tune (report 02 Sec. 4).

Unit = [EOS] + one coder segment: a document's tokens cut every SEG (8192) tokens from its start, which is what
ilogs/vllm_coder.py codes (prompt = start token + the segment's own earlier tokens, positions from 0). Units are packed
into rows of T tokens; positions restart and attention is masked per unit, so a packed row trains exactly the coder's
conditionals. Labels: every segment token (the EOS is never a target).

Token roots: tokens/qwen3_min (prepare.py: minified text) and tokens/qwen3_zip (prepare_zip.py: the coder's LM input, i.e.
hoisted text with long repeats removed; per-document segment length S in docs["seg"], 8,192 or 16,384). Corpus(root=...)
reads a source from `root` when it has it and from tokens/qwen3_min otherwise (FineWeb-Edu is the same in both).
Other tokenizers (retok.py, e.g. the pruned vocabulary p1): roots <prefix>_zip32 / <prefix>_min / <prefix>_min_tokonly; a
root named <prefix>_* falls back to <prefix>_min and reads tokonly sources from <prefix>_min_tokonly (fallback_roots), never
from a qwen3 root, so token ids of two vocabularies are never mixed.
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
SEG_MAX = 16384  # longest unit of tokens/qwen3_zip (documents prepared with S = 16,384)
SEG_LONG = 32768  # longest unit of tokens/qwen3_zip32 (prepare_zip --settings long): Qwen3's native context
CUT_MIN = 2048   # units(cuts=...): random segment lengths are drawn from [CUT_MIN, S]
# prepare.DOC plus the fields of prepare_zip.py: ntok = residual tokens (what the LM codes), ntok_full = tokens before dedup
# (after hoist), ntok_min = tokens of the minified text, copy_bytes = len(encode_copies_cols(copies)), (seg, m_far, m_near) =
# the document's dedup setting (m_far = 0: none). nbytes / sha1 / split are those of the minified text before hoist.
ZDOC = np.dtype([("offset", "i8"), ("ntok", "i8"), ("nbytes", "i8"), ("sha1", "i8"), ("secret", "?"), ("split", "i1"), ("row", "i4"),
                 ("nbytes_raw", "i8"), ("agentic", "?"), ("ntok_full", "i8"), ("ntok_min", "i8"), ("hoisted", "?"), ("n_copies", "i4"),
                 ("copy_bytes", "i8"), ("seg", "i4"), ("m_far", "i2"), ("m_near", "i2")])


def fallback_roots(root):
    """(general-text root, tokenizer-only root) of a token root: tokens/qwen3_min(_tokonly) for every qwen3* root (unchanged
    behaviour), else <prefix>_min(_tokonly) next to it, prefix = the root name up to its first "_" (p1_zip32 -> p1_min)."""
    root = Path(root)
    if root.name.startswith("qwen3") or "_" not in root.name:
        return TOK_ROOT, TOKONLY_ROOT
    pre = root.name.split("_", 1)[0]
    return root.parent / f"{pre}_min", root.parent / f"{pre}_min_tokonly"


def as_zdoc(d):
    """Records of either token root as ZDOC (tokens/qwen3_min: no hoist, no dedup, S = SEG)."""
    if d.dtype == ZDOC:
        return d
    z = np.zeros(len(d), ZDOC)
    for k in d.dtype.names:
        z[k] = d[k]
    if "agentic" not in d.dtype.names:
        z["agentic"] = True
    z["ntok_full"] = z["ntok_min"] = d["ntok"]; z["seg"] = SEG
    return z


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

    def __init__(self, sources, root=TOK_ROOT, general=("fineweb_edu",), tokonly=()):
        if "fineweb_edu" in sources:
            check_no_wikipedia()
        self.files, rows = [], []
        root = Path(root)
        zip_root = root != TOK_ROOT
        min_root, tokonly_root = fallback_roots(root)
        for s in sources:
            sroot = root if (root / s).is_dir() else min_root  # general text has no shards in tokens/qwen3_zip
            if s in tokonly:  # a tokenizer-only source cleared for training (e.g. heldout_eval.SYSLOG_TRAIN)
                sroot = tokonly_root
            if min_root != TOK_ROOT and not (sroot / s).is_dir():
                raise FileNotFoundError(f"{s}: not in {root} nor {sroot} (retokenize it with ilogs/finetune/retok.py)")
            for f in sorted(glob.glob(str(sroot / s / "part-*.docs.npy"))):
                if not (SESS_ROOT / s / (Path(f).name[: -len(".docs.npy")] + ".parquet")).exists():
                    continue  # stale token shard of a rebuilt source
                d = np.load(f)
                if zip_root or "agentic" not in d.dtype.names:
                    d = as_zdoc(d)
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
            na = ~d["agentic"] & ~np.isin(self.src, list(set(NO_TOOLS_OK) | set(general) | set(tokonly)))  # general text and logs have no tool calls
            self.n_nonagentic = int((keep & na).sum()); keep &= ~na
        else:
            self.n_nonagentic = 0
        ov = Path(__file__).resolve().parents[2] / "data" / "agent_logs" / "eval_overlap.json"  # report 01 eval overlap
        excl = np.array(json.loads(ov.read_text())["exclude_sha1"], np.int64) if ov.exists() else np.zeros(0, np.int64)
        self.n_eval_overlap = int((keep & np.isin(d["sha1"], excl)).sum())
        keep &= ~np.isin(d["sha1"], excl)
        self.fid, self.docs, self.src = fid[keep], d[keep], self.src[keep]
        self.general = np.isin(self.src, list(general))  # per doc: general text (its own rows and teacher in train.py)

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

    def units(self, doc_idx, cuts=0.0, seed=0, with_doc=False):
        """[(fid, token offset, n)] for every segment of the docs, as an int64 array [U, 3]: cut every S tokens (S = the
        doc's docs["seg"], else SEG), as the coder's uniform segments. cuts = f > 0: a seeded fraction f of the docs longer
        than CUT_MIN is instead cut at random lengths in [CUT_MIN, S] (the coder's n3 cuts are shorter, variable segments).
        cuts = "logu:LO:HI[:f]": a seeded fraction f (default 1) of the docs longer than LO is cut at lengths drawn
        log-uniformly from [LO, HI], whatever the doc's S (e.g. logu:512:32768: every segment length the coder may use,
        each starting cold at the start token; about 16% of the tokens then sit past position 16,384).
        with_doc: also the position in doc_idx of every unit's document."""
        d = self.docs[doc_idx]
        S = d["seg"].astype(np.int64) if "seg" in d.dtype.names else np.full(len(d), SEG, np.int64)
        rnd, logu = np.zeros(len(d), bool), None
        if isinstance(cuts, str) and cuts.startswith("logu:"):
            f = cuts.split(":")
            logu, cuts = (int(f[1]), int(f[2])), float(f[3]) if len(f) > 3 else 1.0
        cuts = float(cuts)
        if cuts > 0:
            rng = np.random.default_rng([seed, 77])
            rnd = (rng.random(len(d)) < cuts) & (d["ntok"] > (logu[0] if logu else CUT_MIN))
        u = np.nonzero(~rnd)[0]
        nseg = (d["ntok"][u] + S[u] - 1) // S[u]
        rep = np.repeat(u, nseg)
        k = np.arange(len(rep)) - np.repeat(np.cumsum(nseg) - nseg, nseg)
        off = d["offset"][rep] + k * S[rep]
        n = np.minimum(S[rep], d["ntok"][rep] - k * S[rep])
        if rnd.any():
            r_rep, r_off, r_n = [], [], []
            for i in np.nonzero(rnd)[0]:
                left, o, s = int(d["ntok"][i]), int(d["offset"][i]), int(S[i])
                if logu:
                    lens = np.exp(rng.uniform(np.log(logu[0]), np.log(logu[1]), size=left // logu[0] + 1)).astype(np.int64)
                else:
                    lens = rng.integers(CUT_MIN, s + 1, size=left // CUT_MIN + 1)
                for x in lens.tolist():
                    x = min(x, left)
                    r_rep.append(i); r_off.append(o); r_n.append(x)
                    o += x; left -= x
                    if left <= 0:
                        break
            rep, off, n = np.concatenate([rep, r_rep]).astype(np.int64), np.concatenate([off, r_off]), np.concatenate([n, r_n])
        out = np.stack([self.fid[doc_idx][rep], off, n], 1).astype(np.int64)
        return (out, rep) if with_doc else out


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


def pure_batches(units, general, T, B, seed=0):
    """[(kind, [B rows])]: agent units (kind 0) and general-text units (kind 1) are packed into separate rows and the
    rows into batches of one kind, shuffled (seeded), so a micro-batch has one loss / teacher (train.py). A kind's last
    rows that do not fill a batch are dropped. Units longer than a row (n + 1 > T: 32,768-token units of tokens/qwen3_zip32)
    are packed into long rows of B x T tokens, one long row per batch (the same tokens per micro-batch; BatchLoader long_T)."""
    out = []
    for kind in (0, 1):
        sel = general == bool(kind)
        idx = np.nonzero(sel & (units[:, 2] + 1 <= T))[0]
        if len(idx):
            rows = [[int(idx[j]) for j in r] for r in pack(units[idx], T, seed=seed + kind)]
            out += [(kind, rows[s:s + B]) for s in range(0, len(rows) - B + 1, B)]
        idx = np.nonzero(sel & (units[:, 2] + 1 > T))[0]
        if len(idx):
            out += [(kind, [[int(idx[j]) for j in r]]) for r in pack(units[idx], T * B, seed=seed + kind + 2)]
    perm = np.random.default_rng([seed, 78]).permutation(len(out))
    return [out[p] for p in perm]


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


class BatchLoader(Loader):
    """Loader over pure_batches: yields ((ids, pos, doc, labels), real tokens, causal pairs, kind)."""

    def __init__(self, corpus, units, batches, T, eos, depth=8, long_T=None):
        self.q = queue.Queue(depth)
        self.args = (corpus, units, batches, T, eos, long_T)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        corpus, units, batches, T, eos, long_T = self.args
        for kind, rs in batches:
            Tr = long_T if long_T and len(rs) == 1 and int(units[rs[0], 2].sum()) + len(rs[0]) > T else T  # a long row
            arr = [make_row(corpus, units, r, Tr, eos) for r in rs]
            out = [torch.from_numpy(np.stack(x)).pin_memory() for x in zip(*arr)]
            real = int(sum(units[r, 2].sum() + len(r) for r in rs))
            self.q.put((out, real, sum(attn_pairs(units, r) for r in rs), kind))
        self.q.put(None)


def zip_units(tok, raws, S=SEG, m_far=48, m_near=192, hoist_t=64):
    """Benchmark files (bytes, not in the corpus) -> what an ilogs-gpu-v6 coder with these settings feeds the LM:
    minify_exact -> hoist -> tokenize -> dedup per file -> uniform segments of S residual tokens. Returns (segments, bytes
    of the minified inputs (before hoist), bytes of the copy lists, residual tokens / tokens before dedup)."""
    from ilogs.minify import minify_exact
    from ilogs.finetune.prepare_zip import zip_tokens
    segs, nbytes, cbytes, nres, nfull = [], 0, 0, 0, 0
    for raw in raws:
        coded, _ = minify_exact(raw)
        ids, n_full, _, _, cb = zip_tokens(tok, coded.decode("utf-8"), S, m_far, m_near, hoist_t)
        segs += [ids[s:s + S] for s in range(0, len(ids), S)]
        nbytes += len(coded); cbytes += cb; nres += len(ids); nfull += n_full
    return segs, nbytes, cbytes, nres / max(1, nfull)


def text_units(tok, texts, eos=None):
    """Benchmark texts (not in the corpus) -> list of segment token arrays plus total bytes, for eval. Legacy eval of
    report 02 Tables up to 25: the text as stored (not minified, not hoisted, no dedup), bytes of that text."""
    segs, nbytes = [], 0
    for t in texts:
        ids = np.asarray(tok(t, add_special_tokens=False)["input_ids"], np.uint32)
        segs += [ids[s:s + SEG] for s in range(0, len(ids), SEG)]
        nbytes += len(t.encode("utf-8"))
    return segs, nbytes
