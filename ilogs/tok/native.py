"""Native zip tokenizer (2026-12-12; ILOGS_TOK_NATIVE=1, default off): the same ids as the Qwen3 HF fast tokenizer that zip uses
(normalizer removed, add_special_tokens=False), from a C reimplementation (ilogs/native/tok.c, built as ilogs._tok): added
tokens, the Split regex (classes probed from HF, ilogs/native/gen_tok_tables.py), byte-level BPE with HF's merge loop, a
per-thread cache of pre-token -> ids, pthreads over texts cut at safe newlines. No fork, no Python objects per token.
Texts that fail (not encodable as UTF-8, or a pre-token whose ids do not decode to its bytes) go to tok_seg / encode_np's HF
path; stats() counts them. ILOGS_TOK_NATIVE_CHECK=1 also runs HF on every text and raises on any difference (tests).
Build: .venv/bin/python setup.py build_ext --inplace (ilogs._tok).
"""
from ilogs import _research  # research options only (ilogs/_research.py)
import json
import threading
import os

import numpy as np

THREADS = int(os.environ.get("ILOGS_TOK_NATIVE_THREADS", "0"))  # 0 = the CPUs this process may use
UNIT = int(os.environ.get("ILOGS_TOK_NATIVE_UNIT", str(256 << 10)))  # work unit: texts are cut at safe newlines past this many bytes
CHECK = os.environ.get("ILOGS_TOK_NATIVE_CHECK", "0") == "1"
_INIT = None


_SPEC = {}  # id(fast tokenizer) -> (tokenizer, parsed tokenizer.json): to_str + json.loads cost ~0.16 s per call (small-archive probe)
_LOCK = threading.Lock()


def _spec(tok):
    fast = getattr(tok, "_tokenizer", None)
    if fast is None:
        return None
    with _LOCK:
        e = _SPEC.get(id(fast))
        if e is None or e[0] is not fast:
            e = _SPEC[id(fast)] = (fast, json.loads(fast.to_str()))
        return e[1]


def prewarm(tok):
    """parse the tokenizer spec and load ilogs._tok's tables in a daemon thread (EngineCoder construction, overlapping the model
    load), so the first zip's NativeTok is ready at once (same ids; about 0.3-0.45 s off a fresh-process zip)."""
    def run():
        try:
            j = _spec(tok)
            if supported(tok, j):
                with _LOCK:
                    _init(tok, j)
        except Exception:  # (unsupported tokenizer or extension not built: zip falls back as before)
            pass
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def supported(tok, j=None):
    """True iff tok is a tokenizer this reimplementation reproduces (checked from its tokenizer.json)."""
    j = j or _spec(tok)
    if j is None or j.get("normalizer") is not None:
        return False
    pt, m = j.get("pre_tokenizer") or {}, j["model"]
    ps = pt.get("pretokenizers") or []
    regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    return (pt.get("type") == "Sequence" and len(ps) == 2 and ps[0].get("type") == "Split" and ps[0]["pattern"].get("Regex") == regex
            and ps[0].get("behavior") == "Isolated" and not ps[0].get("invert") and ps[1].get("type") == "ByteLevel"
            and not ps[1].get("add_prefix_space") and not ps[1].get("use_regex", True)
            and m["type"] == "BPE" and not m.get("dropout") and not m.get("continuing_subword_prefix") and not m.get("end_of_word_suffix")
            and not m.get("byte_fallback") and not m.get("ignore_merges")
            and all(not (a["lstrip"] or a["rstrip"] or a["single_word"] or a["normalized"]) for a in j["added_tokens"]))


def _init(tok, j):
    """load the vocabulary, merges and added tokens into ilogs._tok (once per process)."""
    global _INIT
    from ilogs import _tok
    from ilogs.tok.detok import _byte_decoder
    fast = tok._tokenizer
    if _INIT is fast:
        return _tok
    vocab = j["model"]["vocab"]
    bd = _byte_decoder()
    ch = {b: c for c, b in bd.items()}
    byte_ids = np.array([vocab[ch[b]] for b in range(256)], dtype=np.int32)
    ms = [x.split(" ") if isinstance(x, str) else x for x in j["model"]["merges"]]
    ma = np.array([vocab[a] for a, _ in ms], dtype=np.int32)
    mb = np.array([vocab[b] for _, b in ms], dtype=np.int32)
    mn = np.array([vocab[a + b] for a, b in ms], dtype=np.int32)
    added = {a["id"]: a["content"] for a in j["added_tokens"]}
    for i, t in fast.get_added_tokens_decoder().items():  # tokenizer_config's extra tokens too (what encode matches)
        added[i] = t.content
    n = max(max(vocab.values()), max(added)) + 1
    pieces = [b""] * n
    tr = {ord(c): b for c, b in bd.items()}  # byte-level symbol -> latin-1 code point of its byte
    for s, i in vocab.items():
        pieces[i] = s.translate(tr).encode("latin-1")
    for i, c in added.items():
        pieces[i] = c.encode("utf-8")
    ln = np.array([len(p) for p in pieces], dtype=np.int32)
    st = np.concatenate([[0], np.cumsum(ln[:-1], dtype=np.int64)]).astype(np.int64)
    _tok.init(byte_ids.tobytes(), ma.tobytes(), mb.tobytes(), mn.tobytes(), b"".join(pieces), st.tobytes(), ln.tobytes(),
              [(c.encode("utf-8"), i) for i, c in added.items()])
    _INIT = fast
    return _tok


def start(tok):
    """NativeTok(tok) built in a background thread (zip prep starts it before hoist; about 0.4 s, hidden by hoist and fields)."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(1)
    f = ex.submit(NativeTok, tok)
    ex.shutdown(wait=False)
    return f


class NativeTok:
    """drop-in for tok_seg.SegTok: encode(texts) -> [int32 array of each text's tokens]."""

    def __init__(self, tok):
        j = _spec(tok)
        if not supported(tok, j):
            raise ValueError("tok_native: unsupported tokenizer")
        with _LOCK:  # (prewarm may be loading the tables in another thread)
            self.tok, self._t = tok, _init(tok, j)
        self.st = dict(enc_texts=0, fallback_texts=0, words=0, word_hits=0, word_misses=0, bpe_bytes=0, units=0)

    def stats(self):
        s = dict(self.st)
        s["word_hit_rate"] = round(s["word_hits"] / max(1, s["words"]), 5)
        return s

    def encode(self, texts):
        texts = list(texts)
        th = THREADS or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)  # macOS has no affinity mask
        ids, cnt, failed, (words, hits, miss, bpeb, units) = self._t.encode(texts, th, UNIT)
        G = np.frombuffer(ids, dtype=np.int32)
        counts = np.frombuffer(cnt, dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(counts)])
        out = [G[offs[i]:offs[i + 1]] for i in range(len(texts))]
        if failed:  # HF on these texts (same check and error as tok_seg)
            tok_seg = _research.load("tok_seg")
            for i, e in zip(failed, tok_seg.SegTok(self.tok).encode([texts[i] for i in failed])):
                out[i] = e
        if CHECK:
            fast = self.tok._tokenizer
            ref = [np.array(e.ids, dtype=np.int32) for e in fast.encode_batch_fast(texts, add_special_tokens=False)]
            bad = [i for i, (a, b) in enumerate(zip(ref, out)) if not np.array_equal(a, b)]
            if bad:
                raise AssertionError(f"tok_native differs from HF on {len(bad)} texts, first {bad[:5]}")
        for k, v in (("enc_texts", len(texts)), ("fallback_texts", len(failed)), ("words", words), ("word_hits", hits),
                     ("word_misses", miss), ("bpe_bytes", bpeb), ("units", units)):
            self.st[k] += v
        return out
