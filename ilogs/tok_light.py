"""Tokenizer without the transformers import (small-input start-up work, 2026-12-12): `import transformers` plus
AutoTokenizer.from_pretrained cost ~1.8 s of every fresh zip / unzip process, more than a 1 MB zip's GPU time.

transformers rewrites the Rust tokenizer it loads (added-token fields, ByteLevel pre-tokenizer and decoder options), so the raw
tokenizer.json is not the same object. load(model) instead keeps the Rust tokenizer exactly as transformers left it: the first
call per (tokenizer files, transformers and tokenizers versions) loads it through transformers and stores its serialization
(Tokenizer.to_str()) under $ILOGS_CACHE_DIR/tok (default ~/.cache/ilogs/tok); later calls rebuild it with
tokenizers.Tokenizer.from_str, whose to_str() is checked against the stored text, so the ids and strings are those of the
transformers object. The wrapper (LightTok) offers what the coder uses: _tokenizer, encode / decode (no special tokens added,
no clean-up), convert_tokens_to_ids, eos_token_id, clean_up_tokenization_spaces. Tokenizers it does not cover (clean-up on,
added BOS, a tokenizer_class outside QWEN) load through transformers as before. ILOGS_TOK_LIGHT=0: always transformers.
"""
import hashlib
import json
import os
from importlib import metadata

QWEN = ("Qwen2Tokenizer", "Qwen2TokenizerFast")
ON = os.environ.get("ILOGS_TOK_LIGHT", "1") == "1"


class LightTok:
    def __init__(self, fast, cfg):
        self._tokenizer = fast
        self.clean_up_tokenization_spaces = False
        self.eos_token = cfg.get("eos_token")
        self.eos_token_id = fast.token_to_id(self.eos_token) if self.eos_token else None

    def convert_tokens_to_ids(self, t):
        if isinstance(t, str):
            return self._tokenizer.token_to_id(t)
        return [self._tokenizer.token_to_id(x) for x in t]

    def encode(self, text, add_special_tokens=False):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=None):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


def _key(model):
    h = hashlib.sha256()
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"):
        p = os.path.join(model, f)
        if os.path.exists(p):
            h.update(f.encode()); h.update(open(p, "rb").read())
    for pkg in ("transformers", "tokenizers"):
        try:
            h.update(f"{pkg}={metadata.version(pkg)}".encode())
        except metadata.PackageNotFoundError:
            h.update(pkg.encode())
    return h.hexdigest()[:24]


def load(model, stats=None):
    """the transformers tokenizer of `model` (AutoTokenizer.from_pretrained), as a LightTok when its stored serialization exists"""
    cfg_p = os.path.join(model, "tokenizer_config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    ok = ON and cfg.get("tokenizer_class") in QWEN and not cfg.get("clean_up_tokenization_spaces", False) and not cfg.get("add_bos_token") \
        and os.path.exists(os.path.join(model, "tokenizer.json"))
    if ok:
        d = os.path.join(os.environ.get("ILOGS_CACHE_DIR", os.path.expanduser("~/.cache/ilogs")), "tok")
        f = os.path.join(d, _key(model) + ".json")
        if os.path.exists(f):
            from tokenizers import Tokenizer
            s = open(f, encoding="utf-8").read()
            fast = Tokenizer.from_str(s)
            if fast.to_str() == s:
                if stats is not None:
                    stats["tok_light"] = 1
                return LightTok(fast, cfg)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    if ok and getattr(tok, "_tokenizer", None) is not None and not tok.clean_up_tokenization_spaces:
        try:
            os.makedirs(d, exist_ok=True)
            tmp = f + f".{os.getpid()}.tmp"
            open(tmp, "w", encoding="utf-8").write(tok._tokenizer.to_str())
            os.replace(tmp, f)
        except OSError:
            pass
    if stats is not None:
        stats["tok_light"] = 0
    return tok
