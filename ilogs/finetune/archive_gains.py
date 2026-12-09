"""Per-archive norm-gain adapter for ilogs-int-v3 models (ilogs-gpu-v16 candidate).

At zip time the RMSNorm gains of the model (every layer's input / post-attention norm, q / k norm, and the final norm:
20 x (1024 + 1024 + 128 + 128) + 1024 = 47,104 values for v15b) are tuned on a sample from the start of the chunk, in
float under the checkpoint's QAT forward, then rounded into the int file's gain tensors. The archive header carries the
integer deltas against the base file; the decoder applies them before graph capture, so decode stays bit-exact.

Tensors touched (GAIN_NAMES; nothing else changes, no multiplier is re-derived):
    l{i}.G1, l{i}.G2  int32 [1024]   input / post-attention norm gain, Q1.14 of g / max|g_base|
    l{i}.Gq, l{i}.Gk  int32 [128]    q / k norm gain: Gq = q gain * c / max|q gain_base * c|, Gk = k gain / c
    Gf                int32 [1024]   final norm gain, Q1.14 of g / max|g_base|
The builder (intv3_ref.build) folds max|g| (and the k-norm pair gain c) of the BASE gains into other tensors: l{i}.qkv.m,
l{i}.gu.m (row-max norm8 sites), l{i}.n1 / n2 (static norm8 sites), l{i}.qk (mq), head.q. The adapter keeps all of them
(the scales of the base model), so a tuned gain g becomes G = round(g / scale_base * 2^14) with the builder's own rounding
(torch.round of float64) and its own scale, and the patched file is a valid int-v3 file whose only differences are the
G tensors. Tuned values may exceed the base max (|G| > 2^14); |G| is capped at G_MAX = 2^15 - 1 (int64 products in
every reference / engine site; y * G < 2^45 in norm8s, x' * G < 2^33 in norm8, l2n * G < 2^29 in qk). The QAT forward
during tuning uses the base pair gain c too (k=c8), as the int file does.

API
    tune(data, int_model, sample_bytes=None, epochs=1, lr=1e-3, seed=0, ...) -> {name: int32 delta array}
    apply(tensors, deltas) -> tensors          (the int file's state dict -> patched copy; zero deltas: bit-identical)
    apply_ref(m, deltas)                        (patch a loaded intv3_ref.IntV3 / engine object in place, for tests)
    serialize(deltas) -> bytes, deserialize(bytes) -> deltas     (exact round trip)
    quantize(float_gains, base_float) -> {name: int32 G}; base_float_gains(src); load_int(path)
"""
import json
import lzma
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

KINDS = ("G1", "G2", "Gq", "Gk")
G_MAX = (1 << 15) - 1
HD = 128


def gain_names(layers=20):
    return [f"l{i}.{k}" for i in range(layers) for k in KINDS] + ["Gf"]


GAIN_NAMES = gain_names(20)  # v15b (int-v3, 20 layers); other depths: gain_names(meta["layers"])


# ------------------------------------------------------------------ int file
def load_int(path):
    """-> (tensors dict exactly as stored, metadata dict) of an int-v3 model.safetensors."""
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def save_int(tensors, metadata, path):
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=metadata)


def _names(tensors):
    L = sum(1 for k in tensors if k.endswith(".G1"))
    return gain_names(L)


def apply(tensors, deltas):
    """tensors: the int file's state dict (names / dtypes of intv3_ref.build). Returns a new dict where each G tensor named
    in deltas is base + delta (int32); every other entry is the same object. Missing names = zero delta."""
    out = dict(tensors)
    for n, d in deltas.items():
        base = tensors[n]
        assert base.dtype == torch.int32, (n, base.dtype)
        d = torch.as_tensor(np.asarray(d), dtype=torch.int64)
        assert d.shape == base.shape, (n, d.shape, base.shape)
        if not bool(d.any()):
            continue
        g = base.to(torch.int64) + d
        assert int(g.abs().max()) <= G_MAX, f"{n}: |G| > {G_MAX}"
        out[n] = g.to(torch.int32)
    return out


def apply_ref(m, deltas):
    """Patch a loaded intv3_ref.IntV3 (or engine_intv3.IntV3Fast) in place: the int64 G of the reference and, when present,
    the engine's int32 copies (G132 ...). Same integers as IntV3(apply(...) saved to a file)."""
    for n, d in deltas.items():
        d = torch.as_tensor(np.asarray(d), dtype=torch.int64)
        if n == "Gf":
            m.Gf = (m.Gf.to(torch.int64) + d.to(m.Gf.device))
            assert int(m.Gf.abs().max()) <= G_MAX
            if hasattr(m, "Gf32"):
                m.Gf32 = m.Gf.to(torch.int32).contiguous()
            continue
        i, k = n[1:].split(".")
        p = m.layers[int(i)]
        p[k] = p[k] + d.to(p[k].device)
        assert int(p[k].abs().max()) <= G_MAX
        if k + "32" in p:
            p[k + "32"] = p[k].to(torch.int32).contiguous()
    return m


# ------------------------------------------------------------------ header blob
MAGIC = b"IG"
VERSION = 1


def serialize(deltas, names=None):
    """deltas {name: int array} -> bytes. Layout: b"IG", version u8, layers u8, then LZMA (raw LZMA2, preset 9e) of:
    per tensor in gain_names order: shift u8 (deltas stored as d >> shift; shift = the common power-of-two factor, 255 =
    all zero, nothing stored), then the shifted values as int8 when they all fit, else int16 (flag in bit 7 of a u8
    after the shift: 0 = int8, 1 = int16, 2 = int32). Lossless for any delta."""
    L = max([int(n[1:].split(".")[0]) + 1 for n in deltas if n != "Gf"] + [20]) if names is None else (len(names) - 1) // 4
    names = names or gain_names(L)
    body = bytearray()
    for n in names:
        d = np.asarray(deltas.get(n, 0), dtype=np.int64).reshape(-1)
        nz = d[d != 0]
        if nz.size == 0:
            body += bytes([255])
            continue
        s = int(min(((x & -x).bit_length() - 1) for x in np.abs(nz).tolist()))
        v = d >> s
        a = int(np.abs(v).max())
        wide = 0 if a <= 127 else 1 if a <= 32767 else 2  # 2 (int32): a sign flip of G can move it by up to 2 * G_MAX
        body += bytes([s, wide]) + struct.pack("<I", d.size)
        body += v.astype(("i1", "<i2", "<i4")[wide]).tobytes()
    comp = lzma.compress(bytes(body), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    return MAGIC + bytes([VERSION, L]) + comp


def deserialize(blob, sizes=None):
    """bytes -> {name: int32 array} (all-zero tensors are returned as zeros when sizes {name: n} is given, else omitted)."""
    assert blob[:2] == MAGIC and blob[2] == VERSION, "not an archive-gains blob"
    L = blob[3]
    body = lzma.decompress(blob[4:], format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    out, o = {}, 0
    for n in gain_names(L):
        s = body[o]; o += 1
        if s == 255:
            if sizes:
                out[n] = np.zeros(sizes[n], np.int32)
            continue
        wide, cnt = body[o], struct.unpack_from("<I", body, o + 1)[0]; o += 5
        dt = np.dtype(("i1", "<i2", "<i4")[wide])
        v = np.frombuffer(body, dt, cnt, o).astype(np.int64); o += cnt * dt.itemsize
        out[n] = (v << s).astype(np.int32)
    assert o == len(body)
    return out


def coarsen(deltas, bits=8):
    """Lossy: each tensor's deltas rounded to a power-of-two step 2^s, the smallest s with all |round(d / 2^s)| <= 2^(bits-1)-1,
    so serialize stores them as int8. Returns (deltas, {name: s})."""
    out, sh = {}, {}
    lim = (1 << (bits - 1)) - 1
    for n, d in deltas.items():
        d = np.asarray(d, np.int64)
        s = 0
        while int(np.abs(d).max(initial=0)) > lim << s:
            s += 1
        q = np.clip(np.floor(d / (1 << s) + 0.5), -lim, lim).astype(np.int64) << s if s else d
        out[n], sh[n] = q.astype(np.int32), s
    return out, sh


# ------------------------------------------------------------------ float <-> int gains (the builder's rounding)
def base_float_gains(src):
    """{kind: float64 tensor} of the merged float checkpoint's norm gains, per int name: (g1, g2, gq, gk, gf)."""
    from safetensors import safe_open
    out = {}
    with safe_open(str(Path(src) / "model.safetensors"), "pt") as f:
        L = json.loads((Path(src) / "config.json").read_text())["num_hidden_layers"]
        for i in range(L):
            p = f"model.layers.{i}."
            out[f"l{i}.G1"] = f.get_tensor(p + "input_layernorm.weight").to(torch.float64)
            out[f"l{i}.G2"] = f.get_tensor(p + "post_attention_layernorm.weight").to(torch.float64)
            out[f"l{i}.Gq"] = f.get_tensor(p + "self_attn.q_norm.weight").to(torch.float64)
            out[f"l{i}.Gk"] = f.get_tensor(p + "self_attn.k_norm.weight").to(torch.float64)
        out["Gf"] = f.get_tensor("model.norm.weight").to(torch.float64)
    return out


def pair_c(gk):
    """k=c8 pair gain of intv3_ref.build: c[d] = max(|gk[d]|, |gk[d + 64]|) clamped at 1e-6, repeated for both halves."""
    return torch.maximum(gk[:HD // 2].abs(), gk[HD // 2:].abs()).clamp(min=1e-6).repeat(2)


def quantize(gains, base):
    """gains / base: {int name: float64 tensor} (tuned / base float gains) -> {int name: int32 G} with the builder's scales
    of the BASE gains (intv3_ref.build lines G1 / G2 / Gq / Gk / Gf)."""
    out = {}
    for n, g in gains.items():
        g = g.to(torch.float64).cpu()
        k = n.split(".")[-1]
        if k in ("G1", "G2", "Gf"):
            b = base[n]
            v = g / b.abs().max() * (1 << 14)
        elif k == "Gq":
            c = pair_c(base[n[:-1] + "k"])
            v = g * c / (base[n] * c).abs().max() * (1 << 14)
        else:
            v = g / pair_c(base[n]) * (1 << 14)
        out[n] = torch.round(v).clamp(-G_MAX, G_MAX).to(torch.int32)
    return out


def deltas_of(G, tensors):
    return {n: (G[n].to(torch.int64) - tensors[n].to(torch.int64)).numpy().astype(np.int32) for n in G}


# ------------------------------------------------------------------ the archive stream (as ilogs v15.3 GB archive codes a chunk)
def stream_of_texts(tok, texts, S=8192, m_far=64, m_near=192, sources=None):
    """texts -> residual stream with one MARKER after each hole (GB dedup parse over the whole list), as in probe D
    (data/agent_logs/results/v11/v14_probes/v15_transductive.py). Returns (stream int64, bytes, info dict);
    sources (one label per text) adds info["src"] (label index of every stream token) and info["names"]."""
    from ilogs.finetune.prepare_zip import zip_tokens
    from ilogs.finetune.splice import MARKER
    from ilogs.gb_archive import parse
    toks = [np.asarray(zip_tokens(tok, t, S, 0, 0)[0], np.int64) for t in texts]
    G = np.concatenate(toks) if toks else np.zeros(0, np.int64)
    keep, _ = parse(G.astype(np.int32), S, m_far, m_near)
    first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
    res = G[keep]
    at = np.flatnonzero(first[np.flatnonzero(keep)])
    st = np.insert(res, at, MARKER)
    info = dict(residual_tokens=int(len(res)), holes=int(len(at)), tokens=int(len(G)))
    if sources is not None:
        names = sorted(set(sources))
        src = np.concatenate([np.full(len(t), names.index(s), np.int32) for s, t in zip(sources, toks)])
        info.update(names=names, src=np.insert(src[keep], at, src[keep][at]))
    return st, sum(len(t.encode("utf-8")) for t in texts), info


def cut_texts(texts, nbytes):
    """The first nbytes (UTF-8) of the concatenation of texts, in order; the last text cut at a character boundary."""
    out, left = [], int(nbytes)
    for t in texts:
        b = t.encode("utf-8")
        if len(b) <= left:
            out.append(t); left -= len(b)
        else:
            if left > 0:
                out.append(b[:left].decode("utf-8", errors="ignore"))
            break
    return out


def segments(stream, S=8192):
    return [stream[a:a + S] for a in range(0, len(stream), S)]


# ------------------------------------------------------------------ tuning (float QAT forward of the source checkpoint)
def _rows(seg, eos, S, dev):
    from ilogs.finetune.splice import MARKER
    n = len(seg)
    T = -(-(S + 1) // 128) * 128
    ids = np.full(T, eos, np.int64); ids[1:n + 1] = seg
    lab = np.full(T, -100, np.int64); lab[:n] = seg
    lab[:n][seg == MARKER] = -100
    doc = np.zeros(T, np.int32); doc[n + 1:] = 1
    return tuple(torch.from_numpy(x)[None].to(dev) for x in (ids, np.arange(T, dtype=np.int64), doc, lab))


class Tuner:
    """Holds the float QAT model of the int file's source checkpoint; tune() can be called repeatedly (gains reset each time)."""

    def __init__(self, int_model, src=None, device="cuda"):
        from ilogs.finetune import qwen3 as Q  # noqa: I001  (before prepare: prepare puts data/agent_logs, which has a profile.py, on sys.path)
        from ilogs.finetune import prepare as P
        self.Q = Q
        if isinstance(int_model, (str, Path)):
            self.tensors, meta = load_int(int_model)
        else:
            self.tensors, meta = int_model
        self.raw_meta = meta
        self.meta = json.loads(meta["ilogs"]) if "ilogs" in meta else meta
        self.src = src or self.meta["source"]
        self.dev = torch.device(device)
        self.tok = P.tokenizer(self.src)
        self.eos = self.tok.eos_token_id
        cfg = json.loads((Path(self.src) / "config.json").read_text())
        self.spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
        self.base = base_float_gains(self.src)
        G0 = quantize(self.base, self.base)
        bad = [n for n in G0 if not torch.equal(G0[n], self.tensors[n])]
        assert not bad, f"base gains do not round to the int file's G (wrong source?): {bad[:4]}"
        self.m = m = Q.load(self.src, 0, 0, self.dev, attn="fa4")
        Q.set_qat(self.spec)
        self.mods = {}
        for i, layer in enumerate(m.layers):
            for k, mod in zip(KINDS, (layer.input_layernorm, layer.post_attention_layernorm, layer.q_norm, layer.k_norm)):
                self.mods[f"l{i}.{k}"] = mod
        self.mods["Gf"] = m.norm
        self.params = []
        for mod in self.mods.values():
            mod.weight = torch.nn.Parameter(mod.weight.data.float())
            self.params.append(mod.weight)
        # k=c8 with the BASE pair gain c (the int file's), not the tuned k gain's: qwen3.pair_gain is looked up per weight
        cmap = {id(layer.k_norm.weight): pair_c(self.base[f"l{i}.Gk"]).float().to(self.dev) for i, layer in enumerate(m.layers)}
        orig = getattr(Q.pair_gain, "_orig", Q.pair_gain)
        Q.pair_gain = lambda g: cmap[id(g)] if id(g) in cmap else orig(g)  # noqa: E731
        Q.pair_gain._orig = orig

    def reset(self):
        with torch.no_grad():
            for n, mod in self.mods.items():
                mod.weight.data.copy_(self.base[n].float().to(self.dev))
                mod.weight.requires_grad_(True)

    def stream(self, texts, S=8192):
        return stream_of_texts(self.tok, texts, S)

    def score(self, texts, deltas=None, S=8192, tmp_dir="/tmp"):
        """Int-exact bits of texts (GB residual stream, marker positions excluded) under the int model with deltas applied
        (None = untuned); the zip-time slice check of v16.2 (keep gains / pick lr by the held-back slice). Uses the
        engine (engine_intv3.IntV3Fast) via a temporary int file; same scoring as v16_gains_sweep / the guard study."""
        import os
        import tempfile
        from ilogs.engine_intv2 import tiles_for
        from ilogs.engine_intv3 import IntV3Fast
        from ilogs.finetune.splice import MARKER
        st, _, _ = stream_of_texts(self.tok, texts, S)
        segs = segments(st, S)
        fd, path = tempfile.mkstemp(suffix=".safetensors", dir=tmp_dir); os.close(fd)
        try:
            save_int(apply(self.tensors, deltas) if deltas else self.tensors, self.raw_meta, path)
            m = IntV3Fast(path, 1, S + 8)
        finally:
            os.remove(path)
        tot = 0.0
        with torch.no_grad():
            for seg in segs:
                n = len(seg)
                ids = torch.from_numpy(np.concatenate([[self.eos], seg])).cuda()
                X = torch.empty(n, 1024, dtype=torch.int64, device="cuda")  # hidden size of the 0.6B trunk
                for a in range(0, n, 2048):
                    k = min(2048, n - a)
                    rs, rp, tl_ = tiles_for([0], [a], [k], 16)
                    X[a:a + k] = m.forward_rows(ids[a:a + k], rs, rp, tl_, 16)
                b = torch.zeros(n, dtype=torch.float64, device="cuda")  # summed per segment, as the sweep / guard
                y = ids[1:]
                ok = y != MARKER
                for a in range(0, n, 512):
                    lg = m.head_logits(X[a:a + 512]).to(torch.int64)
                    lo, hi = m.bounds(lg, torch.where(ok[a:a + 512], y[a:a + 512], 0))
                    b[a:a + 512] = -(torch.log2((hi - lo).double()) - 30) * ok[a:a + 512]
                tot += float(b.sum())
        del m
        torch.cuda.empty_cache()
        return tot

    def tune(self, data, sample_bytes=None, sample_tokens=None, epochs=1, lr=1e-3, seed=0, S=8192, warmup=20, log=None):
        """data: list of texts (cut to sample_bytes, then hoist / tokenize / GB parse / markers) or a residual stream
        (int array with markers, cut to sample_tokens). -> (deltas {name: int32 array}, info)."""
        Q, m = self.Q, self.m
        if isinstance(data, (list, tuple)) and data and isinstance(data[0], str):
            texts = cut_texts(data, sample_bytes) if sample_bytes else list(data)
            st, nb, sinfo = self.stream(texts, S)
        else:
            st = np.asarray(data, np.int64)[:sample_tokens]
            nb, sinfo = None, {}
        segs = segments(st, S)
        torch.manual_seed(seed)
        self.reset()
        opt = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.99))
        total = max(1, epochs * len(segs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
        rng = np.random.default_rng(seed)
        torch.cuda.synchronize(); t0 = time.time()
        hist = []
        for ep in range(epochs):
            tot = n = 0.0
            for i in rng.permutation(len(segs)):
                ids, pos, doc, lab = _rows(segs[i], self.eos, S, self.dev)
                h = m.hidden(ids, pos, m.make_mask(doc, ids.shape[1], pos))
                cnt = int((lab >= 0).sum())
                loss = Q.fused_ce(h, m.embed, lab) / cnt
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 1.0)
                opt.step(); sched.step()
                tot += float(loss) * cnt; n += cnt
            hist.append(round(tot / max(n, 1) / math.log(2), 4))
            if log:
                log(f"epoch {ep + 1}: train bits/token {hist[-1]}  {time.time() - t0:.0f}s")
        torch.cuda.synchronize()
        sec = time.time() - t0
        tuned = {n: mod.weight.detach().to(torch.bfloat16).to(torch.float64).cpu() for n, mod in self.mods.items()}  # the forward's bf16 gain
        G = quantize(tuned, self.base)
        d = deltas_of(G, self.tensors)
        info = dict(sample_bytes=nb, sample_tokens=int(len(st)), segments=len(segs), epochs=epochs, lr=lr, seed=seed, tune_seconds=round(sec, 2),
                    train_bits_per_token=hist, saturated=int(sum(int((g.abs() >= G_MAX).sum()) for g in G.values())), **sinfo)
        self.reset()
        return d, info


def tune(data, int_model, sample_bytes=None, epochs=1, lr=1e-3, seed=0, src=None, sample_tokens=None, S=8192, device="cuda"):
    """One-shot: tune the norm gains of int_model (path or (tensors, metadata)) on data (texts or residual stream with
    markers) and return {name: int32 delta array} against the int file's G tensors. Deterministic given seed up to the
    GPU's float reductions in the backward pass (see the v16_gains results for a repeat check)."""
    return Tuner(int_model, src, device).tune(data, sample_bytes=sample_bytes, sample_tokens=sample_tokens, epochs=epochs, lr=lr, seed=seed, S=S)[0]
