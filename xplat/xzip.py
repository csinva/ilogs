"""Cross-platform compressor (format ilogs-int-v1): zip on any machine, unzip on any other (Linux CPU / CUDA, Mac CPU /
MPS), bit-exact by construction.

The text is tokenized with the shipped tokenizer.json, cut into segments of S tokens, and each segment is coded with
the integer Qwen3-0.6B-Base (xplat/intmodel.py) given only the start token as context. Zip scores a batch of
segments with one prefill; unzip decodes all segments in lockstep with the int16 KV cache, the CDF search running on
the device in int64 (cdf * width < 2^62). Every model output is an exact integer, so the CDF, and hence every coded
bit, is identical on every device.

Container: b"ILX1" + model sha256[:8] + varint(S) + varint(len(tokens)) + per segment varint(len(stream)) + stream.

    python xplat/xzip.py zip  IN OUT [--segment 1024] [--device cuda] [--batch 64]
    python xplat/xzip.py unzip IN OUT [--device mps]
"""
import argparse, io, os, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import intcdf, xfast  # noqa: E402
from intmodel import IntModel, file_sha256  # noqa: E402
from xcoder import Encoder, Decoder, TOTAL_BITS  # noqa: E402

MAGIC = b"ILX1"
START = 151643  # <|endoftext|>


def model_dir():
    return os.environ.get("ILOGS_INT_MODEL", "/data20/chandan.singh/models/ilogs-int-v1")


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(model_dir(), "tokenizer.json"))


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _read_varint(f):
    n = s = 0
    while True:
        b = f.read(1)[0]
        n |= (b & 0x7F) << s; s += 7
        if not b & 0x80:
            return n


def _sha8():
    with open(os.path.join(model_dir(), "model.safetensors.sha256")) as f:
        return bytes.fromhex(f.read().split()[0])[:8]


def segments(ids, S):
    return [ids[i:i + S] for i in range(0, len(ids), S)]


def kv_budget(dev):
    """KV cache budget in bytes: XPLAT_KV_GB if set, else 16 GiB, and on MPS at most 30% of the Metal working set
    (unified memory also holds the model, the step temporaries and the allocator's cached blocks; 16 GiB of cf32
    cache ran out of memory on a 48 GB M5 Max at S=1024)."""
    if os.environ.get("XPLAT_KV_GB"):
        return float(os.environ["XPLAT_KV_GB"]) * (1 << 30)
    b = 16.0 * (1 << 30)
    if dev.type == "mps":
        b = min(b, 0.3 * torch.mps.recommended_max_memory())
    return b


def free_cache(dev):
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


def kv_batch(model, T, batch):
    """Cap the batch so the KV cache of B segments of T tokens fits kv_budget(). The batch never changes the bytes
    (segments are independent), only speed and memory."""
    per_token = 28 * 1024 * (12 if model.attn == "cf32" else 4)
    budget = kv_budget(model.dev)
    return max(1, min(batch, int(budget // (max(T, 1) * per_token))))


def zip_tokens(model, ids, S, batch=64):
    return zip_segments(model, segments(ids, S), batch)


@torch.no_grad()
def zip_segments(model, segs, batch=64):
    streams = []
    batch = kv_batch(model, max([len(s) for s in segs] + [1]), batch)
    for b0 in range(0, len(segs), batch):
        chunk = segs[b0:b0 + batch]
        T = max(len(s) for s in chunk)
        ctx = torch.full((len(chunk), T), START, dtype=torch.int64)  # [start] + segment; padding after the end is
        for i, s in enumerate(chunk):  # causal, so it changes no logit of a real position
            ctx[i, 1:len(s)] = torch.tensor(s[:-1], dtype=torch.int64)
        hid, _ = model.prefill(ctx.to(model.dev))
        rows = [(i, t) for i, s in enumerate(chunk) for t in range(len(s))]
        lo_all, hi_all = [], []
        for r0 in range(0, len(rows), 1024):
            rr = rows[r0:r0 + 1024]
            ii = torch.tensor([i for i, _ in rr]); tt = torch.tensor([t for _, t in rr])
            lg = model.logits(hid[ii.to(model.dev), tt.to(model.dev)])
            tok = torch.tensor([chunk[i][t] for i, t in rr], device=model.dev)
            lo, hi = intcdf.bounds_rows(lg, tok, model.exp_cdf, model.generic)
            lo_all += lo.cpu().tolist(); hi_all += hi.cpu().tolist()
        k = 0
        for s in chunk:
            e = Encoder()
            for _ in s:
                e.encode(lo_all[k], hi_all[k]); k += 1
            streams.append(e.finish())
        del hid
        free_cache(model.dev)
    return streams


def unzip_tokens(model, streams, lens, S, batch=128):
    """Vectorized decoder (xfast.py: range decoder and symbol search as tensor ops on the device); same tokens as
    unzip_tokens_ref."""
    return xfast.unzip_tokens(model, streams, lens, S, kv_batch(model, max(lens + [1]), batch), START)


@torch.no_grad()
def unzip_tokens_ref(model, streams, lens, S, batch=64):
    """The reference decoder: Python range decoder per segment, full CDF per step."""
    out = []
    for b0 in range(0, len(streams), batch):
        st, ln = streams[b0:b0 + batch], lens[b0:b0 + batch]
        B, T = len(st), max(ln)
        decs = [Decoder(x) for x in st]
        cache = model.new_cache(B, T)
        cur = torch.full((B,), START, dtype=torch.int64, device=model.dev)
        toks = [[] for _ in range(B)]
        for t in range(T):
            lg = model.step(cur, cache)
            cdf = intcdf.cdf_rows(lg, model.exp_cdf, model.generic)  # int64 [B, V + 1]
            win = [d.window() if t < ln[i] else (1, 0) for i, d in enumerate(decs)]
            w = torch.tensor([x[0] for x in win], dtype=torch.int64, device=model.dev)
            off = torch.tensor([x[1] for x in win], dtype=torch.int64, device=model.dev)
            sc = (cdf * w[:, None]) >> TOTAL_BITS
            s = (sc <= off[:, None]).sum(1) - 1  # last index with scaled cdf <= offset (cdf increasing)
            lo = cdf.gather(1, s[:, None])[:, 0]; hi = cdf.gather(1, (s + 1)[:, None])[:, 0]
            s_l, lo_l, hi_l = s.cpu().tolist(), lo.cpu().tolist(), hi.cpu().tolist()
            for i, d in enumerate(decs):
                if t < ln[i]:
                    d.take(lo_l[i], hi_l[i]); toks[i].append(s_l[i])
            cur = torch.tensor([toks[i][-1] if t < ln[i] else START for i in range(B)], dtype=torch.int64, device=model.dev)
        out += [x for i, x in enumerate(toks)]
    return out


def compress(data, model, S=1024, batch=64):
    return compress_many([data], model, S, batch)[0]


def decompress(blob, model, batch=128):
    return decompress_many([blob], model, batch)[0]


def compress_many(datas, model, S=1024, batch=64):
    """Several files -> one ILX1 container each. The segments of all files share the prefill batches; each
    container is byte-identical to compressing its file alone (segments are coded independently)."""
    tk = tokenizer()
    ids_all = []
    for data in datas:
        text = data.decode("utf-8")
        ids = tk.encode(text, add_special_tokens=False).ids
        if tk.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("tokenizer round trip fails on this text")
        ids_all.append(ids)
    segs = [segments(ids, S) for ids in ids_all]
    streams = zip_segments(model, [s for ss in segs for s in ss], batch)
    out, k = [], 0
    for ids, ss in zip(ids_all, segs):
        f = io.BytesIO()
        f.write(MAGIC + _sha8() + _varint(S) + _varint(len(ids)))
        for x in streams[k:k + len(ss)]:
            f.write(_varint(len(x)) + x)
        k += len(ss)
        out.append(f.getvalue())
    return out


def _parse(blob):
    f = io.BytesIO(blob)
    if f.read(4) != MAGIC:
        raise ValueError("not an ilogs-int-v1 file")
    if f.read(8) != _sha8():
        raise ValueError("written with a different model file")
    S, n = _read_varint(f), _read_varint(f)
    lens = [min(S, n - i) for i in range(0, n, S)]
    return S, lens, [f.read(_read_varint(f)) for _ in lens]


def decompress_many(blobs, model, batch=128):
    """Several containers -> their files; the segments of all of them are decoded in shared lockstep batches."""
    parsed = [_parse(b) for b in blobs]
    lens = [x for _, ln, _ in parsed for x in ln]
    streams = [x for _, _, st in parsed for x in st]
    segs = unzip_tokens(model, streams, lens, max([p[0] for p in parsed] + [1]), batch)
    tk, out, k = tokenizer(), [], 0
    for _, ln, _ in parsed:
        ids = [t for s in segs[k:k + len(ln)] for t in s]
        k += len(ln)
        out.append(tk.decode(ids, skip_special_tokens=False).encode("utf-8"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zip", "unzip"])
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--segment", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--batch", type=int, default=None, help="segments per batch (default 64 zip, 128 unzip; capped by XPLAT_KV_GB)")
    a = ap.parse_args()
    a.batch = a.batch or (64 if a.cmd == "zip" else 128)
    t0 = time.time()
    model = IntModel(a.device, path=os.path.join(model_dir(), "model.safetensors"))
    t1 = time.time()
    data = open(a.src, "rb").read()
    out = compress(data, model, a.segment, a.batch) if a.cmd == "zip" else decompress(data, model, a.batch)
    if a.device == "cuda":
        torch.cuda.synchronize()
    t2 = time.time()
    open(a.dst, "wb").write(out)
    raw = len(data) if a.cmd == "zip" else len(out)
    comp = len(out) if a.cmd == "zip" else len(data)
    print(f"{a.cmd} {a.src} on {a.device}: {raw} -> {comp} bytes, ratio {raw / comp:.3f}, {t2 - t1:.1f} s "
          f"(model load {t1 - t0:.1f} s)")


if __name__ == "__main__":
    main()
