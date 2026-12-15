"""Fine-tune a base encoder on one task's TRAIN split (full documents), as Aug-Linear does before
embedding n-grams with the fine-tuned model. Validation is only scored for logging; test is never read.

Model: encoder + pooling (as in al.embed_ngrams) + linear head; CE (multiclass) or BCE (binary,
multilabel). AdamW, linear warmup (5%) and decay, bf16 autocast, 1 epoch, documents truncated to
--max-len tokens. Saves the encoder (no head) + tokenizer to /data20/chandan.singh/models/aug-linear/.

Usage: python -m al.finetune --task arxiv_subject --model modernbert-base [--max-train 400000]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from al.embed_ngrams import H100_PEAK, MODELS, load_model, nonembedding_params, pad_batch, tokenize
from al.tasks import TASKS, load_split

CKPT_ROOT = Path("/data20/chandan.singh/models/aug-linear")
LR = {"modernbert-base": 5e-5, "modernbert-large": 3e-5, "qwen3-emb-0.6b": 2e-5, "voyage-4-nano": 3e-5}


def pool_hidden(h, mask, pool, dim):
    if pool == "last":
        e = h[:, -1]
    else:
        mf = mask.unsqueeze(-1).to(h.dtype)
        e = (h * mf).sum(1) / mf.sum(1)
    return e[:, :dim] if dim else e


def encode_targets(task, ys, labels):
    kind = TASKS[task][0]
    if kind == "binary":
        return torch.tensor(np.asarray(ys, np.float32)).unsqueeze(1)
    idx = {l: i for i, l in enumerate(labels)}
    if kind == "multiclass":
        return torch.tensor([idx[y] for y in ys])
    t = torch.zeros(len(ys), len(labels))
    for r, y in enumerate(ys):
        for l in y:
            if l in idx:
                t[r, idx[l]] = 1
    return t


def main(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    kind = TASKS[a.task][0]
    tok, enc, pool, dim = load_model(a.model, None, device)
    enc.float()  # fp32 master weights; bf16 autocast for compute
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    def batchify(txts):
        b, m = pad_batch(tokenize(tok, txts, pool, a.max_len), pad_id, left=pool == "last")
        return {"input_ids": b.to(device), "attention_mask": m.to(device)}
    texts, ys = load_split(a.task, "train")
    rng = np.random.default_rng(a.seed)
    sel = rng.permutation(len(texts))[: a.max_train]
    texts = [texts[i] for i in sel]
    ys = [ys[i] for i in sel]
    if kind == "multiclass":
        labels = sorted(set(ys))
    elif kind == "multilabel":
        labels = sorted({l for y in ys for l in y})
    else:
        labels = ["1"]
    with torch.no_grad():
        d = enc(**tok(["x"], return_tensors="pt").to(device)).last_hidden_state.shape[-1]
    head = nn.Linear(dim or d, len(labels)).to(device)
    Y = encode_targets(a.task, ys, labels)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr or LR[a.model], weight_decay=0.01, betas=(0.9, 0.98), fused=True)
    steps = len(texts) // a.bs if a.static else math.ceil(len(texts) / a.bs)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    nparams = nonembedding_params(enc)
    enc.train()
    t0 = time.time()
    n_tok = 0
    losses = []
    # Tokenize the next batches on a background thread while the GPU trains.
    from concurrent.futures import ThreadPoolExecutor

    from al.tasks import WORK
    pre = (WORK / "tok" / a.model / a.task / "train_off.npy").exists() and a.max_len == 256
    if pre:
        from al.pretokenize import load as load_tok
        train_ids = load_tok(a.task, a.model, "train", rows=sel)

    def cpu_batch(s):
        sl = slice(s * a.bs, (s + 1) * a.bs)
        ids = train_ids[sl] if pre else tokenize(tok, texts[sl], pool, a.max_len)
        bt, m = pad_batch(ids, pad_id, left=pool == "last", width=a.max_len if a.static else None)
        return bt.pin_memory(), m.pin_memory()

    pool_ex = ThreadPoolExecutor(4)
    futs = {s: pool_ex.submit(cpu_batch, s) for s in range(min(8, steps))}
    fwd = torch.compile(enc, dynamic=not a.static) if a.compile else enc
    for s in range(steps):
        b = slice(s * a.bs, (s + 1) * a.bs)
        bt, m = futs.pop(s).result()
        if s + 8 < steps:
            futs[s + 8] = pool_ex.submit(cpu_batch, s + 8)
        batch = {"input_ids": bt.to(device, non_blocking=True), "attention_mask": m.to(device, non_blocking=True)}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = fwd(**batch).last_hidden_state
            logits = head(pool_hidden(h, batch["attention_mask"], pool, dim).float())
        y = Y[b].to(device)
        loss = F.cross_entropy(logits, y) if kind == "multiclass" else F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        n_tok += int(batch["attention_mask"].sum())
        losses.append(loss.item())
        if s % 200 == 0 or s == steps - 1:
            el = time.time() - t0
            print(json.dumps({"step": s, "of": steps, "loss": float(np.mean(losses[-200:])), "sec": round(el),
                              "mfu": round(6 * nparams * n_tok / el / H100_PEAK, 3)}), flush=True)
    train_sec = time.time() - t0
    # quick validation score (accuracy / micro-F1 at 0.5) for sanity only
    enc.eval()
    vt, vy = load_split(a.task, "validation")
    vt, vy = vt[:5000], vy[:5000]
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(vt), 256):
            batch = batchify(vt[i : i + 256])
            preds.append(head(pool_hidden(enc(**batch).last_hidden_state, batch["attention_mask"], pool, dim).float()).cpu())
    P = torch.cat(preds)
    VY = encode_targets(a.task, vy, labels)
    if kind == "multiclass":
        val = float((P.argmax(1) == VY).float().mean())
    else:
        pb = (P > 0).float()
        tp = (pb * VY).sum()
        val = float(2 * tp / (pb.sum() + VY.sum()))
    out = CKPT_ROOT / f"{a.model}__{a.task}"
    out.mkdir(parents=True, exist_ok=True)
    enc.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    # save_pretrained does not copy remote code (voyage-4-nano's modeling_qwen3_bidirectional.py); copy it so the
    # checkpoint loads with trust_remote_code.
    import shutil
    from huggingface_hub import snapshot_download
    for f in Path(snapshot_download(MODELS[a.model][0], allow_patterns=["*.py"])).glob("*.py"):
        shutil.copy(f, out / f.name)
    info = {"task": a.task, "model": a.model, "n_train": len(texts), "steps": steps, "bs": a.bs, "lr": a.lr or LR[a.model],
            "max_len": a.max_len, "train_sec": train_sec, "tokens": n_tok,
            "mfu": 6 * nparams * n_tok / train_sec / H100_PEAK, "val_quick": val,
            "val_metric": "accuracy" if kind == "multiclass" else "micro-F1@0.5 (binary: F1)"}
    (out / "finetune_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-train", type=int, default=400_000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--static", action="store_true", help="pad every batch to [bs, max-len]; drop the last partial batch")
    main(ap.parse_args())
