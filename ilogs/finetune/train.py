"""LoRA fine-tune of Qwen3-0.6B-Base on the agent-log corpus (report 02 Sec. 4), built for throughput:
packed [EOS]+segment units in fixed T-token rows (data.py), flex_attention with a per-unit mask, torch.compile of the
decoder stack (static shapes), chunked fused cross-entropy (no [tokens, vocab] logits kept), frozen bf16 base, fp32 LoRA
master weights with fused AdamW, one flat all-reduce of the LoRA grads per step (torchrun, any number of GPUs).

Every log line has tokens/s per GPU and MFU = model FLOPs / (time x 989 TFLOP/s per H100, dense bf16), where model
FLOPs count real (non-padding) tokens: 4 N_linear (forward + input grad of frozen weights) + 4 V d (logits and dL/dh) +
LoRA (6 r (in + out) per linear) + attention 12 n_heads head_dim per causal (q, kv) pair (forward 4, backward 8).
Eval: bits per byte (sum of token NLL in bits / UTF-8 bytes) on held-out docs of each source and on the benchmark
samples of report 01 (8 / bpb approximates the coder's compression ratio for that set).
Run (1 node): torchrun --standalone --nproc_per_node 8 -m ilogs.finetune.train --out RUN_DIR [options]
"""
import argparse, datetime, glob, json, math, os, sys, time
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ilogs.finetune import data as D
from ilogs.finetune.qwen3 import fused_ce, fused_kd, load, merge_and_save

PEAK = 989e12
MODEL = sorted(glob.glob("/data20/chandan.singh/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/*/"))[0]
REPO = Path(__file__).resolve().parents[2]
BENCH = {  # report 01 eval sets (data/benchmarks/datasets.py); kept out of the corpus (build.py ids, eval_overlap.py content)
    "bench_swe_chat": sorted(glob.glob(str(REPO / "data/swe_chat/sample/*.jsonl"))),
    "bench_pairlogs": sorted(glob.glob(str(REPO / "data/pairlogs/sample/*.jsonl"))),
    "bench_loghub": sorted(glob.glob(str(REPO / "data/sample_texts/*_2k.log"))),
    "bench_enwik8": sorted(glob.glob(str(REPO / "data/sample_texts/enwik8_*.xml"))),
    "bench_pairlogs_long": [f"/data20/chandan.singh/data/pairlogs/sessions/{f}.jsonl" for f in (
        "entire-97a8457ea218b225", "entire-e389a4297c937e50", "entire-962c011007c81d7c", "entire-f509303d3b318fe5",
        "entire-9eb064acd0634165", "entire-5e823f0d2fde4dff")],
    "bench_swe_chat_long": ["/data20/chandan.singh/data/swe_chat/sessions/b87fd1f8-04af-4031-bfeb-2a57d393cf9e.jsonl",
                            "/data20/chandan.singh/data/swe_chat/sessions/019ed936-c4f5-7a21-ad41-d1eed95dc4df.jsonl"],
}


def flops_per_token(c, r, full=False, teacher_layers=0):
    """Executed model FLOPs per real token and per causal (q, kv) pair. Frozen weights: forward + dL/dx (4 N); full
    fine-tuning adds dL/dW (6 N). A distillation teacher adds its forward (2 N_teacher, its logits 2 V d, attention 4 per pair)."""
    d, ff, nh, nkv, hd, V, nl = (c[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                                "num_key_value_heads", "head_dim", "vocab_size", "num_hidden_layers"))
    shapes = [(d, nh * hd), (d, nkv * hd), (d, nkv * hd), (nh * hd, d), (d, ff), (d, ff), (ff, d)]
    per_layer = sum(i * o for i, o in shapes)
    lin = nl * per_layer
    lora = nl * sum(r * (i + o) for i, o in shapes)
    fpt = (6 if full else 4) * lin + 6 * lora + 4 * V * d + (2 * teacher_layers * per_layer + 2 * V * d if teacher_layers else 0)
    return fpt, 12 * nh * hd * nl + 4 * nh * hd * teacher_layers


def seg_rows(segs, T):
    """Pack plain segment arrays (eval) like data.pack: returns (units-like array, rows, token source)."""
    units = np.array([[0, i, len(s)] for i, s in enumerate(segs)], np.int64)
    return units, D.pack(units, T, seed=0)


class SegCorpus:
    def __init__(self, segs):
        self.segs = segs

    def tokens(self, fid, off, n):
        return self.segs[off][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--sources", nargs="+", default=None, help="default: every tokenized source")
    ap.add_argument("--caps", default=None, help='JSON {source: max train tokens}, "*" = default cap')
    ap.add_argument("--T", type=int, default=16512, help="row length (multiple of 128, >= 2 x 8193 fits two full units)")
    ap.add_argument("--B", type=int, default=3, help="rows per GPU per micro-step (3 fits 80 GB at T=16512: 69 GB)")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--steps", type=int, default=0, help="0 = one pass over the packed rows")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-tokens", type=int, default=2_000_000, help="held-out tokens per source")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--attn", default="varlen", choices=["varlen", "flex", "fa4"], help="fa4: FlashAttention 4 varlen (kernels.py)")
    ap.add_argument("--fp8", default="none", choices=["none", "all", "fwd", "bwd"],
                    help="FP8 matmuls for the frozen base linears (kernels.fp8_linear): forward and dL/dx, forward only, or dL/dx only")
    ap.add_argument("--compile-mode", default=None)
    ap.add_argument("--profile", type=int, default=0, help="profile 3 steps starting at this step; CUDA time by kernel -> OUT/profile.txt")
    ap.add_argument("--fa4", action="store_true", help="varlen attention through FlashAttention-4 (flash-attn-4, CuTe DSL)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-layers", default=None, help="layer pruning: comma list of original layer indices to keep, or a JSON file with {'keep': [...]}")
    ap.add_argument("--full-ft", action="store_true", help="train all layer weights and norms (fp32 master); use --rank 0")
    ap.add_argument("--teacher", default=None, help="HF checkpoint to distill from (frozen; fused KD loss against its softmax)")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="weight of the teacher distribution in the soft target")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.fa4:
        from torch.nn.attention import activate_flash_attention_impl
        activate_flash_attention_impl("FA4")
    torch._dynamo.config.cache_size_limit = 64  # varlen: one graph per power-of-two count of units in a micro-batch
    torch._dynamo.config.recompile_limit = 64
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a") if rank == 0 else None

    def emit(rec):
        if rank == 0:
            rec["time_et"] = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()

    # ---------------------------------------------------------------- data
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.eos_token_id
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog  # only the sources kept in the catalog (licence and trace audits, report 02 Sec. 2)
    sources = a.sources or sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL} if (D.TOK_ROOT / s).is_dir())
    corpus = D.Corpus(sources)
    caps = json.loads(a.caps) if a.caps else None
    train_docs = corpus.select(0, caps, seed=a.seed)
    units = corpus.units(train_docs)
    rows = D.pack(units, a.T, seed=a.seed)
    per_src = {s: int(corpus.docs["ntok"][train_docs][corpus.src[train_docs] == s].sum()) for s in sources}
    fill = float(units[:, 2].sum() + len(units)) / (len(rows) * a.T)
    steps_pass = len(rows) // (a.B * a.accum * world)
    steps = a.steps or steps_pass
    emit(dict(event="data", sources=sources, train_docs=len(train_docs), units=len(units), rows=len(rows), fill=fill,
              train_tokens=int(units[:, 2].sum()), tokens_per_source=per_src, dup_docs_dropped=corpus.n_dup,
              secret_docs_dropped=corpus.n_secret, nonagentic_docs_dropped=corpus.n_nonagentic, eval_overlap_docs_dropped=corpus.n_eval_overlap, steps=steps, steps_per_pass=steps_pass,
              tokens_per_step=a.B * a.accum * world * a.T))
    my_rows = [rows[i] for i in range(rank, len(rows), world)]
    if steps > steps_pass:  # more than one pass: repeat (re-shuffled) rows
        rng = np.random.default_rng(a.seed + 1)
        while len(my_rows) < steps * a.B * a.accum:
            my_rows += [my_rows[i] for i in rng.permutation(len(my_rows))]

    evals = {}  # name -> (corpus-like, units, rows, bytes)
    val_docs = corpus.select(1, {"*": a.eval_tokens})
    for s in sources:
        di = val_docs[corpus.src[val_docs] == s]
        if len(di):
            u = corpus.units(di)
            evals[f"val_{s}"] = (corpus, u, D.pack(u, a.T, seed=0), int(corpus.docs["nbytes"][di].sum()))
    for name, files in BENCH.items():
        if files:
            segs, nb = D.text_units(tok, [open(f, encoding="utf-8").read() for f in files])
            u, r = seg_rows(segs, a.T)
            evals[name] = (SegCorpus(segs), u, r, nb)

    # ---------------------------------------------------------------- model
    keep = None
    if a.keep_layers:
        keep = json.loads(Path(a.keep_layers).read_text())["keep"] if a.keep_layers.endswith(".json") else [int(x) for x in a.keep_layers.split(",")]
    model = load(a.model, a.rank, a.alpha, dev, attn=a.attn, keep=keep)
    if a.fp8 != "none":
        model.enable_fp8(a.fp8)
    if a.full_ft:
        model.enable_full_ft()
        params = model.trainable_parameters()
    else:
        params = model.lora_parameters()
    n_lora = sum(p.numel() for p in params)
    teacher, t_hidden = None, None
    if a.teacher:
        teacher = load(a.teacher, 0, 0, dev, attn=a.attn)
        t_hidden = teacher.hidden if a.no_compile else torch.compile(teacher.hidden, dynamic=False, mode=a.compile_mode)
    fpt, fpp = flops_per_token(model.config, a.rank, a.full_ft, teacher.config["num_hidden_layers"] if teacher else 0)
    hidden = model.hidden if a.no_compile else torch.compile(model.hidden, dynamic=False, mode=a.compile_mode)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, steps))))))
    start = 0
    ck = out / "lora_last.pt"
    if ck.exists():
        st = torch.load(ck, map_location=dev)
        for p, v in zip(params, st["lora"]):
            p.data.copy_(v)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
    emit(dict(event="model", lora_params=n_lora, trainable_params=n_lora, layers=model.config["num_hidden_layers"], kept_layers=model.config.get("kept_layers"),
              full_ft=a.full_ft, teacher=a.teacher, kd_alpha=a.kd_alpha if a.teacher else None, rank=a.rank, alpha=a.alpha,
              flops_per_token=fpt, flops_per_pair=fpp, world=world, start_step=start))

    def to_dev(batch):
        ids, pos, doc, lab = (x.to(dev, non_blocking=True) for x in batch)
        return ids, pos, doc.to(torch.int32), lab

    @torch.no_grad()
    def evaluate(step):
        res = {}
        for name, (c, u, r, nb) in evals.items():
            mine = r[rank::world]
            tot = torch.zeros(2, device=dev, dtype=torch.float64)
            for s in range(0, len(mine), a.B):
                rs = mine[s:s + a.B]
                rs = rs + [[]] * (a.B - len(rs))  # pad to static B (empty rows: all labels -100)
                arr = [D.make_row(c, u, x, a.T, eos) for x in rs]
                ids, pos, doc, lab = to_dev([torch.from_numpy(np.stack(x)) for x in zip(*arr)])
                h = hidden(ids, pos, model.make_mask(doc, a.T))
                tot[0] += fused_ce(h, model.embed, lab, a.T // 4).double()
                tot[1] += (lab >= 0).sum()
            dist.all_reduce(tot)
            bpb = tot[0].item() / math.log(2) / nb
            res[name] = dict(bpb=bpb, ratio=8 / bpb, nll_per_token=tot[0].item() / max(1, tot[1].item()))
        emit(dict(event="eval", step=step, **{k: round(v["bpb"], 5) for k, v in res.items()},
                  ratios={k: round(v["ratio"], 3) for k, v in res.items()}))
        return res

    def save(step, final=False):
        if rank == 0:
            torch.save(dict(lora=[p.detach() for p in params], opt=opt.state_dict(), sched=sched.state_dict(), step=step),
                       str(ck) + ".tmp")
            os.replace(str(ck) + ".tmp", ck)
            if final:
                merge_and_save(model, a.model, out / "merged")
        dist.barrier()

    # ---------------------------------------------------------------- train
    loader = iter(D.Loader(corpus, units, my_rows[start * a.B * a.accum:], a.B, a.T, eos))
    if start == 0 and a.eval_every:
        evaluate(0)
    # LoRA grads live in one flat fp32 buffer (p.grad are views into it; autograd accumulates in place), with the step's
    # token count in its last slot: one all-reduce per step, no copy kernels, no per-parameter memsets, no host syncs
    flat = torch.zeros(n_lora + 1, device=dev, dtype=torch.float32)
    off = 0
    for p in params:
        p.grad = flat[off:off + p.numel()].view_as(p); off += p.numel()
    t0, tok_win, flop_win, n_win = time.time(), 0, 0.0, 0
    loss_win = torch.zeros((), device=dev)
    prof = None
    for step in range(start, steps):
        if a.profile and step == a.profile and rank == 0:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]); prof.__enter__()
        if prof is not None and step == a.profile + 3:
            torch.cuda.synchronize(); prof.__exit__(None, None, None)
            ka = prof.key_averages()
            kern = [k for k in ka if k.device_type == torch.autograd.DeviceType.CUDA]  # GPU kernels and memcpy / memset
            tot = sum(k.self_device_time_total for k in kern)
            cpu = sum(k.self_cpu_time_total for k in ka if k.device_type == torch.autograd.DeviceType.CPU)
            fam = {}
            for k in kern:
                n = k.key.lower()
                f = ("attention" if any(x in n for x in ("flash", "fmha", "attn", "cudnn")) else
                     "matmul" if any(x in n for x in ("gemm", "sm90_xmma", "cutlass", "nvjet", "matmul")) else
                     "nccl" if "nccl" in n else "triton (fused elementwise / norm / CE)" if "triton" in n else "other")
                fam[f] = fam.get(f, 0) + k.self_device_time_total
            lines = [f"{f}: {v / tot:.1%}" for f, v in sorted(fam.items(), key=lambda x: -x[1])]
            lines += [f"GPU kernel time per step: {tot / 3e6:.3f} s; host CPU time per step (profiled ops): {cpu / 3e6:.3f} s"]
            lines += ["", ka.table(sort_by="device_time_total", row_limit=40)]
            (out / "profile.txt").write_text("\n".join(lines))
            emit(dict(event="profile", gpu_s_step=tot / 3e6, cpu_s_step=cpu / 3e6, **{f: round(v / tot, 4) for f, v in fam.items()}))
            prof = None
        cnt = 0
        for _ in range(a.accum):
            batch, real, pairs = next(loader)
            cnt += int((batch[3] >= 0).sum())
            ids, pos, doc, lab = to_dev(batch)
            mask = model.make_mask(doc, a.T)
            h = hidden(ids, pos, mask)
            if teacher is not None:
                with torch.no_grad():
                    ht = t_hidden(ids, pos, mask)
                loss, nll = fused_kd(h, ht, model.embed, lab, a.kd_alpha)
                loss.backward()
                loss_win += nll  # logged loss stays the hard-label NLL per token
            else:
                loss = fused_ce(h, model.embed, lab, a.T // 4)
                loss.backward()  # sum of token NLLs; divided by the global token count after the all-reduce
                loss_win += loss.detach()
            tok_win += real; flop_win += real * fpt + pairs * fpp
        flat[-1] = cnt
        dist.all_reduce(flat)
        g = flat[:-1]
        g.div_(flat[-1])  # global mean NLL per token
        g.mul_(torch.clamp(1.0 / (g.norm() + 1e-6), max=1.0))  # clip the global grad norm to 1
        opt.step(); sched.step(); flat.zero_()
        n_win += cnt
        if (step + 1) % a.log_every == 0 or step + 1 == steps:
            torch.cuda.synchronize()
            dt = time.time() - t0
            emit(dict(event="train", step=step + 1, loss=loss_win.item() / max(1, n_win), lr=sched.get_last_lr()[0],
                      tok_s_gpu=tok_win / dt, mfu=flop_win / dt / PEAK, mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                      tokens_seen=(step + 1) * a.B * a.accum * world * a.T))
            t0, tok_win, flop_win, n_win = time.time(), 0, 0.0, 0
            loss_win.zero_()
        if a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 < steps:
            evaluate(step + 1); t0 = time.time()
        if a.save_every and (step + 1) % a.save_every == 0:
            save(step + 1); t0 = time.time()
    if a.eval_every:
        evaluate(steps)
    save(steps, final=True)
    emit(dict(event="done", step=steps))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
