"""Layer importance for pruning the coder model (report 02 Sec. 6): greedy removal of whole decoder layers.

At each round every remaining layer is removed in turn and the model (no retraining) is scored in bits per byte on a fixed
held-out mix: the validation split of agent-log sources and FineWeb-Edu (general text, so the pruned model stays general).
The layer whose removal costs the least is dropped for good and the next round starts. Candidates of a round are spread
over the GPUs of one node (torchrun), each GPU holding the full model and skipping one layer per evaluation.

Writes OUT/prune_scan.json: per round the bits per byte of every candidate, the layer dropped and the cumulative order,
plus "keep_<k>" lists (layers kept after dropping k) that train.py --keep-layers reads.
Run: torchrun --standalone --nproc_per_node 8 -m ilogs.finetune.prune_scan --model MERGED --out DIR [--rounds 16]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ilogs.finetune import data as D
from ilogs.finetune.qwen3 import fused_ce, load

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=150_000, help="held-out tokens per source")
    ap.add_argument("--general-tokens", type=int, default=1_500_000, help="held-out FineWeb-Edu tokens")
    ap.add_argument("--T", type=int, default=16512)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--tok-root", default=str(D.TOK_ROOT), help="token root: a path, or a name under tokens/ (qwen3_zip: the coder's LM input)")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    eos = AutoTokenizer.from_pretrained(a.model).eos_token_id
    sys.path.insert(0, str(REPO / "data" / "agent_logs"))
    import catalog
    root = Path(a.tok_root) if "/" in a.tok_root else D.TOK_ROOT.parent / a.tok_root
    sources = sorted(s for s in {**catalog.SOURCES, **catalog.GENERAL}
                     if (root / s).is_dir() or (s in catalog.GENERAL and (D.TOK_ROOT / s).is_dir()))
    corpus = D.Corpus(sources, root)
    # caps in select() keep whole documents and some are millions of tokens, so cap each source by a random sample of its 8,192-token units;
    # bytes of the kept units are estimated from the source's bytes per token
    val = corpus.select(1, {"*": a.tokens, "fineweb_edu": a.general_tokens})
    parts, nbytes = [], 0.0
    for s in sources:
        di = val[corpus.src[val] == s]
        if not len(di):
            continue
        u = corpus.units(di)
        u = u[np.random.default_rng(0).permutation(len(u))]  # units are independent 8,192-token rows: a random sample spreads over documents
        cap = a.general_tokens if s == "fineweb_edu" else a.tokens
        u = u[:max(1, int(np.searchsorted(np.cumsum(u[:, 2]), cap, side="right")))]
        parts.append(u)
        nbytes += int(u[:, 2].sum()) * corpus.docs["nbytes"][di].sum() / corpus.docs["ntok"][di].sum()
    units = np.concatenate(parts)
    rows = D.pack(units, a.T, seed=0)
    nbytes = int(nbytes)
    batches = []
    for s in range(0, len(rows), a.B):
        rs = rows[s:s + a.B]; rs = rs + [[]] * (a.B - len(rs))
        arr = [D.make_row(corpus, units, x, a.T, eos) for x in rs]
        ids, pos, doc, lab = (torch.from_numpy(np.stack(x)) for x in zip(*arr))
        batches.append((ids.to(dev), pos.to(dev), doc.to(dev, torch.int32), lab.to(dev)))
    if rank == 0:
        print(json.dumps(dict(event="data", val_tokens=int(units[:, 2].sum()), val_bytes=nbytes, rows=len(rows), batches=len(batches))), flush=True)
    model = load(a.model, 0, 0, dev, attn="fa4")
    all_layers = list(model.layers)
    n = len(all_layers)

    @torch.no_grad()
    def bpb(keep):
        model.layers = torch.nn.ModuleList(all_layers[i] for i in keep)
        tot = 0.0
        for ids, pos, doc, lab in batches:
            h = model.hidden(ids, pos, model.make_mask(doc, a.T))
            tot += float(fused_ce(h, model.embed, lab))
        return tot / math.log(2) / nbytes

    keep, order, rounds = list(range(n)), [], []
    t0 = time.time()
    base = bpb(keep)
    if rank == 0:
        print(json.dumps(dict(event="base", bpb=round(base, 5), s=round(time.time() - t0))), flush=True)
    for r in range(a.rounds):
        cand = keep[rank::world]
        res = torch.full((n,), float("nan"), device=dev, dtype=torch.float64)
        for c in cand:
            res[c] = bpb([i for i in keep if i != c])
            if rank == 0:
                print(json.dumps(dict(event="cand", round=r + 1, layer=c, bpb=round(float(res[c]), 5), s=round(time.time() - t0))), flush=True)
        g = [torch.empty_like(res) for _ in range(world)]
        dist.all_gather(g, res)
        allr = torch.stack(g).nan_to_num(float("inf")).min(0).values.cpu().tolist()
        best = min(keep, key=lambda i: allr[i])
        keep.remove(best); order.append(best)
        rounds.append(dict(round=r + 1, dropped=best, bpb=allr[best], candidates={str(i): allr[i] for i in keep + [best]}))
        if rank == 0:
            print(json.dumps(dict(round=r + 1, dropped=best, bpb=round(allr[best], 5), base=round(base, 5), s=round(time.time() - t0))), flush=True)
            (out / "prune_scan.json").write_text(json.dumps(dict(model=a.model, base_bpb=base, val_bytes=nbytes, val_sources=sources,
                tok_root=str(root), tokens_per_source=a.tokens, general_tokens=a.general_tokens, order=order, rounds=rounds,
                **{f"keep_{k + 1}": sorted(set(range(n)) - set(order[:k + 1])) for k in range(len(order))}), indent=1))
            for k in range(len(order)):  # one file per pruning level for train.py --keep-layers
                (out / f"keep_drop{k + 1}.json").write_text(json.dumps(dict(keep=sorted(set(range(n)) - set(order[:k + 1])))))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
