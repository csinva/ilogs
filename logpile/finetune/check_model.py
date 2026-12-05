"""Parity of logpile/finetune/qwen3.py with transformers' Qwen3ForCausalLM (report 03 Sec. 5): two benchmark texts are
cut into [EOS]+segment units, packed into one row (positions restart per unit, attention masked per unit), and the
packed model's NLL per token is compared with HF run on each unit separately (sdpa, bf16), for both attention paths
(flex, varlen). Also: the fused CE gradient against autograd through full logits, and merge_and_save() of a random LoRA
against the LoRA model (NLL per token).
Run on one GPU: python -m logpile.finetune.check_model
"""
import glob, json, os, tempfile

import numpy as np
import torch
import torch.nn.functional as F

from logpile.finetune import data as D
from logpile.finetune.qwen3 import fused_ce, load, merge_and_save
from logpile.finetune.train import MODEL, REPO


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(str(REPO / "data/swe_chat/sample/*.jsonl")))[:2]]
    segs = [np.asarray(tok(t, add_special_tokens=False)["input_ids"][:3000], np.uint32) for t in texts]
    T = 8192
    units = np.array([[0, i, len(s)] for i, s in enumerate(segs)], np.int64)
    corpus = type("C", (), {"tokens": lambda self, f, o, n: segs[o][:n]})()
    ids, pos, doc, lab = (torch.from_numpy(x)[None].to(dev) for x in D.make_row(corpus, units, [0, 1], T, tok.eos_token_id))
    doc = doc.int()
    n_lab = (lab >= 0).sum().item()
    res = {}
    with torch.no_grad():
        hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        tot = 0
        for s in segs:
            x = torch.tensor([[tok.eos_token_id] + s.tolist()], device=dev)
            tot += F.cross_entropy(hf(x).logits[0, :-1].float(), x[0, 1:], reduction="sum").item()
        res["nll_hf"] = tot / n_lab
        del hf
        if os.environ.get("LP_FA4") == "1":  # varlen through FA4 (after the HF reference, which stays on stock SDPA)
            from torch.nn.attention import activate_flash_attention_impl
            activate_flash_attention_impl("FA4")
        for attn in ("flex", "varlen"):
            m = load(MODEL, r=8, alpha=8, device=dev, attn=attn)
            h = m.hidden(ids, pos, m.make_mask(doc, T))
            res[f"nll_{attn}"] = fused_ce(h, m.embed, lab, 2048).item() / n_lab
            res[f"nll_rel_diff_{attn}"] = abs(res[f"nll_{attn}"] - res["nll_hf"]) / res["nll_hf"]
    # fused CE gradient vs autograd through full logits
    hh = torch.randn(4096, m.config["hidden_size"], device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, m.config["vocab_size"], (4096,), device=dev); y[::7] = -100
    fused_ce(hh, m.embed, y, 1024).backward(); g1 = hh.grad.clone(); hh.grad = None
    F.cross_entropy((hh @ m.embed.t()).float(), y, ignore_index=-100, reduction="sum").backward()
    res["ce_grad_rel_err"] = ((g1.float() - hh.grad.float()).norm() / hh.grad.float().norm()).item()
    # merge: random LoRA; NLL of the merged checkpoint (loaded with r=0) vs the LoRA model
    with torch.no_grad():
        for p in m.lora_parameters():
            p.normal_(0, 0.01)
        l1 = fused_ce(m.hidden(ids, pos, m.make_mask(doc, T)), m.embed, lab, 2048).item() / n_lab
        with tempfile.TemporaryDirectory(dir="/data20/chandan.singh/cache") as d:
            merge_and_save(m, MODEL, d)
            m2 = load(d, r=0, device=dev, attn="varlen")
            l2 = fused_ce(m2.hidden(ids, pos, m2.make_mask(doc, T)), m2.embed, lab, 2048).item() / n_lab
        res["nll_lora"], res["nll_merged"] = l1, l2
        res["merge_nll_rel_diff"] = abs(l1 - l2) / l1
    res["ok"] = (max(res["nll_rel_diff_flex"], res["nll_rel_diff_varlen"]) < 3e-3 and res["ce_grad_rel_err"] < 2e-2
                 and res["merge_nll_rel_diff"] < 3e-3)
    print("CHECK", json.dumps(res))


if __name__ == "__main__":
    main()
