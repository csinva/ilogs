"""Write the shipped transformer's architecture and parameter sizes to results/arch_6m_q4.json, for report 01's diagram.

Reads models/6m-q4-fp32.tch (the shipped QAT checkpoint) and the cooldown recipe config; groups every tensor by part and
block type, marks which are int4-quantized (the config's weight quantizers) and which stay fp32, and counts the bf16 scales.
Run from the upstream work dir:  cd /data20/chandan.singh/hutter/train/fx2-cmix-T && \
  /data20/chandan.singh/venvs/hutter-fx2-fla061/bin/python /data/chandan.singh/misc/ilogs/research/hutter_prize/scripts/arch_sizes.py
"""
import json, os, re, sys

import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxmodel import recipe_config  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "arch_6m_q4.json")
cfg = recipe_config("training_recipes.cooldown")
sd = torch.load("models/6m-q4-fp32.tch", map_location="cpu")
INT4 = re.compile(r"(embedding\.weight|_projection\.weight|_projection\.(up|down)\.weight|mlp\.(up|down)\.weight)$")
NOT_INT4 = re.compile(r"beta_projection")  # kimi_linear_beta_projection_quantization = None

tensors = []
for k, v in sd.items():
    if k.endswith(".scale"):
        continue
    m = re.match(r"blocks\.(\d+)\.(.*)", k)
    block = int(m.group(1)) if m else None
    tensors.append(dict(name=k, block=block, local=m.group(2) if m else k, shape=list(v.shape), numel=v.numel(),
                        int4=bool(INT4.search(k)) and not NOT_INT4.search(k)))
scales = sum(v.numel() for k, v in sd.items() if k.endswith(".scale"))
c = {k: (str(v) if not isinstance(v, (int, float, bool, list, type(None))) else v) for k in cfg.__dataclass_fields__ for v in [getattr(cfg, k)]
     if k in ("vocabulary_size", "n_layers", "d_model", "kimi_linear", "window_size", "n_query_heads", "n_key_value_heads",
              "d_head", "kimi_linear_d_head", "kimi_linear_n_heads", "kimi_linear_convolution_size", "d_mlp",
              "activation_function", "logit_softcap", "rope_base", "query_key_norm", "skip_connections",
              "token_embedding_connections", "prior_embedding", "embedding_norm", "prior_embedding_norm")}
tfwc2 = os.path.getsize("models/6m-q4-fp32.tfwc2")
json.dump(dict(checkpoint="models/6m-q4-fp32.tch", config=c, tensors=tensors, scale_params=scales, tfwc2_bytes=tfwc2),
          open(OUT, "w"), indent=1)
print("wrote", OUT, "tensors", len(tensors), "params", sum(t["numel"] for t in tensors),
      "int4", sum(t["numel"] for t in tensors if t["int4"]), "scales", scales, "tfwc2", tfwc2)
