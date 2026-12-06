"""Average the state dicts of several QAT checkpoints (latent weights, weight and activation scales; uniform weights)
into one checkpoint, to test merging separately trained runs (model soups). Usage:
  PY scripts/avg_ckpt.py OUT.tch IN1.tch IN2.tch ...   then score OUT.tch with score_model.py --recipe training_recipes.cooldown"""
import sys
import torch
out, ins = sys.argv[1], sys.argv[2:]
sds = [{k.removeprefix('_orig_mod.'): v for k, v in torch.load(p, map_location='cpu').items()} for p in ins]
assert all(sd.keys() == sds[0].keys() for sd in sds)
avg = {k: (sum(sd[k].double() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
torch.save(avg, out); print('wrote', out, 'from', len(ins), 'checkpoints')
