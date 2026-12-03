"""Build an fx2-cmix-T model exactly as a training recipe builds it, with a given checkpoint loaded.

Runs the recipe's main() (e.g. training_recipes.cooldown, whose TransformerConfig is the shipped model's) up to the
point where it wraps the model in DDP, with torch.distributed initialisation stubbed out and torch.load redirected to
`checkpoint`; returns the raw Transformer (weights loaded by the recipe's own load_state_dict call, strict as in the
recipe). Used instead of pysrc.export_weights.load_reference_model, whose config predates the model's
query_key_norm_gain field. `on_build(raw_model)` may modify the model before loading (e.g. looped.add_loop), and
`force_strict` overrides the recipe's load_state_dict strictness (None = keep).
"""
import importlib
import os

import torch


class _Built(Exception):
    def __init__(self, model):
        self.model = model


def load_recipe_model(recipe: str, checkpoint: str, device: torch.device, on_build=None, force_strict=None):
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    r = importlib.import_module(recipe)
    saved = (r.dist.init_process_group, r.DDP, r.torch.load, r.Transformer)
    load = torch.load

    def ddp(model, *a, **k):
        raise _Built(model)

    class T(saved[3]):
        def __init__(self, cfg):
            super().__init__(cfg)
            if on_build is not None:
                on_build(self)

        def load_state_dict(self, sd, strict=True, assign=False):
            return super().load_state_dict(sd, strict=strict if force_strict is None else force_strict, assign=assign)

    r.dist.init_process_group = lambda *a, **k: None
    r.DDP = ddp
    r.torch.load = lambda path, *a, **k: load(checkpoint, *a, map_location=device, **k)
    r.Transformer = T
    try:
        r.main()
    except _Built as b:
        return b.model
    finally:
        r.dist.init_process_group, r.DDP, r.torch.load, r.Transformer = saved
    raise RuntimeError(f'{recipe}.main() never reached DDP')
