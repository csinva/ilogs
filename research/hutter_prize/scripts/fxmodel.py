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


def load_recipe_model(recipe: str, checkpoint: str, device: torch.device, on_build=None, force_strict=None, cfg_fn=None):
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    r = importlib.import_module(recipe)
    saved = (r.dist.init_process_group, r.DDP, r.torch.load, r.Transformer)
    load = torch.load

    def ddp(model, *a, **k):
        raise _Built(model)

    class T(saved[3]):
        def __init__(self, cfg):
            if cfg_fn is not None:
                cfg = cfg_fn(cfg)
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


class _Cfg(Exception):
    def __init__(self, cfg):
        self.cfg = cfg


def recipe_config(recipe: str):
    """the TransformerConfig a recipe's main() builds (captured at Transformer construction; nothing is trained)"""
    os.environ.setdefault('LOCAL_RANK', '0')
    os.environ.setdefault('WORLD_SIZE', '1')
    r = importlib.import_module(recipe)
    saved = (r.dist.init_process_group, r.Transformer)

    def grab(cfg):
        raise _Cfg(cfg)
    r.dist.init_process_group = lambda *a, **k: None
    r.Transformer = grab
    try:
        r.main()
    except _Cfg as c:
        return c.cfg
    finally:
        r.dist.init_process_group, r.Transformer = saved
    raise RuntimeError(f'{recipe}.main() never built a Transformer')


def quant_cfg_fn(sets):
    """cfg_fn for load_recipe_model from 'field=expr' strings, evaluated with Q (Quantization), MQ (MatmulQuantization),
    W4 / W8 (15 / 255-level weights), WL(L) (L-level weights, e.g. WL(7) = 3-bit codes -3..3), A8 (256-level activations), torch and cfg (the recipe's config) in scope.
    An expression that uses WT(L, **opts) or TQ (qat_levels: L-level weights with code = round(w / s) for every L, incl.
    ternary WT(3), and straight-through / scale options) also installs the qat_levels quantizer"""
    import dataclasses
    from pysrc.model import MatmulQuantization
    from pysrc.quantization import Quantization
    W4 = Quantization(buckets=15, block_size=None, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32,
                      scale_init='scaled_max', epsilon=None)
    W8 = dataclasses.replace(W4, buckets=255)
    A8 = Quantization(buckets=256, block_size=None, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32,
                      scale_init='scaled_mean', epsilon=None)

    def fn(cfg):
        env = dict(Q=Quantization, MQ=MatmulQuantization, W4=W4, W8=W8, A8=A8, torch=torch, cfg=cfg,
                   WL=lambda L: dataclasses.replace(W4, buckets=L))
        if any('WT(' in kv or 'TQ(' in kv for kv in sets):
            import qat_levels
            qat_levels.install()
            env.update(WT=qat_levels.WT, TQ=qat_levels.TQ)
        return dataclasses.replace(cfg, **{k: eval(v, env) for k, _, v in (kv.partition('=') for kv in sets)})
    return fn
