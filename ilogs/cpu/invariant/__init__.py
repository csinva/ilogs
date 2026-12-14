"""Shape-invariant CPU forward: a full N-token forward gives, row for row, bitwise the logits of N one-token decode
steps with a KV cache, so zip can score a whole input with one prefill while unzip decodes token by token.

make_shape_invariant(model) patches a loaded fp32 Hugging Face causal LM in place (batch size 1, no padding):
  * every nn.Linear / transformers Conv1D (incl. lm_head) -> ops.gemm, a fixed-order fma chain per output element
  * attention -> ops.attention (registered as attn_implementation "ilogs_invariant"): per query row, fixed-order
    dot products, softmax and value sum over exactly that row's keys
  * Qwen3.5 Gated DeltaNet -> causal conv1d + silu (ops.conv1d) and the recurrent gated delta rule (ops.gdn) for
    prefill and decode alike, instead of torch's chunked prefill / recurrent decode pair
  * RMSNorm (plain, 1 + w, gated) and LayerNorm -> ops.norm; silu / gelu(tanh) / sigmoid / softplus -> ops.act
    (torch's vectorised elementwise and row-reduction kernels change results with the tensor size and thread split)
  * rotary cos/sin -> rows of a table built in fixed 4096-position blocks on one thread, looked up by position
See tests/test_invariant.py for the bitwise check and data/benchmarks/invariant_cpu.py for timing.
"""
import types

import torch
from torch import nn

from ilogs.cpu.invariant import ops

ATTN = "ilogs_invariant"


def _linear_forward(self, x):
    return self._inv_fn(x)


def _patch_linears(model):
    from transformers.pytorch_utils import Conv1D

    n = 0
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            mod._inv_P, mod._inv_N, _ = ops.pack(mod.weight, nk=True)
        elif isinstance(mod, Conv1D):
            mod._inv_P, mod._inv_N, _ = ops.pack(mod.weight, nk=False)
        else:
            continue
        mod._inv_fn = ops.linear_fn(mod._inv_P, mod._inv_N, mod.bias)
        mod.forward = types.MethodType(_linear_forward, mod)
        n += 1
    return n


def _attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, sliding_window=None, **kwargs):
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    return ops.attention(query, key, value, scaling, window=sliding_window or 0), None


def _no_mask(*args, **kwargs):
    return None


def _register_attention():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface.register(ATTN, _attention)
    AttentionMaskInterface.register(ATTN, _no_mask)


def _set_attention(model):
    _register_attention()
    for mod in model.modules():
        cfg = getattr(mod, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = ATTN
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        if cfg is not None:
            cfg._attn_implementation = ATTN


def _norm_forward(self, x):
    return ops.norm(x, self.weight, getattr(self, "bias", None), self._inv_eps, add_one=self._inv_add_one,
                    layer=self._inv_layer)


def _gated_norm_forward(self, x, gate):
    return ops.norm(x, self.weight, None, self._inv_eps, gate=gate.float())


def _patch_norms(model):
    import inspect

    n = 0
    for mod in model.modules():
        name = type(mod).__name__
        if isinstance(mod, nn.LayerNorm):
            mod._inv_eps, mod._inv_add_one, mod._inv_layer = mod.eps, False, True
            mod.forward = types.MethodType(_norm_forward, mod)
        elif "RMSNorm" in name:
            eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
            if eps is None or getattr(mod, "weight", None) is None:
                raise NotImplementedError(f"unsupported norm {name}")
            if "Gated" in name:
                if getattr(mod, "activation", "silu") not in ("silu", "swish"):
                    raise NotImplementedError(f"unsupported gate activation in {name}")
                mod._inv_eps = eps
                mod.forward = types.MethodType(_gated_norm_forward, mod)
            else:
                src = inspect.getsource(type(mod).forward)
                mod._inv_eps, mod._inv_layer = eps, False
                mod._inv_add_one = "1.0 + self.weight" in src or "1 + self.weight" in src
                mod.forward = types.MethodType(_norm_forward, mod)
        else:
            continue
        n += 1
    return n


_ACT_KINDS = {"SiLUActivation": "silu", "SiLU": "silu", "NewGELUActivation": "gelu_tanh", "GELUTanh": "gelu_tanh",
              "PytorchGELUTanh": "gelu_tanh", "Sigmoid": "sigmoid"}


def _patch_acts(model):
    n = 0
    for mod in model.modules():
        kind = _ACT_KINDS.get(type(mod).__name__)
        if type(mod).__name__ == "GELUActivation" or (isinstance(mod, nn.GELU) and mod.approximate == "none"):
            raise NotImplementedError("erf GELU is not ported yet")
        if kind:
            mod.forward = types.MethodType(lambda self, x, _k=kind: ops.act(x, _k), mod)
            n += 1
    return n


BLOCK = 4096


def _rotary_forward(self, x, position_ids):
    pid = position_ids
    if pid.dim() == 3:  # (3, B, T) multimodal rope: text-only positions have all three equal
        if not bool((pid == pid[:1]).all()):
            raise NotImplementedError("multimodal (non-text) rope positions")
        pid = pid[0]
    if pid.shape[0] != 1:
        raise ValueError("batch size 1 only")
    pos = pid[0].long()
    need = int(pos.max()) // BLOCK + 1
    while len(self._inv_blocks) < need:
        b = len(self._inv_blocks)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            ids = torch.arange(b * BLOCK, (b + 1) * BLOCK)[None]
            cos, sin = self._inv_orig_forward(torch.zeros(1, dtype=torch.float32), ids)
        finally:
            torch.set_num_threads(threads)
        self._inv_blocks.append((cos[0].float().clone(), sin[0].float().clone()))
        self._inv_cos = torch.cat([c for c, _ in self._inv_blocks])
        self._inv_sin = torch.cat([s for _, s in self._inv_blocks])
    return self._inv_cos[pos][None].to(x.dtype), self._inv_sin[pos][None].to(x.dtype)


def _patch_rotary(model):
    n = 0
    for mod in model.modules():
        name = type(mod).__name__
        if name.endswith("RotaryEmbedding") and "Vision" not in name and hasattr(mod, "inv_freq"):
            if "dynamic" in str(getattr(mod, "rope_type", "default")):
                raise NotImplementedError("dynamic rope rescales with the sequence length")
            mod._inv_orig_forward, mod._inv_blocks = mod.forward, []
            mod.forward = types.MethodType(_rotary_forward, mod)
            n += 1
    return n


def _qwen3_5_attention_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, _attention)
    attn_output, _ = attention(self, query_states, key_states, value_states, attention_mask, dropout=0.0,
                               scaling=self.scaling, **kwargs)
    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = attn_output * ops.act(gate, "sigmoid")
    return self.o_proj(attn_output), None


def _patch_gated_attention(model):
    n = 0
    for mod in model.modules():
        if type(mod).__name__ in ("Qwen3_5Attention", "Qwen3NextAttention"):
            mod.forward = types.MethodType(_qwen3_5_attention_forward, mod)
            n += 1
    return n


def _gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    B, T, _ = hidden_states.shape
    if B != 1 or (attention_mask is not None and not bool(attention_mask.all())):
        raise ValueError("shape-invariant Gated DeltaNet supports batch size 1 without padding")
    mixed = self.in_proj_qkv(hidden_states)[0]  # [T, conv_dim]
    z = self.in_proj_z(hidden_states)
    b = self.in_proj_b(hidden_states)[0]
    a = self.in_proj_a(hidden_states)[0]
    x_cf = mixed.transpose(0, 1)  # [conv_dim, T] view
    if cache is not None:
        full = cache.update_conv_state(x_cf[None], self.layer_idx, conv_kernel_size=self.conv_kernel_size)[0]
        state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
    else:
        full, state = x_cf, None
    conv = ops.conv1d(full, self.conv1d.weight, T, silu=self.activation in ("silu", "swish"))  # [T, conv_dim]
    beta = ops.act(b, "sigmoid")
    g = self._inv_negA * ops.act(a.float() + self.dt_bias, "softplus")
    if state is None:
        state = torch.zeros((1, self.num_v_heads, self.head_k_dim, self.head_v_dim), dtype=torch.float32)
    work = state[0] if state.is_contiguous() else state[0].contiguous()
    core = ops.gdn(conv, 0, self.key_dim, 2 * self.key_dim, self.num_k_heads, self.num_v_heads, self.head_k_dim,
                   self.head_v_dim, g, beta, work)  # [T, Hv, dv]; work updated in place
    if cache is not None:
        cache.update_recurrent_state(work[None], self.layer_idx)
    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(B, T, -1))


def _patch_gdn(model):
    n = 0
    for mod in model.modules():
        if type(mod).__name__.endswith("GatedDeltaNet"):
            with torch.no_grad():
                mod._inv_negA = -mod.A_log.float().exp()
            mod.forward = types.MethodType(_gdn_forward, mod)
            n += 1
    return n


PATCHES = {"linear": _patch_linears, "gated_deltanet": _patch_gdn, "norm": _patch_norms, "activation": _patch_acts,
           "rotary": _patch_rotary, "gated_attention": _patch_gated_attention, "attention": None}


def make_shape_invariant(model, skip=()):
    """Patch `model` (fp32, CPU, eval) in place; returns how many modules of each kind were patched.
    `skip` names patch groups (keys of PATCHES) to leave stock, for ablations only."""
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("shape-invariant kernels are fp32 only")
    if hasattr(model, "_ilogs_shape_invariant"):  # already patched (e.g. a second codec on the same model)
        return model._ilogs_shape_invariant
    counts = {k: f(model) for k, f in PATCHES.items() if f is not None and k not in skip}
    if "attention" not in skip:
        _set_attention(model)
    model._ilogs_shape_invariant = counts
    return counts
