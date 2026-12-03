"""Row-invariant MoE experts for fast zip (logpile/parallel.py).

transformers' default ("eager") expert loop gathers each expert's tokens into one matrix product whose row count is
the number of tokens routed to that expert, which depends on later tokens; matrix-product kernels pick their
blocking by shape, so a token's numbers can change with tokens after it (measured: data/benchmarks/row_invariance.py).
"logpile_tiled" keeps each expert's (token, expert) pairs in stable position order and runs them in fixed tiles of
TILE rows (zero padded). A pair's tile and row inside it are set by earlier tokens only, and a fixed-shape product's
row depends only on that row's values, so a token's expert output does not depend on later tokens. Cost is close to
the eager loop (one product per active expert per TILE tokens); "batched_mm" is also row-invariant but copies the
expert weights once per (token, expert) pair.
"""

import torch
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

NAME, TILE = "logpile_tiled", 8


def _linear(x, weight, bias, transposed):
    out = x @ weight if transposed else x @ weight.T
    return out if bias is None else out + bias


def tiled_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    k, n, d = top_k_index.size(-1), hidden_states.size(0), hidden_states.size(-1)
    expert_ids = top_k_index.reshape(-1)
    weights = top_k_weights.reshape(-1)
    order = torch.sort(expert_ids, stable=True).indices  # pairs grouped by expert, token order kept
    sorted_ids = expert_ids[order].tolist()
    out = torch.zeros(n * k, d, dtype=hidden_states.dtype)
    start = 0
    while start < len(sorted_ids):
        e = sorted_ids[start]
        end = start
        while end < len(sorted_ids) and sorted_ids[end] == e:
            end += 1
        if 0 <= e < self.num_experts:
            up = self.gate_up_proj[e] if self.has_gate else self.up_proj[e]
            up_b = (self.gate_up_proj_bias[e] if self.has_gate else self.up_proj_bias[e]) if self.has_bias else None
            down, down_b = self.down_proj[e], (self.down_proj_bias[e] if self.has_bias else None)
            for t in range(start, end, TILE):
                pairs = order[t:min(t + TILE, end)]
                x = torch.zeros(TILE, d, dtype=hidden_states.dtype)
                x[:len(pairs)] = hidden_states[pairs // k]
                h = _linear(x, up, up_b, self.is_transposed)
                h = self._apply_gate(h) if self.has_gate else self.act_fn(h)
                y = _linear(h, down, down_b, self.is_transposed)
                if self.has_post_expert_norm:
                    y = self.post_expert_norm(y)
                out[pairs] = y[:len(pairs)]
        start = end
    out = out * weights.unsqueeze(-1).to(out.dtype)
    return out.view(n, k, d).sum(dim=1).to(hidden_states.dtype)


ALL_EXPERTS_FUNCTIONS.register(NAME, tiled_experts_forward)


def make_row_invariant(model):
    """Switch every MoE experts module of `model` to the tiled implementation; returns True if it has experts."""
    has = any(hasattr(m, "gate_up_proj") or hasattr(m, "up_proj") and hasattr(m, "num_experts") for m in model.modules()
              if type(m).__name__.endswith("Experts"))
    if has:
        model.set_experts_implementation(NAME)
    return has
