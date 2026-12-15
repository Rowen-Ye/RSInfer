# SPDX-License-Identifier: Apache-2.0
"""CPU oracle, derived from Transformers 5.22.1 torch_recurrent_gated_delta_rule."""
from typing import Any
import torch
from kernels.qwen4_gdn import T, Weights, output, project


def gdn(x: T, w: Weights, cfg: dict[str, Any], lengths: T, conv: T, state: T,
        *, host_lengths: tuple[int, ...] | None = None) -> T:
    q, k, v, beta, decay, z = project(x, w, cfg, lengths, conv)
    ratio = v.size(1) // q.size(1)
    q = q.repeat_interleave(ratio, 1) * (q.size(-1) ** -0.5)
    k = k.repeat_interleave(ratio, 1)
    y = torch.empty_like(v)
    starts = lengths.cumsum(0) - lengths
    for t in range(max(host_lengths) if host_lengths else int(lengths.max())):
        active = torch.where(lengths > t)[0]
        idx = starts[active] + t
        prev = state[active] * decay[idx, :, None, None].exp()
        key = k[idx, :, None, :]
        delta = (v[idx].float() - (prev * key).sum(-1)) * beta[idx, :, None].float()
        updated = prev + delta.unsqueeze(-1) * key
        state.index_copy_(0, active, updated)
        y.index_copy_(0, idx, (updated * q[idx, :, None, :]).sum(-1).to(x.dtype))
    return output(y, z, w, cfg["rms_norm_eps"])
