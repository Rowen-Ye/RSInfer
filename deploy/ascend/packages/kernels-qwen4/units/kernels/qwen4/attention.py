# SPDX-License-Identifier: Apache-2.0
"""ModelSlim W8A8 reference and grouped-query attention for Qwen4."""

import torch
from torch import Tensor

from kernels.qwen4_attention import Config, Weights, qsa


def _project(x: Tensor, weight: Tensor, scale: Tensor) -> Tensor:
    rows = x.float()
    token_scale = rows.abs().amax(-1, keepdim=True) / 127
    quant = (rows / torch.where(token_scale == 0, 1.0, token_scale)).round().clamp(-127, 127)
    return ((quant @ weight.float()) * scale.float() * token_scale).to(x.dtype)


def _attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    batch, width, heads, d = q.shape
    groups = heads // k.size(2)
    query = q.transpose(1, 2).reshape(batch, k.size(2), groups * width, d)
    scores = query.float() @ k.transpose(1, 2).float().transpose(-1, -2)
    scores = scores.view(batch, heads, width, k.size(1)) * (d ** -0.5)
    probs = scores.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
    out = probs.reshape(batch, k.size(2), groups * width, k.size(1))
    values = out @ v.transpose(1, 2).float()
    return values.reshape(batch, heads, width, d).transpose(1, 2).to(q.dtype)


def attention(
    x: Tensor, w: Weights, cfg: Config, positions: Tensor, rows: Tensor, slots: Tensor,
    table: Tensor, lengths: Tensor, cache: Weights,
) -> Tensor:
    return qsa(x, w, cfg, positions, rows, slots, table, lengths, cache, _project, _attend)
