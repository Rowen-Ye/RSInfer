# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: 2026 Huawei Technologies Co., Ltd.
"""Reference for Qwen4 PLE and hyper-connections.

Adapted from vllm@2d1ba6fb models/qwen4_exp/{common/hyperconnection,
amd/ple_layer}.py and vllm-ascend@9e863d01 models/qwen4_exp/ops.py.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from kernels.qwen4_ple import Config, Weights, host_embedding, pack_context, ple_gate


def _norm(x: Tensor, weight: Tensor, hidden: int, eps: float) -> Tensor:
    groups = x.float().unflatten(-1, (-1, hidden))
    unit = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + eps)
    return (unit.flatten(1) * (1 + weight.float())).to(x.dtype)


def hc(x: Tensor, w: Weights, cfg: Config) -> tuple[Tensor, Tensor | None]:
    """Return the mixed streams and final FP32 injection factors, if present."""
    channels, hidden = int(cfg["hc_count"]), int(cfg["hidden_size"])
    z = _norm(x, w["hc_norm.weight"], hidden, float(cfg["rms_norm_eps"]))
    low = F.linear(z, w["input_mix_weight_down.weight"])
    gate = F.linear(F.silu(low.float() / channels).to(x.dtype), w["input_mix_weight_up.weight"])
    mixed = (z.float() * gate.float().sigmoid()).unflatten(-1, (channels, hidden)).mean(1)
    inject = w.get("block_inject_weight.weight")
    factors = None if inject is None else 2 * torch.sigmoid(F.linear(z, inject).float() / channels)
    return mixed.to(x.dtype), factors


def ple(
    x: Tensor, ids: Tensor, w: Weights, cfg: Config, starts: Tensor,
    lengths: Tensor, history: Tensor, conv: Tensor,
) -> Tensor:
    """Apply PLE without the outer residual and advance both request histories."""
    if x.shape[0] == 0:
        return torch.empty_like(x)
    embedding, tail = host_embedding(ids, w, cfg, starts, lengths, history, x.dtype)
    gated, normalized = ple_gate(x, embedding, w, cfg, _norm)
    packed, positions, next_conv = pack_context(normalized, conv, starts, lengths)
    # Every retained window is fully inside one request's prefix + chunk.
    y = F.conv1d(packed.T.unsqueeze(0), w["conv1d.weight"],
                 dilation=int(cfg["ngram_size"]), groups=x.shape[1])
    active = y.squeeze(0).T.index_select(0, positions - conv.shape[1])
    out = gated + F.silu(active)
    conv.copy_(next_conv)
    history.copy_(tail)
    return out
