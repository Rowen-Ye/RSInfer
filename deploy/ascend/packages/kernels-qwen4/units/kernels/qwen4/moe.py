# Copyright 2026 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE reference after Transformers 5.22.1 modeling_qwen4_exp.py and
vllm-project/vllm-ascend 9e863d01 quantization/methods/w4a8/w4a8.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from kernels.qwen4_moe import ExpertGroup, unpack_int4


def _dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.float()
    scale = rows.abs().amax(dim=-1, keepdim=True) / 127
    q = (rows / torch.where(scale == 0, 1.0, scale)).round().clamp(-127, 127)
    return q, scale


def _linear(
    q: torch.Tensor, scale: torch.Tensor, w: Mapping[str, torch.Tensor], expert: int, name: str
) -> torch.Tensor:
    prefix = f"experts.{name}"
    weight = unpack_int4(w[prefix + ".weight"][expert]).float()
    weight_scale = w[prefix + ".weight_scale"][expert].squeeze(-1).float()
    # A3 represents each A8 operand with two signed nibbles. Subtracting 8
    # shifts the low nibble into range. ModelSlim stores the compensation
    # 8 * sum(weight * weight_scale) in one or sixteen partial sums.
    bias = w[prefix + ".scale_bias"][expert].float().sum(-1)
    return (F.linear(q - 8, weight) * weight_scale + bias) * scale


def moe(
    x: torch.Tensor, w: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], group: ExpertGroup,
) -> torch.Tensor:
    """Evaluate only the locally selected experts and add the replicated shared expert once."""
    if not x.shape[0]:
        return torch.empty_like(x)
    logits = F.linear(x, w["gate.weight"])
    probs, ids = logits.float().softmax(-1).topk(cfg["num_experts_per_tok"], dim=-1)
    if cfg.get("norm_topk_prob", True):
        probs = probs / probs.sum(-1, keepdim=True)
    probs = probs.to(x.dtype)
    local = w["experts.gate_proj.weight"].shape[0]
    if local * group.size != cfg["num_experts"]:
        raise ValueError("expert shard size does not match the communication group")
    start = group.rank * local
    routed = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(local):
        tokens, slots = torch.where(ids == start + expert)
        if not tokens.numel():
            continue
        q, scale = _dynamic_quant(x[tokens])
        gate = _linear(q, scale, w, expert, "gate_proj").to(x.dtype)
        up = _linear(q, scale, w, expert, "up_proj").to(x.dtype)
        q, scale = _dynamic_quant(F.silu(gate) * up)
        down = _linear(q, scale, w, expert, "down_proj").to(x.dtype)
        routed.index_add_(0, tokens, down.float() * probs[tokens, slots, None].float())
    routed = group.reduce(routed).to(x.dtype)
    gate = F.linear(x, w["shared_expert.gate_proj.weight"])
    shared = F.silu(gate) * F.linear(x, w["shared_expert.up_proj.weight"])
    shared = F.linear(shared, w["shared_expert.down_proj.weight"])
    return routed + shared * F.linear(x, w["shared_expert_gate.weight"]).sigmoid()
