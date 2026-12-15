# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# Copyright 2023 The vLLM team.
# Copyright 2023 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend A3 Qwen4 W4A8 MoE on replicated rows and contiguous expert shards.

Adapted from vllm-project/vllm-ascend 9e863d01, ops/fused_moe/{router/
fused_topk_router,token_dispatcher,moe_mlp}.py and quantization/methods/
w4a8/w4a8.py. This is the native torch_npu two-GMM path with SwiGLU.
The replicated shared expert follows vLLM 2d1ba6fb qwen3_next.py.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from kernels.qwen4_moe import ExpertGroup


def moe(
    x: torch.Tensor, w: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], group: ExpertGroup,
) -> torch.Tensor:
    """Route replicated tokens locally, then reduce only the routed output."""
    if not x.shape[0]:
        return torch.empty_like(x)
    npu = importlib.import_module("torch_npu")
    local = w["experts.w13.weight"].shape[0]
    if local * group.size != cfg["num_experts"]:
        raise ValueError("expert shard size does not match the communication group")
    start = group.rank * local
    end = start + local
    probs, ids, _ = npu.npu_moe_gating_top_k(
        F.linear(x, w["gate.weight"]),
        k=cfg["num_experts_per_tok"], k_group=1, group_count=1, group_select_mode=1,
        renorm=int(cfg.get("norm_topk_prob", True)), norm_type=0, out_flag=False,
        routed_scaling_factor=1.0, eps=1e-20, bias=None,
    )
    if group.size > 1:
        local_mask = (ids >= start) & (ids < end)
        probs = probs.masked_fill(~local_mask, 0.0)
        # GMM counts must cover M, and unpermute requires a full permutation.
        # Give zero-probability routes a valid local row rather than an undefined tail.
        ids = ids.masked_fill(~local_mask, start)
    # mode 1 dynamically quantizes rows as they are dispatched. Use counts
    # (not cumulative offsets) throughout both calls to grouped_matmul.
    rows, indices, counts, scales = npu.npu_moe_init_routing_v2(
        x, ids, active_num=ids.numel(), expert_num=cfg["num_experts"],
        expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[start, end], quant_mode=1,
    )
    counts = counts.to(torch.int64)

    def gmm(q: torch.Tensor, scale: torch.Tensor, proj: str) -> torch.Tensor:
        prefix = f"experts.{proj}"
        return npu.npu_grouped_matmul(
            x=[q], weight=[w[prefix + ".weight"]], scale=[w[prefix + ".weight_scale"]],
            bias=[w[prefix + ".scale_bias"]], per_token_scale=[scale],
            split_item=2, group_type=0, group_list=counts, group_list_type=1,
            output_dtype=torch.bfloat16,
        )[0]

    gate_up = gmm(rows, scales, "w13")
    hidden, hidden_scale = npu.npu_dynamic_quant(npu.npu_swiglu(gate_up), dst_type=torch.int8)
    down = gmm(hidden, hidden_scale, "w2")
    routed = npu.npu_moe_token_unpermute(
        permuted_tokens=down, sorted_indices=indices, probs=probs.to(down.dtype),
    )
    if group.size > 1:
        routed = group.reduce(routed.float()).to(x.dtype)
    gate = F.linear(x, w["shared_expert.gate_proj.weight"])
    up = F.linear(x, w["shared_expert.up_proj.weight"])
    shared = F.linear(npu.npu_swiglu(torch.cat((gate, up), -1)), w["shared_expert.down_proj.weight"])
    return routed + shared * F.linear(x, w["shared_expert_gate.weight"]).sigmoid()
