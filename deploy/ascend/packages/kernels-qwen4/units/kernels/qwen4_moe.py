# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 ModelSlim per-channel W4A8 expert formats.

Adapted from vllm-project/vllm-ascend 9e863d01, quantization/methods/w4a8/w4a8.py
(AscendW4A8DynamicFusedMoEMethod). Only the symmetric, expert-parallel
checkpoint layout is used here. Each rank holds all K columns of its experts.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Protocol

import torch

_ACL_FORMAT_FRACTAL_NZ = 29


class ExpertGroup(Protocol):
    size: int
    rank: int

    def reduce(self, tensor: torch.Tensor, /) -> torch.Tensor: ...


def unpack_int4(weight: torch.Tensor) -> torch.Tensor:
    """Decode signed [E, N/2, K] or [N/2, K] bytes, even output in the low nibble."""
    low = (weight << 4) >> 4
    high = weight >> 4
    return torch.stack((low, high), dim=-2).flatten(-3, -2)


def prepare_experts(w: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert one local MLP shard at load time. Leave replicated parameters untouched.

    NPU inputs must be on their final device before the NZ conversion. CPU
    tensors retain ND layout for offline inspection of the same packed words.
    """
    result = {name: value for name, value in w.items() if not name.startswith("experts.")}
    for proj, names in (("w13", ("gate_proj", "up_proj")), ("w2", ("down_proj",))):
        def merge(field: str) -> torch.Tensor:
            parts = [w[f"experts.{name}.{field}"] for name in names]
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

        weight = merge("weight")
        scale = merge("weight_scale")
        bias = merge("scale_bias")
        offset = merge("weight_offset")
        experts, packed_n, k = weight.shape
        n = 2 * packed_n
        if weight.dtype != torch.int8 or n % 8:
            raise ValueError("ModelSlim W4A8 requires packed INT8 bytes and N divisible by 8")
        if scale.shape != (experts, n, 1) or bias.shape != (experts, n, 16 if proj == "w2" else 1):
            raise ValueError(f"invalid per-channel W4A8 scale or scale_bias shape for {proj}")
        if offset.shape != scale.shape or torch.any(offset.cpu() != 0).item():
            raise ValueError("Qwen4 W4A8 requires symmetric weight offsets")
        transposed = weight.transpose(1, 2).contiguous()
        if weight.device.type == "npu":
            if k % 16 or n % 64:
                raise ValueError("A3 W4A8 NZ requires K divisible by 16 and N divisible by 64")
            # Cast the original packed bytes to FRACTAL_NZ before grouping
            # four bytes into each INT32. Reversing these steps changes C0.
            transposed = importlib.import_module("torch_npu").npu_format_cast(transposed, _ACL_FORMAT_FRACTAL_NZ)
        prefix = f"experts.{proj}"
        result[prefix + ".weight"] = transposed.view(torch.int32).contiguous()
        # Both grouped_matmul calls need [E, 1, N], with the raw FP32 scale
        # bits in the low 32 bits of an INT64. A flat [E, N] is unsafe here.
        scale = scale.transpose(1, 2).float().contiguous().cpu()
        bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        result[prefix + ".weight_scale"] = bits.to(weight.device)
        result[prefix + ".scale_bias"] = bias.float().transpose(1, 2).contiguous().sum(1)
    return result
