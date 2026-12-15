# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 W8A8 and CANN fused inference attention on A3.

Adapted from vllm-project/vllm-ascend 9e863d01, quantization/methods/
w8a8/w8a8_dynamic.py and attention/attention_v1.py. The RSInfer slot table
is already resolved to physical token offsets. Feed FIA gathered BF16 K/V
with a per-row mask, independent of the allocator's physical page size.
"""
import importlib

import torch
from torch import Tensor

from kernels.qwen4_attention import Config, Weights, qsa


def attention(
    x: Tensor, w: Weights, cfg: Config, positions: Tensor, rows: Tensor, slots: Tensor,
    table: Tensor, lengths: Tensor, cache: Weights,
) -> Tensor:
    npu = importlib.import_module("torch_npu")
    if x.dtype != torch.bfloat16:
        raise ValueError("Qwen4 A3 QSA requires BF16 activations")

    def project(data: Tensor, weight: Tensor, scale: Tensor) -> Tensor:
        quant, token_scale = npu.npu_dynamic_quant(data.contiguous(), dst_type=torch.int8)
        return npu.npu_quant_matmul(
            quant, weight, scale, pertoken_scale=token_scale, output_dtype=data.dtype,
        )

    def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        # FIA uses True for excluded positions. The explicit mask includes the
        # causal boundary, padding and any unavailable compression groups.
        out, _ = npu.npu_fused_infer_attention_score(
            query=q.transpose(1, 2).contiguous(),
            key=k.transpose(1, 2).contiguous(),
            value=v.transpose(1, 2).contiguous(),
            input_layout="BNSD", num_heads=q.size(2), num_key_value_heads=k.size(2),
            atten_mask=(~mask).unsqueeze(1).contiguous(), sparse_mode=0, scale=q.size(-1) ** -0.5,
        )
        return out.transpose(1, 2)

    return qsa(x, w, cfg, positions, rows, slots, table, lengths, cache, project, attend)
