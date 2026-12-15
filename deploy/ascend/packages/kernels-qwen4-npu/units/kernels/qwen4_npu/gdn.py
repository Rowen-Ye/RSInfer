# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Adapted from vllm-ascend 9e863d01 attention/gdn.py, direct CANN TND calls."""
from importlib import import_module
from typing import Any
import torch
from kernels.qwen4_gdn import T, Weights, output, project


def gdn(x: T, w: Weights, cfg: dict[str, Any], lengths: T, conv: T, state: T,
        *, decode_window: bool = False) -> T:
    npu = import_module("torch_npu")
    q, k, v, beta, decay, z = project(x, w, cfg, lengths, conv, decode_window=decode_window)
    q, k = q.bfloat16().contiguous(), k.bfloat16().contiguous()
    seq = lengths.int().contiguous()
    scale = q.size(-1) ** -0.5
    if len(lengths) == x.size(0):
        # The 2.10.0.post7 operator accepts BF16 state, in [N,Hv,Dv,Dk] order.
        recurrent = getattr(npu, "npu_recurrent_gated_delta_rule", None)
        if recurrent is None:
            recurrent = import_module("fla_npu.ops.ascendc").recurrent_gated_delta_rule
        indices = torch.arange(len(lengths), device=x.device, dtype=torch.int32)
        working = state.bfloat16().contiguous()
        y = recurrent(q, k, v, working, beta=beta, g=decay, scale=scale,
                      actual_seq_lengths=seq, ssm_state_indices=indices)
        state.copy_(working)
    else:
        y, final = npu.npu_chunk_gated_delta_rule(
            q, k, v, beta=beta, initial_state=state.bfloat16().contiguous(),
            actual_seq_lengths=seq, scale=scale, g=decay)
        state.copy_(final)
    return output(y, z, w, cfg["rms_norm_eps"])
