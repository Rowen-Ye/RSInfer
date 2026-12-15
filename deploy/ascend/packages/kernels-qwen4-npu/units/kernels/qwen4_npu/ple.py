# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# SPDX-FileCopyrightText: 2026 Huawei Technologies Co., Ltd.
"""Qwen4 Ascend eager PLE and hyper-connections.

Adapted from vllm-ascend@9e863d01 models/qwen4_exp/{hc_fused,ops}.py
and ops/triton_ple.py. The fixed-tap loop uses ATen operations on the NPU.
"""

from functools import cache
from importlib import import_module

import torch
import torch.nn.functional as F
from torch import Tensor

from kernels.qwen4_ple import Config, Weights, host_embedding, pack_context, ple_gate


@cache
def _has_text_gr() -> bool:
    """Import the optional CANN extension once. Only registration is optional."""
    try:
        import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
        return hasattr(torch.ops.cann_ops_transformer, "text_gated_residual")
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


def _norm(x: Tensor, weight: Tensor, hidden: int, eps: float) -> Tensor:
    # The affine differs across HC streams. Apply it after the native RMS
    # reduction, retaining FP32 until the complete Gemma norm is rounded.
    groups = x.float().reshape(-1, hidden)
    unit, _ = import_module("torch_npu").npu_rms_norm(groups, groups.new_ones(hidden), epsilon=eps)
    return (unit.reshape_as(x) * (1 + weight.float())).to(x.dtype)


def hc(x: Tensor, w: Weights, cfg: Config) -> tuple[Tensor, Tensor | None]:
    channels, hidden = int(cfg["hc_count"]), int(cfg["hidden_size"])
    eps = float(cfg["rms_norm_eps"])
    down = w["input_mix_weight_down.weight"]
    up = w["input_mix_weight_up.weight"]
    inject = w.get("block_inject_weight.weight")
    if x.shape[0] == 0:
        factors = None if inject is None else x.new_empty((0, channels), dtype=torch.float32)
        return x.new_empty((0, hidden)), factors
    if _has_text_gr():
        result = torch.ops.cann_ops_transformer.text_gated_residual(
            x.unsqueeze(0), down, up, w_gate=inject, channels=channels,
            gamma=w["hc_norm.weight"].float().contiguous(), eps=eps, need_backward=False,
        )
        factors = None if inject is None else result[1].squeeze(0).float()
        return result[0].squeeze(0), factors

    z = _norm(x, w["hc_norm.weight"], hidden, eps)
    low = F.silu(F.linear(z, down).float() / channels).to(x.dtype)
    gate = torch.sigmoid(F.linear(low, up).float())
    mixed = (z.float() * gate).reshape(-1, channels, hidden).mean(1)
    factors = None if inject is None else 2 * torch.sigmoid(F.linear(z, inject).float() / channels)
    return mixed.to(x.dtype), factors


def _short_conv(
    normalized: Tensor, weight: Tensor, dilation: int, conv: Tensor,
    starts: Tensor, lengths: Tensor,
) -> tuple[Tensor, Tensor]:
    """Accumulate in FP32, rounding the convolution before SiLU as in CANN."""
    packed, positions, next_conv = pack_context(normalized, conv, starts, lengths)
    first = positions - conv.shape[1]
    total = torch.zeros_like(normalized, dtype=torch.float32)
    taps = weight.squeeze(1).T.contiguous().float()
    for i in range(taps.shape[0]):
        source = packed.index_select(0, first + i * dilation)
        total.addcmul_(source.float(), taps[i])
    return F.silu(total.to(normalized.dtype)), next_conv


def ple(
    x: Tensor, ids: Tensor, w: Weights, cfg: Config, starts: Tensor,
    lengths: Tensor, history: Tensor, conv: Tensor,
) -> Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(x)
    embedding, tail = host_embedding(ids, w, cfg, starts, lengths, history, x.dtype)
    gated, normalized = ple_gate(x, embedding, w, cfg, _norm)
    activated, next_conv = _short_conv(
        normalized, w["conv1d.weight"], int(cfg["ngram_size"]), conv, starts, lengths,
    )
    out = gated + activated
    conv.copy_(next_conv)
    history.copy_(tail)
    return out
