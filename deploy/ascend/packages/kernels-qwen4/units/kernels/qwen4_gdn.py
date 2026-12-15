# SPDX-License-Identifier: Apache-2.0
"""Packed Qwen GDN projection and causal windows, adapted from Transformers 5.22.1
modeling_qwen4_exp.Qwen4ExpTextGatedDeltaNet and vLLM Ascend 9e863d01 attention/gdn.py.
"""
from typing import Any
import torch
import torch.nn.functional as F

type T = torch.Tensor
type Weights = dict[str, T]


def project(x: T, w: Weights, c: dict[str, Any], lengths: T, conv: T, *,
            decode_window: bool = False, normalize_qk: bool = True) -> tuple[T, T, T, T, T, T]:
    """Left-pad each row with its own history. The tail can include old tokens on a short step."""
    n, width, channels = conv.shape
    qkv = F.linear(x, w["in_proj_qkv.weight"])
    if decode_window and x.size(0) == n == len(lengths):
        # The batch contract gives every lane at least one token. Equal row and
        # token counts prove a one-token step without reading NPU lengths on host.
        windows = torch.cat((conv, qkv.unsqueeze(1)), dim=1)
        conv.copy_(windows[:, 1:])
    else:
        row = torch.repeat_interleave(torch.arange(n, device=x.device), lengths, output_size=x.size(0))
        ends = lengths.cumsum(0)
        old = (ends - lengths + torch.arange(n, device=x.device) * width)[:, None]
        taps = torch.arange(width + 1, device=x.device)
        bank = x.new_empty((x.size(0) + n * width, channels))
        bank.index_copy_(0, (old + taps[:-1]).flatten(), conv.flatten(0, 1))
        current = torch.arange(x.size(0), device=x.device) + (row + 1) * width
        bank.index_copy_(0, current, qkv)
        windows = bank[current[:, None] + taps - width]
        conv.copy_(bank[old + lengths[:, None] + taps[:-1]])
    filt = w["conv1d.weight"][:, 0].t()
    qkv = F.silu((windows.float() * filt.float()).sum(dim=1).to(x.dtype))
    kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
    keys, values = c["linear_num_key_heads"] * kd, c["linear_num_value_heads"] * vd
    q, k, v = qkv.split([keys, keys, values], -1)

    def norm(a: T) -> T:
        a = a.reshape(-1, keys // kd, kd)
        if not normalize_qk:
            return a
        a = a.float()
        return a * torch.rsqrt(a.square().sum(-1, keepdim=True) + 1e-6)

    z = F.linear(x, w["in_proj_z.weight"]).view(-1, values // vd, vd)
    beta = torch.sigmoid(F.linear(x, w["in_proj_b.weight"]))
    a = F.linear(x, w["in_proj_a.weight"]).float()
    decay = -w["A_log"].float().exp() * F.softplus(a + w["dt_bias"].float())
    return norm(q), norm(k), v.reshape(-1, values // vd, vd).contiguous(), beta, decay, z


def output(y: T, z: T, w: Weights, eps: float) -> T:
    # Gated norm uses the scale itself, unlike the (1 + scale) of the HC norms.
    y = y.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    gated = (y.to(z.dtype) * w["norm.weight"]) * torch.sigmoid(z.float())
    weight = w["out_proj.weight"]
    return F.linear(gated.flatten(1).to(z.dtype).to(weight.dtype), weight)
