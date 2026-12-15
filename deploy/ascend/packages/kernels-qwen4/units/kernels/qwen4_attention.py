# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project, Huawei Technologies Co., Ltd.
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team.
"""Text QSA layout, partial RoPE and compressed block selection.

Adapted from vLLM 2d1ba6fb qwen4_exp/{nvidia/qsa,nvidia/qsa_indexer},
vLLM-Ascend 9e863d01 qwen4_exp/qsa and Transformers 5.22.1
modeling_qwen4_exp.Qwen4ExpTextQSAIndexer. RSInfer uses a flat slot table,
so the index cache holds raw keys, including incomplete compression groups.
"""
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

type Weights = Mapping[str, Tensor]
type Config = Mapping[str, Any]
type Project = Callable[[Tensor, Tensor, Tensor], Tensor]
type Attend = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def prepare_attention(w: Weights) -> dict[str, Tensor]:
    """Pack TP-local Q/gate, K, V and the replicated indexer into one W8A8 GEMM."""
    names = ("q_proj.", "k_proj.", "v_proj.", "indexer.index_qk_proj.")
    out = {k: v for k, v in w.items() if not k.startswith(names)}
    for name in names:
        weight = w[name + "weight"]
        shape = (weight.size(0), 1)
        if weight.dtype != torch.int8 or w[name + "weight_scale"].shape != shape:
            raise ValueError(f"QSA requires INT8 {name}weight with one scale per output channel")
        offset = w[name + "weight_offset"]
        if offset.shape != shape or torch.any(offset.cpu() != 0).item():
            raise ValueError(f"QSA requires symmetric W8A8 offsets for {name}weight")
    out["qkv_index.weight"] = torch.cat([w[n + "weight"] for n in names]).t().contiguous()
    scales = torch.cat([w[n + "weight_scale"] for n in names])
    out["qkv_index.weight_scale"] = scales.flatten().to(w["o_proj.weight"].dtype)
    return out


def _angles(pos: Tensor, inv: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    # Text has identical t/h/w positions, so interleaved mRoPE reduces to Neox RoPE.
    phase = pos.float()[:, None, None] * inv
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _norm_rope(x: Tensor, gamma: Tensor, eps: float, angles: tuple[Tensor, Tensor]) -> Tensor:
    y = F.rms_norm(x.float(), (x.size(-1),), 1.0 + gamma.float(), eps).to(x.dtype)
    cos, sin = angles
    half = cos.size(-1)
    left, right = y[..., :half], y[..., half:2 * half]
    return torch.cat((left * cos - right * sin, left * sin + right * cos, y[..., 2 * half:]), -1)


def _gather(cache: Tensor, indices: Tensor) -> Tensor:
    return cache.index_select(0, indices.flatten()).view(*indices.shape, *cache.shape[1:])


def _pad(q: Tensor, batch: int, width: int, dest: Tensor) -> Tensor:
    padded = q.new_zeros((batch * width, *q.shape[1:]))
    padded.index_copy_(0, dest, q)
    return padded.view(batch, width, *q.shape[1:])


def _select(
    iq: Tensor, raw: Tensor, table: Tensor, positions: Tensor, dest: Tensor,
    width: int, ratio: int, budget: int, gamma: Tensor, eps: float, inv: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return local token offsets and validity, including the unpooled causal tail."""
    batch, length = table.shape
    groups, d = length // ratio, iq.size(-1)
    ids = torch.arange(groups, device=iq.device)
    keys = _gather(raw, table[:, :groups * ratio]).view(batch, groups, ratio, d)
    pooled = keys.mean(2, dtype=torch.float32).to(iq.dtype).unsqueeze(2)
    pooled = _norm_rope(pooled, gamma, eps, _angles(ids * ratio, inv, iq.dtype))
    # Keep the keys per request. Expanding them across all its queries is quadratic.
    padded = _pad(iq, batch, width, dest).flatten(1, 2)
    scores = torch.bmm(padded.float(), pooled.squeeze(2).float().transpose(1, 2))
    scores = scores.view(batch * width, iq.size(1), groups).index_select(0, dest)
    scores = scores.relu().sum(1) * (d ** -0.5)
    complete = (positions[:, None] + 1) // ratio
    scores.masked_fill_(ids >= complete, -torch.inf)
    blocks = scores.topk(budget // ratio, dim=1).indices
    offsets = torch.arange(ratio, device=iq.device)
    full = (blocks[:, :, None] * ratio + offsets).flatten(1)
    tail = complete * ratio + offsets[:-1]
    valid = torch.cat((full < complete * ratio, tail <= positions[:, None]), 1)
    return torch.cat((full, tail), 1).masked_fill(~valid, 0), valid


def _sparse(
    attend: Attend, q: Tensor, cache: Weights, table: Tensor, rows: Tensor, selected: Tensor, valid: Tensor,
) -> Tensor:
    """Gather only selected slots, bounding K/V scratch per tile across the packed batch."""
    slots = table.flatten().index_select(0, (rows[:, None] * table.size(1) + selected).flatten())
    slots = slots.view_as(selected)
    bytes_per_query = 2 * slots.size(1) * cache["k"][0].numel() * q.element_size()
    tile = max(1, (128 << 20) // bytes_per_query)
    result = torch.empty_like(q)
    for start in range(0, q.size(0), tile):
        chunk = slice(start, start + tile)
        k, v = _gather(cache["k"], slots[chunk]), _gather(cache["v"], slots[chunk])
        result[chunk] = attend(q[chunk, None], k, v, valid[chunk, None]).squeeze(1)
    return result


def qsa(
    x: Tensor, w: Weights, cfg: Config, positions: Tensor, rows: Tensor, slots: Tensor,
    table: Tensor, lengths: Tensor, cache: Weights, project: Project, attend: Attend,
) -> Tensor:
    """Append the packed batch, then attend to the causal subset of each paged row."""
    tokens = x.size(0)
    if tokens == 0:
        return torch.empty_like(x)
    batch, length = table.shape
    heads, kv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    ih, dim = cfg["indexer_n_heads"], cfg["indexer_head_dim"]
    ratio, budget = cfg["indexer_compress_ratio"], cfg["indexer_budget"]
    eps = cfg["rms_norm_eps"]
    rope = cfg["rope_parameters"]
    rotary = int(d * rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    if cfg["indexer_kv_heads"] != 1:
        raise ValueError("Qwen4 QSA requires indexer_kv_heads=1")
    if ratio < 1 or budget < 1 or budget % ratio or heads % kv:
        raise ValueError("QSA requires whole compression groups and whole GQA head groups")
    if not 0 < rotary <= min(d, dim) or rotary % 2 or rope.get("rope_type", "default") != "default":
        raise ValueError("QSA requires default partial RoPE fitting both main and index heads")
    if cfg.get("attention_bias", False) or cfg.get("output_gate_type", "sigmoid") != "sigmoid":
        raise ValueError("QSA requires bias-free projections and a sigmoid gate")

    if "qkv_index.weight" not in w:
        w = prepare_attention(w)
    packed = project(x, w["qkv_index.weight"], w["qkv_index.weight_scale"])
    q_gate, k, v, iq, ik = packed.split((2 * heads * d, kv * d, kv * d, ih * dim, dim), -1)
    q, gate = q_gate.view(tokens, heads, 2 * d).chunk(2, -1)
    inv = 1.0 / (rope["rope_theta"] ** (torch.arange(0, rotary, 2, device=x.device).float() / rotary))
    angles = _angles(positions, inv, x.dtype)
    q = _norm_rope(q, w["q_norm.weight"], eps, angles)
    k = _norm_rope(k.view(tokens, kv, d), w["k_norm.weight"], eps, angles)
    cache["k"].index_copy_(0, slots, k)
    cache["v"].index_copy_(0, slots, v.view(tokens, kv, d))
    cache["index_k"].index_copy_(0, slots, ik.view(tokens, 1, dim))

    # New tokens are the suffix of each active row. Place the latest token at
    # column zero, so decode needs only one column even with unequal histories.
    width = min(length, tokens - batch + 1)
    dest = rows * width + lengths.index_select(0, rows) - 1 - positions
    cols = torch.arange(length, device=x.device)
    # Padding may point to uninitialized data, including NaNs in reserved slot 0.
    table = torch.where(cols < lengths[:, None], table, table[:, :1])
    if length // ratio <= budget // ratio:
        padded = _pad(q, batch, width, dest)
        visible = lengths[:, None] - torch.arange(width, device=x.device)
        allowed = cols < visible.clamp_min(1).unsqueeze(2)
        output = attend(padded, _gather(cache["k"], table), _gather(cache["v"], table), allowed)
        values = output.flatten(0, 1).index_select(0, dest)
    else:
        iq = _norm_rope(iq.view(tokens, ih, dim), w["indexer.q_layernorm.weight"], eps, angles)
        selected, valid = _select(iq, cache["index_k"], table, positions, dest, width,
                                  ratio, budget, w["indexer.k_layernorm.weight"], eps, inv)
        values = _sparse(attend, q, cache, table, rows, selected, valid)
    gated = (values.float() * gate.float().sigmoid()).to(x.dtype)
    weight = w["o_proj.weight"]
    return F.linear(gated.flatten(1).to(weight.dtype), weight)
