# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 packed histories, host PLE lookup and gate.

Adapted from vllm@2d1ba6fb models/qwen4_exp/common/ops/ple.py and
vllm-ascend@9e863d01 models/qwen4_exp/ple_quant.py (INT8_SYM only).
"""

from collections.abc import Callable, Mapping
from math import sqrt
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

Weights = Mapping[str, Tensor]
Config = Mapping[str, Any]
Norm = Callable[[Tensor, Tensor, int, float], Tensor]


def pack_context(
    tokens: Tensor, state: Tensor, starts: Tensor, lengths: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Interleave each cached prefix with its chunk, without padding to max length.

    Return the packed sequence, each real token's position, and the next
    history. The latter includes old prefix elements for short or idle rows.
    """
    batch, window = state.shape[:2]
    step = torch.arange(tokens.shape[0], device=tokens.device)
    rows = torch.searchsorted(starts.contiguous(), step, right=True) - 1
    positions = step + (rows + 1) * window
    offsets = torch.arange(batch * window, device=tokens.device).reshape(batch, window)
    prefixes = starts[:, None] + offsets
    packed = tokens.new_empty((tokens.shape[0] + batch * window, *tokens.shape[1:]))
    packed.index_copy_(0, prefixes.flatten(), state.flatten(0, 1))
    packed.index_copy_(0, positions, tokens)
    tail = packed.index_select(0, (prefixes + lengths[:, None]).flatten())
    return packed, positions, tail.reshape_as(state)


def host_embedding(
    ids: Tensor, w: Weights, cfg: Config, starts: Tensor, lengths: Tensor,
    history: Tensor, dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Hash on the table's host and transfer only selected, dequantized rows."""
    # One device-to-host transfer for the whole batch. Keep signed 64-bit
    # multiplication, XOR and remainder together, including wraparound.
    batch = starts.numel()
    data = torch.cat((ids.reshape(-1), starts, lengths, history.flatten())).cpu()
    step, begin, count, old = data.split([ids.numel(), batch, batch, history.numel()])
    packed, positions, tail = pack_context(step, old.reshape(history.shape), begin, count)
    eos = cfg["eos_token_id"]
    if isinstance(eos, list):
        eos = eos[0]
    multipliers = w["ple_embedding.layer_multipliers"]
    mixed = step * multipliers[0]
    crossed = torch.zeros_like(step, dtype=torch.bool)
    hashes: list[Tensor] = []
    for lag in range(1, int(cfg["ngram_size"])):
        token = torch.where(crossed, eos, packed.index_select(0, positions - lag))
        crossed |= token == eos
        mixed = mixed ^ (token * multipliers[lag])
        hashes.append(mixed)
    sizes = w["ple_embedding.ngram_heads_vocab_sizes"].view(len(hashes), int(cfg["heads_per_ngram"]))
    offsets = w["ple_embedding.ngram_heads_offsets"]
    indices = torch.remainder(torch.stack(hashes, 1).unsqueeze(-1), sizes).flatten(1) + offsets
    codes = F.embedding(indices, w["ple_embedding.ngram_embedding.weight"])
    scales = F.embedding(indices, w["ple_embedding.ngram_embedding.scale"])
    values = codes.float().unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)
    return values.flatten(1).to(dtype).to(ids.device), tail


def ple_gate(
    x: Tensor, embedding: Tensor, w: Weights, cfg: Config, norm: Norm,
) -> tuple[Tensor, Tensor]:
    """Preserve the activation dtype at each Qwen4 PLE rounding boundary."""
    hidden = int(cfg["hidden_size"])
    eps = float(cfg["rms_norm_eps"])
    key = F.linear(embedding, w["key_proj.weight"])
    value = F.linear(embedding, w["value_proj.weight"])
    key = norm(key, w["norm_key.weight"], hidden, eps)
    query = norm(x, w["norm_query.weight"], hidden, eps)
    dot = (key * query).unflatten(-1, (-1, hidden)).sum(-1) / sqrt(hidden)
    gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
    gated = (gate.unsqueeze(-1) * value.unsqueeze(1)).flatten(1)
    return gated, norm(gated, w["norm_conv.weight"], hidden, eps)
