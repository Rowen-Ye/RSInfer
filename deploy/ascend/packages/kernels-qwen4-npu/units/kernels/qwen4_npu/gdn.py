# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0
"""A3 GDN. FLA ABI from vllm-ascend 9e863d01 device/device_op.py and attention/gdn.py."""
from functools import lru_cache
from importlib import import_module
from inspect import signature
from itertools import accumulate
from types import MappingProxyType
from typing import Any
import torch
from kernels.qwen4_gdn import T, Weights, output, project

_CHUNK = 64
_FLA_FLAGS = MappingProxyType(dict(
    output_final_state=True, chunk_size=_CHUNK, layout="BSND", use_exp2=False,
    use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
    disable_recompute=False, state_v_first=True,
))


def _resolve_fla(name: str, positional: int, **kwargs: Any) -> Any:
    """Check the A3 FLA signature without probing any native operator."""
    try:
        op = getattr(import_module("fla_npu.ops.ascendc"), name, None)
    except ImportError:
        return None
    if not callable(op):
        return None
    try:
        signature(op).bind(*([None] * positional), **kwargs)
    except (TypeError, ValueError):
        return None
    return op


@lru_cache(maxsize=1)
def prefill_op() -> Any:
    """Never probe torch_npu's native chunk op: it can SIGSEGV before raising a Python exception."""
    return _resolve_fla("chunk_gated_delta_rule_fwd", 5, initial_state=None, cu_seqlens=None,
                        chunk_indices=None, scale=None, **_FLA_FLAGS)


@lru_cache(maxsize=1)
def decode_op() -> Any:
    return _resolve_fla("recurrent_gated_delta_rule", 4, beta=None, g=None, scale=None,
                        actual_seq_lengths=None, ssm_state_indices=None)


def decode_metadata(lengths: T) -> tuple[T, T]:
    # vllm-ascend 9e863d01 gdn_attn_builder._build_actual_seq_lengths:
    # initial offset zero followed by individual lengths, NOT cumulative ends.
    indices = torch.arange(len(lengths), device=lengths.device, dtype=torch.int32)
    return torch.cat((indices[:1], lengths.int())), indices


def _recurrent(op: Any, q: T, k: T, v: T, beta: T, decay: T, lengths: T, state: T) -> T:
    actual, indices = decode_metadata(lengths)
    # The layer already gathered active and checkpoint lanes into a dense FP32 state.
    working = state.contiguous()
    y = op(q.bfloat16().contiguous(), k.bfloat16().contiguous(), v, working,
           beta=beta.contiguous(), g=decay.contiguous(), scale=q.size(-1) ** -0.5,
           actual_seq_lengths=actual, ssm_state_indices=indices)
    if y.shape != v.shape:
        raise ValueError("unexpected FLA GDN recurrent output layout")
    if working is not state:
        state.copy_(working)
    return y


def _fla(fwd: Any, q: T, k: T, v: T, beta: T, decay: T, counts: tuple[int, ...], state: T) -> T:
    # All lanes, including checkpoint prefixes, are nonempty and have independent state.
    indices = tuple(i for lane, n in enumerate(counts) for j in range((n + _CHUNK - 1) // _CHUNK)
                    for i in (lane, j))
    y, final, *_ = fwd(
        q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(), v.unsqueeze(0),
        decay.unsqueeze(0).contiguous(), beta.unsqueeze(0).contiguous(),
        initial_state=state.bfloat16().contiguous(), cu_seqlens=tuple(accumulate(counts, initial=0)),
        chunk_indices=indices, scale=q.size(-1) ** -0.5, **_FLA_FLAGS)
    if y.shape != (1, *v.shape) or final.shape != state.shape:
        raise ValueError("unexpected FLA GDN output or state layout")
    state.copy_(final)
    return y.squeeze(0)


def _chunked(q: T, k: T, v: T, beta: T, decay: T, counts: tuple[int, ...], state: T) -> T:
    """Transformers 5.22.1 Qwen4 torch_chunk_gated_delta_rule, adapted for packed NPU tensors.

    Solve the strictly causal system with batched matmuls, without a device triangular solver.
    Only the small, host-known chunk schedule is traversed in Python. State is [N,Hv,Dv,Dk].
    """
    ratio = v.size(1) // q.size(1)
    q = q.repeat_interleave(ratio, 1) * (q.size(-1) ** -0.5)
    k = k.repeat_interleave(ratio, 1)
    y = torch.empty_like(v)
    pos = torch.arange(_CHUNK, device=q.device, dtype=torch.int32)
    upper = pos[:, None] < pos[None, :]
    diagonal = pos[:, None] == pos[None, :]
    cross_blocks: list[T] = []
    same = diagonal
    stride = 1
    while stride < min(_CHUNK, max(counts)):
        stride *= 2
        group = pos // stride
        merged = group[:, None] == group[None, :]
        cross_blocks.append(merged & ~same & ~upper)
        same = merged
    offset = 0
    for lane, count in enumerate(counts):
        s = state[lane]
        for start in range(offset, offset + count, _CHUNK):
            size = min(_CHUNK, offset + count - start)
            part = slice(start, start + size)
            query, key = q[part].transpose(0, 1), k[part].transpose(0, 1)
            b = beta[part].float().t().unsqueeze(-1)
            g = decay[part].t().cumsum(-1)
            pair = g.unsqueeze(-1) - g.unsqueeze(-2)
            weight = pair.masked_fill(upper[:size, :size], -torch.inf).exp()
            past = g.exp().unsqueeze(-1)
            key_t, s_t = key.transpose(1, 2), s.transpose(1, 2)
            delta = (v[part].float().transpose(0, 1) - past * (key @ s_t)) * b
            lower = (key @ key_t) * weight * b
            # Double the solved diagonal block size. The inverse of [[A,0],[B,D]]
            # has lower-left block -inv(D) @ B @ inv(A). Unlike powers of the
            # full strict triangle, these intermediates stay small for slow decay.
            inv = diagonal[:size, :size].float().expand(lower.size(0), -1, -1)
            for cross in cross_blocks[:(size - 1).bit_length()]:
                inv = inv - (inv @ (lower * cross[:size, :size]) @ inv)
            delta = inv @ delta
            out = past * (query @ s_t) + ((query @ key_t) * weight) @ delta
            y[part].copy_(out.transpose(0, 1))
            s = past[:, -1:] * s + delta.transpose(1, 2) @ (key * weight[:, -1, :, None])
        state[lane].copy_(s)
        offset += count
    return y


def gdn(x: T, w: Weights, cfg: dict[str, Any], lengths: T, conv: T, state: T,
        *, host_lengths: tuple[int, ...] | None = None, decode_window: bool = False) -> T:
    recurrent = decode_op() if len(lengths) == x.size(0) else None
    fwd = prefill_op() if recurrent is None else None
    q, k, v, beta, decay, z = project(x, w, cfg, lengths, conv, decode_window=decode_window,
                                       normalize_qk=fwd is None)
    if recurrent is not None:
        y = _recurrent(recurrent, q, k, v, beta, decay, lengths, state)
    else:
        counts = host_lengths if host_lengths is not None else tuple(lengths.tolist())
        if len(counts) != len(lengths) or min(counts) < 1 or sum(counts) != x.size(0):
            raise ValueError("invalid packed GDN lengths")
        if fwd is not None:
            y = _fla(fwd, q, k, v, beta, decay, counts, state)
        else:
            y = _chunked(q, k, v, beta, decay, counts, state)
    return output(y, z, w, cfg["rms_norm_eps"])
