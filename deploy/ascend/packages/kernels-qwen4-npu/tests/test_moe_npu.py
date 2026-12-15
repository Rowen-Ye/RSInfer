"""Offline A3 call-contract tests. Run this file directly on A3 for a numerical smoke test."""

from __future__ import annotations

import importlib
import sys
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from kernels.qwen4.moe import moe as reference
from kernels.qwen4_moe import prepare_experts
from kernels.qwen4_npu.moe import moe


class _Rank:
    def __init__(self, rank: int, size: int) -> None:
        self.rank, self.size = rank, size
        self.reductions = 0

    def reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.dtype == torch.float32
        self.reductions += 1
        return tensor


def _fixture(hidden: int, intermediate: int, count: int, rank: _Rank) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rng = torch.Generator().manual_seed(815)

    def matrix(n: int, k: int) -> torch.Tensor:
        return (torch.randn(n, k, generator=rng) / k**0.5).bfloat16()

    x = matrix(7, hidden) * hidden**0.5
    w = {"gate.weight": matrix(count, hidden), "shared_expert_gate.weight": matrix(1, hidden)}
    local = count // rank.size
    for p, n, k in (
        ("gate_proj", intermediate, hidden), ("up_proj", intermediate, hidden), ("down_proj", hidden, intermediate),
    ):
        prefix = f"experts.{p}"
        q = torch.randint(-8, 8, (local, n, k), dtype=torch.int8, generator=rng)
        w[prefix + ".weight"] = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
        scale = (torch.rand(local, n, 1, generator=rng) + 1) / (8 * k**0.5)
        w[prefix + ".weight_scale"] = scale
        w[prefix + ".weight_offset"] = torch.zeros_like(scale)
        parts = 16 if p == "down_proj" else 1
        w[prefix + ".scale_bias"] = (8 * scale) * q.float().reshape(local, n, parts, -1).sum(-1)
        w["shared_expert." + p + ".weight"] = matrix(n, k)
    return x, w


class _Ops:
    """CPU double for the NPU primitives. Check all calls form one consistent dispatch."""

    def __init__(self) -> None:
        self.projections: list[int] = []
        self.expert_range: list[int] = []

    def npu_moe_gating_top_k(self, logits: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, None]:
        assert kwargs["norm_type"] == 0 and kwargs["renorm"] == 1
        p, ids = logits.float().softmax(-1).topk(kwargs["k"])
        return p / p.sum(-1, keepdim=True), ids.int(), None

    def npu_moe_init_routing_v2(
        self, rows: torch.Tensor, ids: torch.Tensor, **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert kwargs["quant_mode"] == 1 and kwargs["expert_tokens_num_type"] == 1
        assert kwargs["active_num"] == ids.numel() and kwargs["expert_tokens_num_flag"]
        assert kwargs["expert_num"] == 4
        self.expert_range = kwargs["active_expert_range"]
        first, end = self.expert_range
        counts = torch.bincount(ids.flatten().long(), minlength=4)[first:end]
        local = (ids >= first) & (ids < end)
        order = torch.argsort(torch.where(local, ids, 4).flatten(), stable=True)
        values, scales = self.npu_dynamic_quant(rows[order // ids.shape[1]], dst_type=torch.int8)
        return values, order.int().masked_fill(~local.flatten()[order], -1), counts.long(), scales

    def npu_grouped_matmul(self, **kwargs: Any) -> list[torch.Tensor]:
        assert (kwargs["group_type"], kwargs["group_list_type"], kwargs["split_item"]) == (0, 1, 2)
        q, packed = kwargs["x"][0], kwargs["weight"][0]
        counts, scale = kwargs["group_list"], kwargs["scale"][0]
        bias, per_token = kwargs["bias"][0], kwargs["per_token_scale"][0]
        e, k, n8 = packed.shape
        n = n8 * 8
        assert q.dtype == torch.int8 and q.shape[1] == k
        assert packed.dtype == torch.int32 and kwargs["output_dtype"] == torch.bfloat16
        assert counts.shape == (e,) and counts.dtype == torch.int64
        assert bias.shape == (e, n) and bias.dtype == torch.float32
        assert scale.shape == (e, 1, n) and scale.dtype == torch.int64
        assert per_token.shape == (q.shape[0],)
        self.projections.append(n)
        signed = ((packed.unsqueeze(-1) >> (4 * torch.arange(8))) & 15).flatten(-2)
        signed = torch.where(signed < 8, signed, signed - 16).float()
        scale = scale.int().view(torch.float32)
        assert int(counts.sum()) == q.shape[0], "GMM must consume every dispatched row"
        out = torch.full((q.shape[0], n), float("nan"), dtype=torch.bfloat16)
        start = 0
        for i, count in enumerate(counts.tolist()):
            rows = slice(start, start + count)
            y = (q[rows].float() - 8) @ signed[i]
            out[rows] = (y * scale[i] + bias[i]) * per_token[rows, None]
            start += count
        return [out]

    def npu_swiglu(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, -1)
        return F.silu(gate) * up

    def npu_dynamic_quant(self, x: torch.Tensor, dst_type: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        assert dst_type == torch.int8
        scale = x.float().abs().amax(-1).clamp_min(1e-20) / 127
        return (x.float() / scale[:, None]).round().to(dst_type), scale

    def npu_moe_token_unpermute(
        self, permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor, probs: torch.Tensor,
    ) -> torch.Tensor:
        assert (sorted_indices >= 0).all() and probs.dtype == torch.bfloat16
        assert sorted_indices.sort().values.tolist() == list(range(sorted_indices.numel()))
        rows = permuted_tokens[sorted_indices.argsort()].view(*probs.shape, -1)
        return (rows.float() * probs[..., None].float()).sum(1).bfloat16()


@pytest.mark.parametrize("rank_id", [0, 1])
@pytest.mark.parametrize("tokens", [1, 7])
def test_gmm_dispatch_conforms_to_a3_abi(monkeypatch: pytest.MonkeyPatch, rank_id: int, tokens: int) -> None:
    rank = _Rank(rank_id, 2)
    x, w = _fixture(64, 64, 4, rank)
    x = x[:tokens]
    cfg = {"num_experts": 4, "num_experts_per_tok": 2}
    ops = _Ops()
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    packed = prepare_experts(w)
    before = {k: v.clone() for k, v in packed.items()}
    actual = moe(x, packed, cfg, rank)
    assert rank.reductions == 1
    assert ops.expert_range == [2 * rank_id, 2 * rank_id + 2]
    assert ops.projections == [128, 64]
    assert all(torch.equal(before[k], v) for k, v in packed.items())
    torch.testing.assert_close(actual, reference(x, w, cfg, rank), rtol=0, atol=0)


def _run_on_a3() -> None:
    importlib.import_module("torch_npu")
    getattr(torch, "npu").config.allow_internal_format = True
    rank = _Rank(0, 1)
    x, w = _fixture(2048, 512, 16, rank)
    cfg = {"num_experts": 16, "num_experts_per_tok": 8}
    expected = reference(x, w, cfg, rank)
    packed = prepare_experts({name: tensor.to("npu") for name, tensor in w.items()})
    actual = moe(x.to("npu"), packed, cfg, rank).cpu()
    cosine = F.cosine_similarity(actual.float(), expected.float(), dim=1)
    print("Per-token cosine similarities", cosine.tolist())
    assert cosine.min().item() > 0.99


if __name__ == "__main__":
    _run_on_a3()
