"""ModelSlim's W4A8 checkpoint layout, dynamic activation quantization and EP."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from kernels.qwen4.moe import _linear, moe
from kernels.qwen4_moe import prepare_experts, unpack_int4


class _Rank:
    def __init__(self, rank: int = 0, size: int = 1) -> None:
        self.rank, self.size = rank, size
        self.parts: list[torch.Tensor] = []

    def reduce(self, part: torch.Tensor) -> torch.Tensor:
        assert part.dtype == torch.float32
        self.parts.append(part)
        return part


_CFG = {"num_experts": 4, "num_experts_per_tok": 2, "hidden_size": 32, "moe_intermediate_size": 16}


def _checkpoint() -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    rng = torch.Generator().manual_seed(92)

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=rng) * 0.25).bfloat16()

    x = rand(5, 32)
    x[0].zero_()
    w = {"gate.weight": rand(4, 32), "shared_expert_gate.weight": rand(1, 32)}
    raw: dict[str, torch.Tensor] = {}
    for name, n, k in (("gate_proj", 16, 32), ("up_proj", 16, 32), ("down_proj", 32, 16)):
        w[f"shared_expert.{name}.weight"] = rand(n, k)
        prefix = f"experts.{name}"
        q = torch.randint(-8, 8, (4, n, k), dtype=torch.int8, generator=rng)
        raw[name] = q.float()
        w[prefix + ".weight"] = (q[:, ::2] & 15) | (q[:, 1::2] << 4)
        scale = torch.randint(1, 5, (4, n, 1), generator=rng).float() / 32
        w[prefix + ".weight_scale"] = scale
        w[prefix + ".weight_offset"] = torch.zeros_like(scale)
        parts = 16 if name == "down_proj" else 1
        w[prefix + ".scale_bias"] = q.float().reshape(4, n, parts, -1).sum(-1) * (8 * scale)
    return x, w, raw


def test_modelslim_signed_nibbles_and_grouped_matmul_layout() -> None:
    _, w, raw = _checkpoint()
    before = {key: value.clone() for key, value in w.items()}
    packed = prepare_experts(w)
    for name, values in raw.items():
        assert torch.equal(unpack_int4(w[f"experts.{name}.weight"]), values)
    for proj, expected in (("w13", torch.cat((raw["gate_proj"], raw["up_proj"]), 1)), ("w2", raw["down_proj"])):
        data = packed[f"experts.{proj}.weight"]
        scale = packed[f"experts.{proj}.weight_scale"]
        bias = packed[f"experts.{proj}.scale_bias"]
        e, n, k = expected.shape
        assert data.shape == (e, k, n // 8) and data.dtype == torch.int32
        assert scale.shape == (e, 1, n) and scale.dtype == torch.int64
        assert bias.shape == (e, n) and bias.dtype == torch.float32
        assert torch.equal(unpack_int4(data.view(torch.int8).transpose(1, 2)), expected)
        assert torch.equal(scale >> 32, torch.zeros_like(scale))
        names = ("gate_proj", "up_proj") if proj == "w13" else ("down_proj",)
        original = torch.cat([w[f"experts.{name}.weight_scale"] for name in names], 1)
        assert torch.equal(scale.int().view(torch.float32), original.transpose(1, 2))
        assert torch.equal(bias, 8 * expected.sum(-1) * original.squeeze(-1))
    assert packed["gate.weight"] is w["gate.weight"]
    assert all(torch.equal(before[key], value) for key, value in w.items())
    assert not any(key.endswith("weight_offset") for key in packed)


def test_w4a8_rejects_asymmetric_weights() -> None:
    _, w, _ = _checkpoint()
    w["experts.down_proj.weight_offset"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="symmetric"):
        prepare_experts(w)


def _shared(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    gu = torch.cat([w["shared_expert." + p + ".weight"] for p in ("gate_proj", "up_proj")])
    gate, up = (x @ gu.T).chunk(2, -1)
    return (F.silu(gate) * up @ w["shared_expert.down_proj.weight"].T) * (x @ w["shared_expert_gate.weight"].T).sigmoid()


@pytest.mark.parametrize("renorm", [True, False])
def test_reference_matches_unpacked_dense_experts_and_ep(renorm: bool) -> None:
    x, w, raw = _checkpoint()
    cfg = dict(_CFG)
    if not renorm:
        cfg["norm_topk_prob"] = False
    scores, ids = (x @ w["gate.weight"].T).float().softmax(-1).topk(2)
    if renorm:
        scores = scores / scores.sum(-1, keepdim=True)
    probabilities = torch.zeros(x.shape[0], 4).scatter(1, ids, scores).bfloat16()

    # Evaluate every expert in its original signed representation. No shift
    # or scale_bias compensation is needed for a conventional INT8 x INT4 dot.
    def dense(rows: torch.Tensor, name: str) -> torch.Tensor:
        scale = (rows.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-20)
        q = (rows.float() / scale).round()
        y = q @ raw[name].transpose(-2, -1)
        return (y * w[f"experts.{name}.weight_scale"].transpose(1, 2) * scale).bfloat16()

    result = dense(F.silu(dense(x, "gate_proj")) * dense(x, "up_proj"), "down_proj")
    weighted = result.float() * probabilities.T.unsqueeze(-1).float()
    shared = _shared(x, w)
    expected = weighted.sum(0).bfloat16() + shared
    torch.testing.assert_close(moe(x, w, cfg, _Rank()), expected, rtol=0, atol=0)
    for i in range(2):
        rank = _Rank(i, 2)
        local = {k: v[2 * i:2 * i + 2] if k.startswith("experts.") else v for k, v in w.items()}
        out = moe(x, local, cfg, rank)
        assert len(rank.parts) == 1
        torch.testing.assert_close(rank.parts[0], weighted[2 * i:2 * i + 2].sum(0))
        assert torch.equal(out, rank.parts[0].bfloat16() + shared)
    assert moe(x[:0], w, cfg, _Rank()).shape == (0, 32)


def test_inactive_ep_rank_reduces_zero_before_shared_expert() -> None:
    x, w, _ = _checkpoint()
    x = x[1:2]
    w["gate.weight"] = torch.cat([x, x * 2, -x, -x * 2], 0)
    rank = _Rank(1, 2)
    local = {k: v[2:] if k.startswith("experts.") else v for k, v in w.items()}
    assert torch.equal(moe(x, local, _CFG, rank), _shared(x, w))
    assert len(rank.parts) == 1 and not rank.parts[0].any()


def test_last_bias_partition_is_applied_before_the_token_scale() -> None:
    _, w, raw = _checkpoint()
    rows = torch.tensor([[127.0, -57.0] * 8, [-42.0, 127.0] * 8])
    scales = torch.tensor([[0.125], [0.25]])
    w["experts.down_proj.scale_bias"][1, :, -1] += 2.0
    direct = rows @ raw["down_proj"][1].T * w["experts.down_proj.weight_scale"][1].T
    actual = _linear(rows, scales, w, 1, "down_proj")
    torch.testing.assert_close(actual, (direct + 2.0) * scales, rtol=0, atol=0)
