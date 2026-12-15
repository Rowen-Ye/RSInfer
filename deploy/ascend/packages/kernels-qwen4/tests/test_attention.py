"""QSA checks against a single-sequence oracle and independent TP shards."""

import math

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from kernels.qwen4.attention import attention
from kernels.qwen4_attention import prepare_attention


def _case():
    torch.manual_seed(138)
    cfg = dict(
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        indexer_n_heads=3, indexer_kv_heads=1, indexer_head_dim=4,
        indexer_budget=4, indexer_compress_ratio=2, rms_norm_eps=1e-6,
        rope_parameters={"partial_rotary_factor": 0.5, "rope_theta": 10000.0},
    )
    w = {"o_proj.weight": torch.randn(8, 32) / 5}
    for key, n in (("q_proj", 64), ("k_proj", 16), ("v_proj", 16), ("indexer.index_qk_proj", 16)):
        w[key + ".weight"] = torch.randint(-127, 128, (n, 8), dtype=torch.int8)
        w[key + ".weight_scale"] = torch.rand(n, 1) * 0.005
        w[key + ".weight_offset"] = torch.zeros(n, 1)
    for key in ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"):
        w[key + ".weight"] = torch.randn(4 if key.startswith("indexer") else 8) / 3
    x = torch.randn(15, 8)
    x[1] = 0
    table = torch.tensor([[9, 11, 15, 4, 3, 5, 14, 6, 2, 7], [12, 1, 8, 10, 13, 0, 0, 0, 0, 0]])
    return cfg, w, x, table


def _cache(kv_heads: int = 2):
    # Padding slot zero and unwritten storage must never influence a live row.
    return {
        "k": torch.full((16, kv_heads, 8), float("nan")),
        "v": torch.full((16, kv_heads, 8), float("nan")),
        "index_k": torch.full((16, 1, 4), float("nan")),
    }


def _oracle(x: Tensor, w: dict[str, Tensor], budget: int) -> Tensor:
    """Literal Qwen4-Exp reference for the fixture's head sizes and ratio."""
    scale = x.abs().amax(-1, keepdim=True) / 127
    rounded = torch.nan_to_num(x / scale).round() * scale

    def proj(name: str) -> Tensor:
        return F.linear(rounded, w[name + ".weight"].float() * w[name + ".weight_scale"])

    def norm_rope(t: Tensor, name: str, position: int) -> Tensor:
        y = F.rms_norm(t, (t.size(-1),), 1 + w[name + ".weight"], eps=1e-6)
        theta = position * torch.tensor([1.0, 0.01, 1.0, 0.01])
        rot = torch.cat((-y[..., 2:4], y[..., :2]), -1)
        return torch.cat((y[..., :4] * theta.cos() + rot * theta.sin(), y[..., 4:]), -1)

    q, gate = proj("q_proj").view(-1, 4, 16).chunk(2, -1)
    k = proj("k_proj").view(-1, 2, 8).repeat_interleave(2, 1)
    v = proj("v_proj").view(-1, 2, 8).repeat_interleave(2, 1)
    iq, ik = proj("indexer.index_qk_proj").view(-1, 4, 4).split((3, 1), 1)
    blocks, keys, outputs = [], [], []
    for i in range(x.size(0)):
        keys.append(norm_rope(k[i], "k_norm", i))
        if i % 2:
            blocks.append(norm_rope(ik[i - 1:i + 1, 0].mean(0), "indexer.k_layernorm", i - 1))
        selected = list(range(i + 1))
        if len(blocks) > budget // 2:
            scores = norm_rope(iq[i], "indexer.q_layernorm", i) @ torch.stack(blocks).T
            best = scores.relu().sum(0).topk(budget // 2).indices.tolist()
            selected = [j for b in best for j in (2 * b, 2 * b + 1)]
            if i % 2 == 0:
                selected.append(i)
        scores = (norm_rope(q[i], "q_norm", i) * torch.stack(keys)[selected]).sum(-1)
        probs = (scores / math.sqrt(8)).softmax(0)
        outputs.append((probs.unsqueeze(-1) * v[selected]).sum(0) * gate[i].sigmoid())
    return F.linear(torch.stack(outputs).flatten(1), w["o_proj.weight"])


@pytest.mark.parametrize("budget", [4, 12])
def test_mixed_chunked_prefill_decode(budget):
    cfg, w, x, table = _case()
    cfg["indexer_budget"] = budget
    expected = torch.cat([_oracle(x[:10], w, budget), _oracle(x[10:], w, budget)])
    cache = _cache()

    def step(indices, lengths):
        idx = torch.tensor(indices)
        rows, pos = idx // 10, idx % 10
        output = attention(
            x[idx], w, cfg, pos, rows, table[rows, pos], table[:, :max(lengths)], torch.tensor(lengths), cache
        )
        torch.testing.assert_close(output, expected[idx], rtol=2e-5, atol=2e-6)

    # Group 1 spans two calls. The last step has one decode token per request.
    step([0, 10, 1, 2, 11], [3, 2])
    step([3, 4, 5, 12, 6, 7, 8, 13], [9, 4])
    step([9, 14], [10, 5])
    assert all(t[0].isnan().all() for t in cache.values())


def test_local_heads_reduce_to_tp1():
    cfg, w, x, table = _case()
    rows = torch.tensor([0] * 10 + [1] * 5)
    pos = torch.cat([torch.arange(10), torch.arange(5)])
    args = (pos, rows, table[rows, pos], table, torch.tensor([10, 5]))
    full = attention(x, w, cfg, *args, _cache())
    shards = []
    for rank in range(2):
        local = dict(w)
        for name, weight in w.items():
            if name.startswith(("q_proj.", "k_proj.", "v_proj.")):
                local[name] = weight.chunk(2)[rank]
        local["o_proj.weight"] = w["o_proj.weight"].chunk(2, dim=1)[rank]
        part = dict(cfg, num_attention_heads=2, num_key_value_heads=1)
        shards.append(attention(x, local, part, *args, _cache(1)))
    torch.testing.assert_close(shards[0] + shards[1], full)


def test_unsupported_indexer_layout_is_rejected_before_cache_write():
    cfg, w, x, table = _case()
    cache = _cache()
    cfg["indexer_kv_heads"] = 2
    with pytest.raises(ValueError, match="indexer_kv_heads"):
        attention(x[:1], w, cfg, torch.tensor([0]), torch.tensor([0]), table[0, :1],
                  table[:1, :1], torch.tensor([1]), cache)
    assert all(t.isnan().all() for t in cache.values())


def test_real_block_budget_and_causal_tail():
    # With 512 complete groups all 2048 keys and the next 3 tokens are dense.
    # At 2052, the key aligned against the query must displace a full group.
    cfg, w, _, _ = _case()
    cfg.update(indexer_budget=2048, indexer_compress_ratio=4)
    for key in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
        w[key + ".weight"].zero_()
        w[key + ".weight_scale"].fill_(1.0)
    w["indexer.index_qk_proj.weight"][0, 0] = 1
    w["indexer.index_qk_proj.weight"][12, 0] = -1
    w["indexer.k_layernorm.weight"].zero_()
    w["indexer.q_layernorm.weight"].zero_()
    w["o_proj.weight"].zero_()
    w["o_proj.weight"][0, 0] = 1
    packed = prepare_attention(w)
    n = 2053
    table = torch.arange(n).view(1, n)
    cache = {"k": torch.zeros(n, 2, 8), "v": torch.zeros(n, 2, 8), "index_k": torch.zeros(n, 1, 4)}
    # Exactly one group scores zero for position 2051. Every other group's
    # raw key is phase-aligned with that query after first-token RoPE.
    phase = (2051 - torch.arange(0, 2048, 4)).float().repeat_interleave(4)
    cache["index_k"][:2048, 0, 0] = phase.cos()
    cache["index_k"][:2048, 0, 2] = phase.sin()
    cache["index_k"][:4].zero_()
    cache["index_k"][2048:2050, 0, 0] = -1
    cache["v"][:4, 0, 0] = 2051
    # A probe in the final tail must survive both before and after compression.
    cache["v"][2049, 0, 0] = 2051
    x = torch.zeros(1, 8)
    x[0, 0] = 1

    def step(pos: int) -> float:
        at = torch.tensor([pos])
        result = attention(x, packed, cfg, at, torch.tensor([0]), at, table[:, :pos + 1], at + 1, cache)
        return float(result[0, 0])

    assert step(2050) == pytest.approx(2.5, abs=1e-5)
    assert step(2051) == pytest.approx(2051 / 2048 / 2, abs=1e-5)


def test_asymmetric_offsets_rejected_during_packing():
    _, w, _, _ = _case()
    w["indexer.index_qk_proj.weight_offset"][1] = 1
    with pytest.raises(ValueError, match="symmetric"):
        prepare_attention(w)
