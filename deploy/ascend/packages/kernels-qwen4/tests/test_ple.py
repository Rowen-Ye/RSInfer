"""Checkpoint-layout and packed batch checks for Qwen4 PLE and HC."""

from math import sqrt

import pytest
import torch
import torch.nn.functional as F

from kernels.qwen4.ple import hc, ple


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hc_normalizes_streams_separately_and_omits_final_injection(dtype: torch.dtype) -> None:
    torch.manual_seed(19)
    cfg = dict(hc_count=2, hidden_size=4, hc_lowrank=3, rms_norm_eps=3e-4)
    x = torch.randn(3, 8)
    x[:, :4] *= 0.01
    w = {
        "hc_norm.weight": torch.randn(8),
        "input_mix_weight_down.weight": torch.randn(3, 8),
        "input_mix_weight_up.weight": torch.randn(8, 3),
        "block_inject_weight.weight": torch.randn(2, 8),
    }
    x = x.to(dtype)
    w = {k: v.to(dtype) for k, v in w.items()}
    norms = F.rms_norm(x.float().reshape(3, 2, 4), (4,), eps=3e-4).flatten(1)
    z = (norms * (1 + w["hc_norm.weight"].float())).to(dtype)
    gates = F.silu((z @ w["input_mix_weight_down.weight"].T).float() / 2).to(dtype)
    gates = torch.sigmoid((gates @ w["input_mix_weight_up.weight"].T).float())
    expected = (z.float() * gates).reshape(3, 2, 4).mean(1).to(dtype)
    mixed, injection = hc(x, w, cfg)
    torch.testing.assert_close(mixed, expected)
    assert injection is not None
    torch.testing.assert_close(injection, 2 * torch.sigmoid((z @ w["block_inject_weight.weight"].T).float() / 2))
    del w["block_inject_weight.weight"]
    final, no_injection = hc(x, w, cfg)
    torch.testing.assert_close(final, expected)
    assert no_injection is None


def test_ple_packed_hash_dequant_gate_and_dilated_history() -> None:
    torch.manual_seed(57)
    cfg = dict(hc_count=2, hidden_size=4, rms_norm_eps=2e-5, ple_conv_kernel_size=4,
               ngram_size=3, heads_per_ngram=2, ple_embed_dim=256, eos_token_id=0)
    ids = torch.tensor([3, 5, 0, 4, 7, 2, 9, 8, 4, 7, 5, 1])
    x = torch.randn(12, 8)
    history = torch.tensor([[0, 0], [9, 6]])
    conv = torch.randn(2, 9, 8)
    codes = torch.randint(-128, 128, (48, 64), dtype=torch.int8)
    scales = torch.rand(48, 2) / 128
    w = {
        "ple_embedding.layer_multipliers": torch.tensor([2**61 + 3, 5, 7]),
        "ple_embedding.ngram_heads_vocab_sizes": torch.tensor([7, 11, 13, 17]),
        "ple_embedding.ngram_heads_offsets": torch.tensor([0, 7, 18, 31]),
        "ple_embedding.ngram_embedding.weight": codes,
        "ple_embedding.ngram_embedding.scale": scales,
        "key_proj.weight": torch.randn(8, 256) / 16,
        "value_proj.weight": torch.randn(4, 256) / 16,
        "norm_key.weight": torch.randn(8),
        "norm_query.weight": torch.randn(8),
        "norm_conv.weight": torch.randn(8),
        "conv1d.weight": torch.randn(8, 1, 4),
    }
    # Independent signed-64 suffix hashes, including overflow, an in-row EOS
    # and the second request's nonempty prefix. Two heads per n-gram order.
    rows = torch.tensor([
        [1, 11, 20, 34], [1, 12, 25, 37], [4, 10, 30, 43], [4, 11, 22, 34],
        [6, 17, 30, 34], [6, 15, 27, 33], [5, 15, 26, 44], [4, 16, 25, 39],
        [0, 13, 24, 32], [6, 17, 21, 39], [4, 7, 19, 32], [0, 13, 29, 43],
    ])
    embeddings = (codes.float() * scales.repeat_interleave(32, dim=1))[rows].flatten(1)

    def norm(t: torch.Tensor, name: str) -> torch.Tensor:
        normalized = F.rms_norm(t.reshape(-1, 2, 4), (4,), eps=2e-5)
        return normalized * (1 + w[name].view(2, 4))

    key = norm(embeddings @ w["key_proj.weight"].T, "norm_key.weight")
    query = norm(x, "norm_query.weight")
    dot = (key * query).sum(2) / sqrt(4)
    gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
    values = embeddings @ w["value_proj.weight"].T
    gated = (gate[..., None] * values[:, None, :]).flatten(1)
    normalized = norm(gated, "norm_conv.weight").flatten(1)
    padded = torch.stack([normalized[:10], F.pad(normalized[10:], (0, 0, 0, 8))])
    inputs = torch.cat([conv, padded], 1)
    y = F.conv1d(inputs.transpose(1, 2), w["conv1d.weight"], dilation=3, groups=8).transpose(1, 2)
    expected = gated + F.silu(torch.cat([y[0], y[1, :2]]))
    next_conv = torch.stack([inputs[0, 10:], inputs[1, 2:11]])

    # Vary chunk lengths, including an idle row and a batched decode step.
    for take, starts, lengths in [
        ([0, 1, 2, 10], [0, 3], [3, 1]),
        ([3, 4, 5, 6, 7, 8], [0, 6], [6, 0]),
        ([9, 11], [0, 1], [1, 1]),
    ]:
        out = ple(x[take], ids[take], w, cfg, torch.tensor(starts), torch.tensor(lengths), history, conv)
        torch.testing.assert_close(out, expected[take])
    torch.testing.assert_close(history, torch.tensor([[4, 7], [5, 1]]))
    torch.testing.assert_close(conv, next_conv)
    empty = ple(x[:0], ids[:0], w, cfg, torch.zeros(2, dtype=torch.long),
                torch.zeros(2, dtype=torch.long), history, conv)
    assert empty.shape == (0, 8)
    torch.testing.assert_close(history, torch.tensor([[4, 7], [5, 1]]))
    torch.testing.assert_close(conv, next_conv)
