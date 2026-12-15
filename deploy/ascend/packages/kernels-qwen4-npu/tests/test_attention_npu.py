"""Check the torch_npu ABI offline. Run this file directly for A3 numerical parity."""
import importlib
import sys
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from kernels.qwen4.attention import attention as reference
from kernels.qwen4_attention import prepare_attention
from kernels.qwen4_npu.attention import attention


def _compare(device: str) -> None:
    torch.manual_seed(127)
    cfg = dict(num_attention_heads=8, num_key_value_heads=1, head_dim=256, indexer_n_heads=4,
               indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=8, indexer_compress_ratio=4,
               rms_norm_eps=1e-6, rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000})
    w = {"o_proj.weight": (torch.randn(128, 2048) * 0.02).bfloat16()}
    for name, n in (("q_proj", 4096), ("k_proj", 256), ("v_proj", 256), ("indexer.index_qk_proj", 640)):
        w[name + ".weight"] = torch.randint(-127, 128, (n, 128), dtype=torch.int8)
        w[name + ".weight_scale"] = torch.full((n, 1), 2.0 ** -10)
        w[name + ".weight_offset"] = torch.zeros(n, 1)
    for name in ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"):
        dim = 128 if name.startswith("indexer") else 256
        w[name + ".weight"] = (torch.randn(dim) * 0.1).bfloat16()
    # Exact token scales isolate attention discrepancies from quantization ties.
    x = torch.randint(-100, 101, (19, 128)).bfloat16() / 64
    x[:, 0] = 127 / 64
    cpu = prepare_attention(w)
    dev = prepare_attention({key: value.to(device) for key, value in w.items()})
    cache = {key: torch.zeros(20, 1, dim, dtype=torch.bfloat16)
             for key, dim in (("k", 256), ("v", 256), ("index_k", 128))}
    device_cache = {key: value.to(device, copy=True) for key, value in cache.items()}
    table = torch.zeros(2, 13, dtype=torch.long)
    slots = torch.randperm(19) + 1
    table[0], table[1, :6] = slots[:13], slots[13:]

    def step(indices: list[int], lengths: list[int]) -> None:
        idx = torch.tensor(indices)
        rows, pos = idx // 13, idx % 13
        args = (pos, rows, slots[idx], table[:, :max(lengths)], torch.tensor(lengths))
        expected = reference(x[idx], cpu, cfg, *args, cache)
        p, r, slot, pages, lens = (t.to(device) for t in args)
        actual = attention(x[idx].to(device), dev, cfg, p, r, slot, pages, lens, device_cache)
        torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=0.025, atol=0.012)
        for name, tensor in cache.items():
            torch.testing.assert_close(device_cache[name].cpu().float(), tensor.float(), rtol=0.015, atol=0.01)

    step([*range(9), 13, 14, 15, 16], [9, 4])
    step([9, 17], [10, 5])
    step([10, 11, 12, 18], [13, 6])


class _Ops:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []

    def npu_dynamic_quant(self, x: Tensor, dst_type: torch.dtype) -> tuple[Tensor, Tensor]:
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and dst_type == torch.int8
        scale = x.float().abs().amax(-1) / 127
        return (x.float() / scale[:, None]).round().to(dst_type), scale

    def npu_quant_matmul(
        self, q: Tensor, w: Tensor, scale: Tensor, *, pertoken_scale: Tensor, output_dtype: torch.dtype,
    ) -> Tensor:
        assert w.shape == (128, 5248) and q.dtype == w.dtype == torch.int8
        assert scale.shape == (5248,) and pertoken_scale.shape == (q.size(0),)
        assert scale.dtype == output_dtype == torch.bfloat16
        return ((q.float() @ w.float()) * scale * pertoken_scale[:, None]).to(output_dtype)

    def npu_fused_infer_attention_score(
        self, query: Tensor, key: Tensor, value: Tensor, atten_mask: Tensor, **params: Any,
    ) -> tuple[Tensor, None]:
        assert params == dict(input_layout="BNSD", num_heads=8, num_key_value_heads=1, sparse_mode=0, scale=1 / 16)
        assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
        assert key.shape == value.shape and query.size(1) == 8 and key.size(1) == 1
        assert atten_mask.shape == (query.size(0), 1, query.size(2), key.size(2))
        self.calls.append((query.size(0), query.size(2), key.size(2)))
        output = F.scaled_dot_product_attention(query.float(), key.float(), value.float(),
                                               attn_mask=~atten_mask, enable_gqa=True)
        return output.bfloat16(), None


def test_w8a8_and_fia_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    ops = _Ops()
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    _compare("cpu")
    assert ops.calls == [(2, 9, 9), (2, 1, 10), (4, 1, 11)]


if __name__ == "__main__":
    importlib.import_module("torch_npu")
    _compare("npu")
