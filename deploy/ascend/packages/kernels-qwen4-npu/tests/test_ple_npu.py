"""Check the native RMSNorm ABI offline. Run directly for A3/CANN parity."""

import sys
from importlib import import_module

import pytest
import torch
import torch.nn.functional as F

from kernels.qwen4 import ple as reference
from kernels.qwen4_npu import ple as ascend


@torch.inference_mode()
def _compare_hc(device: str) -> None:
    torch.manual_seed(19)
    cfg = dict(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
    x = torch.randn(5, 8192).bfloat16()
    w = {
        "hc_norm.weight": (torch.randn(8192) * 0.1).bfloat16(),
        "input_mix_weight_down.weight": (torch.randn(256, 8192) * 0.01).bfloat16(),
        "input_mix_weight_up.weight": (torch.randn(8192, 256) * 0.01).bfloat16(),
        "block_inject_weight.weight": (torch.randn(4, 8192) * 0.01).bfloat16(),
    }
    for combine in (True, False):
        if not combine:
            del w["block_inject_weight.weight"]
        target, factors = reference.hc(x, w, cfg)
        actual, injection = ascend.hc(x.to(device), {k: v.to(device) for k, v in w.items()}, cfg)
        torch.testing.assert_close(actual.cpu(), target, atol=0.02, rtol=0.02)
        if factors is not None:
            assert injection is not None
            torch.testing.assert_close(injection.cpu(), factors, atol=0.02, rtol=0.02)
        else:
            assert injection is None


@torch.inference_mode()
def _compare_ple(device: str) -> None:
    torch.manual_seed(123)
    cfg = dict(hc_count=4, hidden_size=128, rms_norm_eps=1e-6, ple_conv_kernel_size=4,
               ngram_size=3, heads_per_ngram=2, ple_embed_dim=256, eos_token_id=0)
    w = {
        "ple_embedding.layer_multipliers": torch.tensor([2**61 + 3, 5, 7]),
        "ple_embedding.ngram_heads_vocab_sizes": torch.tensor([7, 11, 13, 17]),
        "ple_embedding.ngram_heads_offsets": torch.tensor([0, 7, 18, 31]),
        "ple_embedding.ngram_embedding.weight": torch.randint(-128, 128, (48, 64), dtype=torch.int8),
        "ple_embedding.ngram_embedding.scale": torch.rand(48, 2) / 128,
        "key_proj.weight": (torch.randn(512, 256) * 0.05).bfloat16(),
        "value_proj.weight": (torch.randn(128, 256) * 0.05).bfloat16(),
        "norm_key.weight": (torch.randn(512) * 0.1).bfloat16(),
        "norm_query.weight": (torch.randn(512) * 0.1).bfloat16(),
        "norm_conv.weight": (torch.randn(512) * 0.1).bfloat16(),
        "conv1d.weight": (torch.randn(512, 1, 4) * 0.2).bfloat16(),
    }
    device_weights = {k: v if k.startswith("ple_embedding.") else v.to(device) for k, v in w.items()}
    history = torch.tensor([[0, 0], [4, 2]])
    conv = torch.randn(2, 9, 512).bfloat16()
    device_history, device_conv = history.to(device, copy=True), conv.to(device, copy=True)
    for counts in ([10, 2], [1, 1]):
        ids = torch.arange(sum(counts)) % 5
        x = torch.randn(ids.numel(), 512).bfloat16()
        starts, lengths = torch.tensor([0, counts[0]]), torch.tensor(counts)
        expected = reference.ple(x, ids, w, cfg, starts, lengths, history, conv)
        output = ascend.ple(x.to(device), ids.to(device), device_weights, cfg,
                            starts.to(device), lengths.to(device), device_history, device_conv)
        torch.testing.assert_close(output.cpu(), expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(device_history.cpu(), history)
        torch.testing.assert_close(device_conv.cpu(), conv, atol=0.02, rtol=0.02)


class _NativeNorm:
    @staticmethod
    def npu_rms_norm(groups: torch.Tensor, gamma: torch.Tensor, *, epsilon: float) -> tuple[torch.Tensor, None]:
        assert groups.ndim == 2 and gamma.shape == (groups.shape[1],)
        assert groups.dtype == gamma.dtype == torch.float32
        assert torch.equal(gamma, torch.ones_like(gamma))
        return F.rms_norm(groups, (gamma.numel(),), gamma, eps=epsilon), None


def test_hc_projection_and_final_mixer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", _NativeNorm())
    monkeypatch.setattr(ascend, "_has_text_gr", lambda: False)
    _compare_hc("cpu")


def test_ple_host_table_and_device_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", _NativeNorm())
    _compare_ple("cpu")


if __name__ == "__main__":
    import_module("torch_npu")
    _compare_hc("npu")
    _compare_ple("npu")
