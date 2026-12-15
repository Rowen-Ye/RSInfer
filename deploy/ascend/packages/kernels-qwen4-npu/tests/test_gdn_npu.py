"""Run as a script for A3 numerics, under pytest for operator signatures and state writeback."""
from importlib import import_module
import sys
from typing import Any

import pytest
import torch
from kernels.qwen4.gdn import gdn as reference
from kernels.qwen4_npu.gdn import gdn


def _case(device: str, oracle: bool, *, compare_window: bool = False) -> None:
    torch.manual_seed(88)
    cfg = dict(linear_num_key_heads=8, linear_num_value_heads=16, linear_key_head_dim=128,
               linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
    w = {k + ".weight": (torch.randn(n, 128) * .05).bfloat16() for k, n in
         [("in_proj_qkv", 4096), ("in_proj_z", 2048), ("in_proj_b", 16), ("in_proj_a", 16)]}
    w.update({"conv1d.weight": torch.randn(4096, 1, 4).bfloat16(), "A_log": torch.randn(16).bfloat16(),
              "dt_bias": torch.randn(16).bfloat16(), "out_proj.weight": (torch.randn(128, 2048) * .02).bfloat16(),
              "norm.weight": torch.ones(128, dtype=torch.bfloat16)})
    dev = {k: v.to(device) for k, v in w.items()}
    conv, state = torch.zeros(2, 3, 4096, dtype=torch.bfloat16), torch.zeros(2, 16, 128, 128)
    dc, ds = conv.clone().to(device), state.clone().to(device)
    other_conv, other_state = dc.clone(), ds.clone()
    for step, counts in enumerate([[19, 6], [1, 1]] + ([[1, 1], [1, 1]] if compare_window else [])):
        x = torch.randn(sum(counts), 128).bfloat16()
        lens = torch.tensor(counts)
        actual = gdn(x.to(device), dev, cfg, lens.to(device), dc, ds)
        if compare_window:
            # Keep the candidate's own history across successive decode steps.
            other = gdn(x.to(device), dev, cfg, lens.to(device), other_conv, other_state, decode_window=True)
            for lhs, rhs in ((other, actual), (other_conv, dc), (other_state, ds)):
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
        if oracle:
            expected = reference(x, w, cfg, lens, conv, state)
            cos = torch.nn.functional.cosine_similarity(expected.float(), actual.float().cpu())
            print("GDN minimum cosine", float(cos.min()))
            assert float(cos.min()) > .99
            assert torch.isfinite(ds).all() and torch.count_nonzero(ds) > 0
        else:
            assert ds.eq(step + 1).all()


def test_gdn_operator_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    class Runtime:
        @staticmethod
        def npu_chunk_gated_delta_rule(q: Any, k: Any, v: Any, **kwargs: Any) -> Any:
            assert kwargs["actual_seq_lengths"].tolist() == [19, 6]
            assert kwargs["initial_state"].dtype == v.dtype == torch.bfloat16
            assert kwargs["g"].dtype == torch.float32
            return v, torch.ones_like(kwargs["initial_state"])

        @staticmethod
        def npu_recurrent_gated_delta_rule(q: Any, k: Any, v: Any, state: Any, **kwargs: Any) -> Any:
            assert kwargs["ssm_state_indices"].tolist() == [0, 1]
            assert state.dtype == torch.bfloat16
            state.add_(1)
            return v
    monkeypatch.setitem(sys.modules, "torch_npu", Runtime())
    _case("cpu", False, compare_window=True)


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_one_token_window_matches_packed_history(batch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from kernels.qwen4_gdn import project

    torch.manual_seed(120 + batch)
    cfg = dict(linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=1, linear_num_value_heads=2)
    w = {k + ".weight": torch.randn(n, 8).bfloat16() for k, n in
         [("in_proj_qkv", 16), ("in_proj_z", 8), ("in_proj_b", 2), ("in_proj_a", 2)]}
    w.update({"conv1d.weight": torch.randn(16, 1, 4).bfloat16(), "A_log": torch.randn(2), "dt_bias": torch.randn(2)})
    conv = torch.randn(batch, 3, 16).bfloat16()
    other = conv.clone()
    for step in (3, 1, 1, 1):
        lengths = torch.ones(batch, dtype=torch.long)
        lengths[0] = step
        x = torch.randn(int(lengths.sum()), 8).bfloat16()
        expected = project(x, w, cfg, lengths, conv)
        with monkeypatch.context() as mp:
            if step == 1:
                mp.setattr(torch, "repeat_interleave", lambda *a, **kw: pytest.fail("built packed indices"))
            actual = project(x, w, cfg, lengths, other, decode_window=True)
        assert torch.equal(conv, other)
        for left, right in zip(expected, actual, strict=True):
            assert torch.equal(left, right)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-window", action="store_true")
    import_module("torch_npu")
    _case("npu", True, compare_window=parser.parse_args().compare_window)
