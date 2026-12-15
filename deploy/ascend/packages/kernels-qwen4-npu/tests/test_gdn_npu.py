"""Run as a script for A3 numerics, under pytest for operator signatures and state writeback."""
from collections.abc import Iterator
from importlib import import_module
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from kernels.qwen4.gdn import gdn as reference
from kernels.qwen4_npu.gdn import decode_metadata, decode_op, gdn, prefill_op


@pytest.fixture(autouse=True)
def clear_fla_selection() -> Iterator[None]:
    prefill_op.cache_clear()
    decode_op.cache_clear()
    yield
    prefill_op.cache_clear()
    decode_op.cache_clear()


def _case(device: str, *, compare_window: bool = False) -> None:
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
    for counts in ([19, 6], [1, 1], [65, 1], [1, 1], [1, 1], [1]):
        # Finish with a real single-request step on the first lane's existing state.
        n = len(counts)
        conv, state, dc, ds = conv[:n], state[:n], dc[:n], ds[:n]
        other_conv, other_state = other_conv[:n], other_state[:n]
        before = ds.cpu().clone()
        print("GDN starting", counts, flush=True)
        x = torch.randn(sum(counts), 128).bfloat16()
        lens = torch.tensor(counts)
        if len(x) == n and decode_op() is not None:
            actual_lengths, slots = decode_metadata(lens.to(device))
            print("GDN recurrent lengths", actual_lengths.tolist(), "slots", slots.tolist(),
                  "state dtype", ds.dtype, flush=True)
        actual = gdn(x.to(device), dev, cfg, lens.to(device), dc, ds, host_lengths=tuple(counts))
        if compare_window:
            # Keep the candidate's own history across successive decode steps.
            other = gdn(x.to(device), dev, cfg, lens.to(device), other_conv, other_state, decode_window=True)
            for lhs, rhs in ((other, actual), (other_conv, dc), (other_state, ds)):
                torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
        expected = reference(x, w, cfg, lens, conv, state)
        cos = torch.nn.functional.cosine_similarity(expected.float(), actual.float().cpu())
        after = ds.cpu()
        state_cos = torch.nn.functional.cosine_similarity(state.flatten(1), after.flatten(1))
        lane_cos = [float(row.min()) for row in cos.split(counts)]
        change = (after - before).abs().flatten(1).amax(1)
        print("GDN by lane: output", lane_cos, "state", state_cos.tolist(),
              "state max change", change.tolist(), flush=True)
        print("GDN minimum cosine", float(cos.min()), "state", float(state_cos.min()), flush=True)
        assert (change > 0).all(), "a GDN test lane did not write back its recurrent state"
        assert float(cos.min()) > .99 and float(state_cos.min()) > .99
        assert torch.isfinite(ds).all() and torch.count_nonzero(ds) > 0


def _forbid_builtin(*args: Any, **kwargs: Any) -> None:
    pytest.fail("do not probe or dispatch the built-in GDN operators on A3")


def test_gdn_operator_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, state: torch.Tensor, *,
                  beta: torch.Tensor, g: torch.Tensor, scale: float, actual_seq_lengths: torch.Tensor,
                  ssm_state_indices: torch.Tensor) -> torch.Tensor:
        batch = len(q)
        calls.append(batch)
        assert actual_seq_lengths.dtype == ssm_state_indices.dtype == torch.int32
        assert actual_seq_lengths.tolist() == [0] + [1] * batch
        assert ssm_state_indices.tolist() == list(range(batch))
        assert state.dtype == g.dtype == torch.float32
        assert state.shape == (batch, 16, 128, 128) and state.count_nonzero() > 0
        assert q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        assert all(a.is_contiguous() for a in (q, k, v, state, g, beta, actual_seq_lengths, ssm_state_indices))
        assert (g <= 0).all() and (beta >= 0).all() and (beta <= 1).all()
        assert scale == 128 ** -.5
        for tensor in (q, k):
            torch.testing.assert_close(tensor.float().norm(dim=-1), torch.ones(batch, 8), atol=.005, rtol=0.)
        # Model the FLA in-place contract, including the leading zero in the lengths.
        slots = ssm_state_indices.long()
        prev = state[slots] * g[:, :, None, None].exp()
        key = k.float().repeat_interleave(2, 1).unsqueeze(-2)
        delta = (v.float() - (prev * key).sum(-1)) * beta.unsqueeze(-1)
        updated = prev + delta.unsqueeze(-1) * key
        state.index_copy_(0, slots, updated)
        return ((updated * q.float().repeat_interleave(2, 1).unsqueeze(-2)).sum(-1) * scale).bfloat16()

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_chunk_gated_delta_rule=_forbid_builtin, npu_recurrent_gated_delta_rule=_forbid_builtin))
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(recurrent_gated_delta_rule=recurrent))
    _case("cpu", compare_window=True)
    assert calls == [2] * 6 + [1] * 2


@pytest.mark.parametrize("available", [False, True])
def test_decode_without_compatible_fla_never_uses_torch_npu(available: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    def old_api(q: Any, k: Any, v: Any, state: Any, *, required_extra: Any, **kwargs: Any) -> None:
        pytest.fail("incompatible FLA signature")

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_recurrent_gated_delta_rule=_forbid_builtin))
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc",
                        SimpleNamespace(recurrent_gated_delta_rule=old_api) if available else None)
    _case("cpu")


@pytest.mark.parametrize("counts", [(19, 6), (1, 65, 128), (129,), (64, 63, 2)])
def test_no_native_chunk_probe_and_packed_state(counts: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    def trap(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unsafe native chunk operator called")

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_chunk_gated_delta_rule=trap))
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", None)
    torch.manual_seed(123)
    cfg = dict(linear_key_head_dim=4, linear_value_head_dim=6, linear_num_key_heads=1,
               linear_num_value_heads=2, rms_norm_eps=1e-6)
    w = {k + ".weight": torch.randn(n, 8) * .2 for k, n in
         [("in_proj_qkv", 20), ("in_proj_z", 12), ("in_proj_b", 2), ("in_proj_a", 2)]}
    w.update({"conv1d.weight": torch.randn(20, 1, 4), "A_log": torch.tensor([-7., 3.]),
              "dt_bias": torch.randn(2), "out_proj.weight": torch.randn(8, 12), "norm.weight": torch.ones(6)})
    x = torch.randn(sum(counts), 8)
    conv, state = torch.randn(len(counts), 3, 20), torch.randn(len(counts), 2, 6, 4)
    dc, ds = conv.clone(), state.clone()
    expected = reference(x, w, cfg, torch.tensor(counts), conv, state)
    actual = gdn(x, w, cfg, torch.tensor(counts), dc, ds)
    torch.testing.assert_close(dc, conv)
    torch.testing.assert_close(ds, state, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_incompatible_fla_signature_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    def old_fwd(q: Any, k: Any, v: Any, g: Any, beta: Any, required_extra: Any, **kwargs: Any) -> None:
        pytest.fail("signature checks must not execute any native op")

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(chunk_gated_delta_rule_fwd=old_fwd))
    assert prefill_op() is None


def test_fla_prefill_uses_a3_metadata_and_writes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    def fused(q: Any, k: Any, v: Any, g: Any, beta: Any, **kwargs: Any) -> Any:
        seen.append(1)
        assert q.shape == k.shape == (1, 66, 1, 128) and v.shape == (1, 66, 2, 128)
        assert q.dtype == k.dtype == beta.dtype == v.dtype == torch.bfloat16
        assert g.dtype == torch.float32 and g.shape == beta.shape == (1, 66, 2)
        assert kwargs["cu_seqlens"] == (0, 65, 66)
        assert kwargs["chunk_indices"] == (0, 0, 0, 1, 1, 0)
        assert kwargs["layout"] == "BSND" and kwargs["chunk_size"] == 64
        assert kwargs["state_v_first"] and kwargs["output_final_state"]
        assert kwargs["use_qk_l2norm_in_kernel"] and not kwargs["use_beta_sigmoid_in_kernel"]
        assert not kwargs["use_exp2"] and kwargs["scale"] == 128 ** -.5
        assert kwargs["initial_state"].dtype == torch.bfloat16
        assert float(q.float().norm(dim=-1).max()) > 2.0
        return v, kwargs["initial_state"] + 2, None

    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", SimpleNamespace(chunk_gated_delta_rule_fwd=fused))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    torch.manual_seed(9)
    cfg = dict(linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=1,
               linear_num_value_heads=2, rms_norm_eps=1e-6)
    w = {k + ".weight": torch.randn(n, 8).bfloat16() for k, n in
         [("in_proj_qkv", 512), ("in_proj_z", 256), ("in_proj_b", 2), ("in_proj_a", 2)]}
    w.update({"conv1d.weight": torch.randn(512, 1, 4).bfloat16(), "A_log": torch.randn(2),
              "dt_bias": torch.randn(2), "out_proj.weight": torch.randn(8, 256).bfloat16(),
              "norm.weight": torch.ones(128).bfloat16()})
    state = torch.ones(2, 2, 128, 128)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "tolist", lambda *a: pytest.fail("read device counts on host"))
        out = gdn(torch.randn(66, 8).bfloat16(), w, cfg, torch.tensor([65, 1]),
                  torch.zeros(2, 3, 512).bfloat16(), state, host_lengths=(65, 1))
    assert seen == [1] and out.shape == (66, 8) and state.eq(3).all()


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
    prefill = "fla_npu.chunk64" if prefill_op() is not None else "torch.chunk64"
    print("GDN prefill backend:", prefill, flush=True)
    print("GDN decode backend:", "fla_npu.recurrent" if decode_op() is not None else prefill, flush=True)
    _case("npu", compare_window=parser.parse_args().compare_window)
