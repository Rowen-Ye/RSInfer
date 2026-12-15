"""Test communication routing with an NPU-like device and a fake collective."""
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from worker.comm import unit


def test_hccl_join_and_reduce(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    handle = object()
    monkeypatch.setattr(unit.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(unit.dist, "init_process_group", lambda **kwargs: calls.append(kwargs["backend"]))
    def new_group(ranks: list[int], backend: str, **kw: Any) -> object:
        assert ranks == [0, 1]
        calls.append(backend)
        return handle

    def zero(n: int, device: str) -> str:
        return device

    monkeypatch.setattr(unit.dist, "new_group", new_group)
    monkeypatch.setattr(unit.dist, "all_reduce", lambda t, group: calls.append((t, group)))
    monkeypatch.setattr(torch, "zeros", zero)
    group = unit.join(2, 0, "file:///unused", "hccl", 10)
    tensor: Any = SimpleNamespace(device=SimpleNamespace(type="npu"), clone=lambda: "cloned")
    assert group.reduce(tensor) == "cloned"
    assert calls == ["gloo", "hccl", ("npu", handle), ("cloned", handle)]


@pytest.mark.parametrize("invalid", [None, -1])
def test_hccl_rejects_non_member_before_collective(monkeypatch: pytest.MonkeyPatch, invalid: Any) -> None:
    monkeypatch.setattr(unit.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(unit.dist, "init_process_group", lambda **kw: None)
    monkeypatch.setattr(unit.dist, "new_group", lambda *a, **kw: invalid)
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: pytest.fail("unjoined rank entered warmup"))
    with pytest.raises(RuntimeError, match="did not join"):
        unit.join(2, 0, "file:///unused", "hccl", 10)


def test_hccl_warmup_releases_only_failed_device_group(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = object()
    destroyed: list[object] = []
    monkeypatch.setattr(unit.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(unit.dist, "init_process_group", lambda **kw: None)
    monkeypatch.setattr(unit.dist, "new_group", lambda *a, **kw: handle)
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: "tensor")
    monkeypatch.setattr(unit.dist, "destroy_process_group", destroyed.append)

    def fail(tensor: Any, group: Any) -> None:
        assert group is handle
        raise RuntimeError("HCCL warmup failed")

    monkeypatch.setattr(unit.dist, "all_reduce", fail)
    with pytest.raises(RuntimeError, match="HCCL warmup failed"):
        unit.join(2, 0, "file:///unused", "hccl", 10)
    assert destroyed == [handle]
