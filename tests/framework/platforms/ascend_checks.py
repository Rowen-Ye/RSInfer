"""Explicit A3 checks: run this file with pytest; never skip missing NPU hardware."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest
import torch
from msgspec.structs import replace

from platforms.npu_eager import NpuEagerPlatform
from tests.framework.cluster.harness import build_tree, cluster, proc, role, topology
from tests.units.support.eager_executor import exercise_eager_executor
from unit.runtime import InstanceState

# Register the backend before the import-isolation fixture takes its snapshot.
importlib.import_module("torch_npu")


def test_npu_buffers_views_stream_and_release() -> None:
    platform = NpuEagerPlatform()
    buf = platform.alloc(0, 0, shape=(2, 3), dtype="f32")
    vr = platform.reserve(64, 0)
    try:
        tensor = platform.tensor(buf)
        assert tensor.device.type == "npu" and tensor.shape == (2, 3)
        tensor.copy_(torch.arange(6, device=tensor.device).view(2, 3))
        platform.map(vr, 0, 32)
        view = platform.tensor(vr.view(0, (8,), "f32"))
        view.fill_(2)
        assert platform.stream(0).raw is not None
        platform.synchronize(0)
        assert tensor.cpu().tolist() == [[0, 1, 2], [3, 4, 5]]
        assert view.cpu().tolist() == [2] * 8
        assert view.data_ptr() == vr.base
        with pytest.raises(NotImplementedError, match="eagerly"):
            platform.graph()
    finally:
        platform.synchronize(0)
        platform.free(buf)
    with pytest.raises(RuntimeError, match="double free"):
        platform.free(buf)


def test_npu_executor_prefill_decode_and_completion() -> None:
    exercise_eager_executor(NpuEagerPlatform())


def test_worker_loads_npu_platform_before_its_tensor_unit(tmp_path: Path) -> None:
    async def main() -> None:
        async with cluster(tmp_path, ["host-a"]) as c:
            identity, files = c.ingest(build_tree(tmp_path))
            topo = topology(tmp_path, ["host-a"], ["host-a"], [
                replace(role("worker", ["toyc.tunable", "toyc.tensor"]), platform="npu_eager"),
            ])
            (await c.sup.apply_topology(topo, identity, files, c.plan_for(identity))).unwrap()
            worker = proc("host-a", "worker", 0)
            [status] = c.sup.status()
            assert {unit.unit: unit.state for unit in status.units}["toyc.tensor"] == InstanceState.ACTIVE
            assert "tensor npu_eager torch.Tensor (2, 3) npu 9.0" in c.log_of(worker)
            await c.sup.stop_all()

    asyncio.run(main())
