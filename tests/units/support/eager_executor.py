"""Shared platform exercise for the executor and the on-device A3 checks."""
from __future__ import annotations
from typing import Any
import torch

from core.contracts.columns import Column
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateOps
from core.contracts.sampling import SamplingParams
from executors.pytorch.unit import PyTorchExecutor, Step
from worker.batch.unit import PersistentBatch


def exercise_eager_executor(platform: Any) -> None:
    """Run real batch preparation, sampling, completion and decode on a supplied platform."""
    class Eager:
        def run(self, batch: Any, plan: Any, input_ids: torch.Tensor, positions: torch.Tensor,
                last_index: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros((len(last_index), 8), device=input_ids.device)
            logits[:, 3] = 1
            return logits

    class Plans:
        required = False

        def get(self, key: Any) -> Eager:
            return Eager()

        def buckets(self, phase: str) -> list[int]:
            return []

    class Sampler:
        def sample(self, logits: torch.Tensor, sampling: Any, positions: torch.Tensor) -> torch.Tensor:
            return logits.argmax(dim=-1)

    batch = PersistentBatch(platform, max_rows=2, max_context_len=16, page_size=8)
    executor = PyTorchExecutor(platform, batch, Plans(), Sampler(), {})  # type: ignore[arg-type]
    try:
        step = executor.submit(
            1, RowDelta(full=True, added=[AddedRow(0, 1, SamplingParams(temperature=0.0))]),
            BatchPlan(Column.of("i32", [0]), Column.of("i32", [2]), Column.of("i32", [0]),
                      Column.of("i64", [4, 5]), Column.of("u8", [0]), "prefill", 0), StateOps(),
        )
        assert isinstance(step, Step) and step.ready() and step.tokens.device.type == "cpu"
        assert list(step.finish().tokens.values()) == [3]
        assert step.stats().device_us >= 0
        step = executor.submit(
            2, RowDelta(),
            BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [2]),
                      Column.of("i64", []), Column.of("u8", [1]), "decode", 0), StateOps(),
        )
        assert isinstance(step, Step) and step.ready() and step.tokens.device.type == "cpu"
        assert list(step.finish().tokens.values()) == [3]
        assert step.stats().device_us >= 0
    finally:
        executor.synchronize()
        for buf in batch.allocated:
            platform.free(buf)
