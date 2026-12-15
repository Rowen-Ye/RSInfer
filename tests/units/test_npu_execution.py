"""Exercise NPU completion markers at the vendor API boundary without requiring hardware."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from executors.pytorch.unit import Mark
from platforms.torch_eager import TorchEagerPlatform
from tests.units.support.eager_executor import exercise_eager_executor


def test_npu_mark_waits_for_device_completion_and_uses_device_time(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing
            self.done = False
            self.stream: Any = None
            events.append(self)

        def record(self, stream: Any) -> None:
            self.stream = stream

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            for event in events[:events.index(self) + 1]:
                event.done = True

        def elapsed_time(self, later: Event) -> float:
            assert self.done and later.done
            return 2.5

    device: Any = SimpleNamespace(type="npu", index=0)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=Event, current_stream=lambda d: "npu-stream"), raising=False)
    begin, end = Mark(device), Mark(device)
    assert not end.passed()
    end.wait()
    assert begin.passed() and end.passed()
    assert begin.us_until(end) == 2500.0
    assert [event.stream for event in events] == ["npu-stream", "npu-stream"]


def test_cpu_marks_remain_host_clock_markers() -> None:
    begin, end = Mark(torch.device("cpu")), Mark(torch.device("cpu"))
    assert begin.event is None and end.event is None
    assert end.passed() and begin.us_until(end) >= 0


def test_eager_executor_smoke_has_a_working_cpu_reference() -> None:
    exercise_eager_executor(TorchEagerPlatform())


@pytest.mark.parametrize("enabled", [False, True])
def test_decode_stages_each_pending_result_until_its_own_event(
    monkeypatch: pytest.MonkeyPatch, enabled: bool,
) -> None:
    from core.contracts.columns import Column
    from core.contracts.records import BatchPlan, RowDelta, Sampled, StateOps
    from core.ipc.records import decode_record, read_sections
    from core.worker.unit import Taken, WorkerLoop
    from executors.pytorch import unit

    order: list[str] = []
    device = SimpleNamespace(type="npu")
    samples = iter([3, 5])

    class Tokens:
        def __init__(self, value: int) -> None:
            self.value = value

        def to(self, target: str) -> torch.Tensor:
            assert target == "cpu"
            order.append("sync")
            return torch.tensor([self.value])

    class Host:
        def __init__(self) -> None:
            self.done = False

        def copy_(self, source: Tokens, *, non_blocking: bool) -> None:
            assert non_blocking
            self.value = source.value
            order.append("d2h")

        def tolist(self) -> list[int]:
            assert self.done
            return [self.value]

    hosts: list[Host] = []

    def allocate(src: Tokens, *, device: str, pin_memory: bool) -> Host:
        assert device == "cpu" and pin_memory
        hosts.append(Host())
        return hosts[-1]

    timeline: list[Any] = []

    class Fence:
        def __init__(self) -> None:
            self.host = hosts[-1] if hosts else None
            self.done = False
            timeline.append(self)
            order.append("mark")

        def passed(self) -> bool:
            return self.done

        def us_until(self, later: Any) -> float:
            assert later.done
            return 0.0

        def wait(self) -> None:
            # Waiting on a stream completes all earlier marks, including the begin mark.
            for event in timeline[:timeline.index(self) + 1]:
                event.done = True
                if event.host:
                    event.host.done = True
            order.append("wait")

    class Last:
        device: Any

        def __getitem__(self, rows: torch.Tensor) -> torch.Tensor:
            return rows

    last = Last()
    last.device = device
    batch = SimpleNamespace(binding=SimpleNamespace(buffers=lambda: {"last_token": last}),
                            check=lambda *_: None, apply=lambda *_: None, record=lambda *_: None,
                            sampling=lambda *_: None, invalidate=lambda: None)
    plans: Any = SimpleNamespace(required=False, buckets=lambda _: [],
                                 get=lambda _: SimpleNamespace(run=lambda *_: torch.zeros(1, 8)))
    sampler = SimpleNamespace(sample=lambda *_: Tokens(next(samples)))
    executor = unit.PyTorchExecutor(TorchEagerPlatform(), batch, plans, sampler, {}, npu_decode_io=enabled)
    executor.row_index = torch.arange(2)
    monkeypatch.setattr(unit, "on_device", lambda tensor, _: tensor)
    monkeypatch.setattr(executor, "_mark", lambda _: Fence())
    monkeypatch.setattr(torch, "empty_like", allocate)
    plan = BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [2]),
                     Column.of("i64", []), Column.of("u8", [1]), "decode", 0)
    first, second = (executor.submit(i, RowDelta(), plan, StateOps()) for i in (1, 2))
    assert isinstance(first, unit.Step) and isinstance(second, unit.Step)
    assert first.ready() == second.ready() == (not enabled)
    assert first.tokens is not second.tokens
    assert order == (["mark", "d2h", "mark"] if enabled else ["mark", "sync", "mark", "wait"]) * 2
    # A reload can arrive with two results in flight. The old worker must drain
    # both in plan order before its executor and the host buffers are released.
    answers: list[bytes] = []
    writer: Any = SimpleNamespace(write=lambda data, timeout: answers.append(data) is None)
    reader: Any = SimpleNamespace()
    worker = WorkerLoop(executor, reader, writer, rank=0)
    worker.taken.extend([Taken(1, first), Taken(2, second)])
    assert worker.quiesce() == 2
    assert first.ready() and second.ready() and worker.failures == 0
    assert not worker.taken and not worker.outbox
    sampled = [read_sections(decode_record(data), {Sampled.SECTION: Sampled}).unwrap()[Sampled.SECTION]
               for data in answers]
    assert [list(item.tokens.values()) for item in sampled] == [[3], [5]]
