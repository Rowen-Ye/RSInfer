"""Regression tests for test isolation around lazily imported platform modules."""
from __future__ import annotations

import inspect
import sys
from types import ModuleType
from typing import Any

import pytest

from tests.conftest import _isolate_imports


def test_isolation_never_resolves_lazy_package_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    accesses: list[str] = []

    class LazyModule(ModuleType):
        def __getattr__(self, name: str) -> Any:
            accesses.append(name)
            if name == "__path__":
                sys.modules["_test_late_backend"] = ModuleType("_test_late_backend")
            raise AttributeError(name)

    lazy = LazyModule("_test_lazy_backend")
    package = ModuleType("_test_package")
    vars(package)["__path__"] = ["original"]
    monkeypatch.setitem(sys.modules, lazy.__name__, lazy)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    # A disabled import can leave a None sentinel, even when there is no module dict.
    monkeypatch.setitem(sys.modules, "_test_disabled", None)  # type: ignore[arg-type]
    isolation = inspect.unwrap(_isolate_imports)()
    next(isolation)
    vars(package)["__path__"].append("snapshot")
    sys.modules["_test_temporary"] = ModuleType("_test_temporary")
    with pytest.raises(StopIteration):
        next(isolation)
    assert not accesses
    assert "_test_temporary" not in sys.modules
    assert vars(package)["__path__"] == ["original"]
