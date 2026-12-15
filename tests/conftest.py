from __future__ import annotations

import sys
from collections.abc import Generator
from types import ModuleType

import pytest

from tests.framework.support import events


def _package_path(module: object) -> list[str] | None:
    # sys.modules may contain blocked imports (None) or lazy backend proxies.
    if not isinstance(module, ModuleType):
        return None
    path = vars(module).get("__path__")
    return path if isinstance(path, list) else None


@pytest.fixture(autouse=True)
def _isolate_imports() -> Generator[None]:
    """Each test gets back the sys.path, sys.modules (the same module objects) and package search
    paths it started with: units are imported into the test process, and a control plane run in it
    points packages at its snapshots and loads unit code from them only."""
    path = list(sys.path)
    modules = dict(sys.modules)
    # A dynamic __path__ lookup can import torch_npu.dynamo backends during setup.
    # Only real packages with mutable, already-materialized paths need restoring.
    package_paths = {name: list(p) for name, m in modules.items() if (p := _package_path(m)) is not None}
    events.clear()
    yield
    sys.path[:] = path
    for name in set(sys.modules) - set(modules):
        del sys.modules[name]
    for name, mod in modules.items():  # dropped or replaced by a reload: the test's own copies again
        if sys.modules.get(name) is not mod:
            sys.modules[name] = mod
            parent, _, child = name.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, mod)
    for name, p in package_paths.items():
        m = sys.modules.get(name)
        if (current := _package_path(m)) is not None:
            current[:] = p
