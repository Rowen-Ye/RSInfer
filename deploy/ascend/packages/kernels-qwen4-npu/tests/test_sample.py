"""Seeded CPU sampling and direct device greedy sampling go through the NPU catalog."""
from types import SimpleNamespace
from typing import Any

import torch
from core.kernels.unit import KernelCatalog
from kernels.qwen4_npu.unit import Unit
from kernels.reference.unit import Unit as BaseOps  # type: ignore[import-not-found]


def test_seeded_sampling_matches_catalog_reference() -> None:
    catalog = KernelCatalog(["npu"])

    def register(service: str, item: Any, label: str) -> Any:
        return catalog.register(item)

    ctx = SimpleNamespace(register=register, use=lambda key: catalog)
    BaseOps(ctx, {})
    Unit(ctx, {})
    name = "sample.seeded@1"
    assert catalog.select(name, {}).solution == "ascend." + name
    logits = torch.arange(24).reshape(2, 12).float() / 8
    for temp in ([1.0, 1.0], [0., 0.], [1., 0.]):
        for p, k in ((1.0, -1), (.8, 5)):
            args = (temp, [p, p], [k, k], [767, 1234], torch.tensor([11, 27]))
            target = catalog.resolve("reference." + name)(logits.clone(), *args)
            actual = catalog.call(name, {}, logits.clone(), *args)
            assert actual.dtype == torch.int32
            assert torch.equal(actual, target)


def test_gdn_window_selects_a_distinct_implementation() -> None:
    for enabled in (False, True):
        catalog = KernelCatalog(["npu"])
        ctx = SimpleNamespace(register=lambda service, item, label: catalog.register(item), use=lambda key: catalog)
        Unit(ctx, {"qwen4.gdn_decode_window": enabled})
        target = "ascend.qwen4.gdn_window@1" if enabled else "ascend.qwen4.gdn@1"
        assert catalog.solutions("qwen4.gdn@1") == [target]
        assert callable(catalog.resolve(target))
