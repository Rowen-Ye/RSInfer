"""Ascend eager tensors with the existing torch buffer and virtual-range contracts."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import torch

from platforms.base import DeviceInfo, Platform, PlatformInfo
from platforms.torch_eager import TorchEagerPlatform, TorchStream


class NpuEagerPlatform(TorchEagerPlatform):
    def __init__(self) -> None:
        try:
            self._runtime = importlib.import_module("torch_npu")
        except ImportError as exc:
            raise RuntimeError("npu_eager requires an importable torch_npu runtime") from exc
        self._npu: Any = getattr(torch, "npu", None)
        if self._npu is None or not self._npu.is_available():
            raise RuntimeError("npu_eager was asked for NPU, but torch sees no NPU device")
        super().__init__()
        if not self._devices:
            raise RuntimeError("npu_eager was asked for NPU, but torch sees no NPU device")

    def _probe(self) -> list[DeviceInfo]:
        return [DeviceInfo(i, str(self._npu.get_device_name(i)),
                           int(self._npu.get_device_properties(i).total_memory), ["npu"])
                for i in range(self._npu.device_count())]

    def _device(self, device: int) -> torch.device:
        if not 0 <= device < len(self._devices):
            raise ValueError(f"no device {device}")
        return torch.device("npu", device)

    def stream(self, device: int) -> TorchStream:
        target = self._device(device)
        return TorchStream(device, self._npu.current_stream(target))

    def synchronize(self, device: int) -> None:
        target = self._device(device)
        self._npu.synchronize(target)

    def info(self) -> PlatformInfo:
        return PlatformInfo("npu_eager", {"torch": str(torch.__version__),
                                        "torch_npu": str(getattr(self._runtime, "__version__", "")),
                                        "device": "npu"})


if TYPE_CHECKING:
    _: type[Platform] = NpuEagerPlatform
