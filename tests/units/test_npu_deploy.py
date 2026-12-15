"""NPU deployment and package selection must not silently create CPU/CUDA workers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from deploy import rsinfer
from deploy.pkg.env import TargetProfile, merge_profile, probe_environment, profile_matches_local_host
from deploy.pkg.manifest import CompatSpec, PackageManifest
from deploy.pkg.env import check_compat
from deploy.rsinfer import parser, rank_gpus, serve_command


def test_npu_topology_keeps_npu_worker_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"architectures": ["ToyForCausalLM"]}')
    recipe = SimpleNamespace(SERVED_NAME="toy", WORKER_ENV={"NPU_TEST": "1"},
                             config=lambda args, cfg, model: {})
    monkeypatch.setattr(rsinfer, "recipe_for", lambda *args, **kwargs:
                        SimpleNamespace(module=recipe, package_name="toy"))
    monkeypatch.setattr(rsinfer, "_ensure_source_workspace", lambda *args, **kwargs: rsinfer.REPO)
    monkeypatch.setattr(rsinfer, "worker_units", lambda *args: [])
    monkeypatch.setattr(rsinfer, "declared_config_keys", lambda *args: set())
    args = parser().parse_args(["serve", str(model), "--dummy", "--device", "npu", "--run", str(tmp_path / "run")])
    topo, config, _, _ = rsinfer.plan(args)
    worker = next(role for role in json.loads(topo.read_text())["roles"] if role["name"] == "worker")
    assert worker["platform"] == "npu_eager" and worker["platform_options"] == {}
    assert worker["env"] == {"NPU_TEST": "1"}
    assert json.loads(config.read_text())["plan.cuda_graph"] == "off"


def test_npu_serve_selects_npu_platform_and_visible_device_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    args = parser().parse_args(["serve", "--device", "npu", "--gpus", "1,0"])
    assert rank_gpus(args) == [1, 0]
    command = serve_command(args, Path("topology.json"), Path("config.json"), {})
    assert json.loads(command[command.index("--platform") + 1]) == {"name": "npu_eager"}
    default = parser().parse_args(["serve", "--device", "npu"])
    assert rank_gpus(default) == [0]


def test_npu_required_cuda_graphs_are_rejected() -> None:
    args = parser().parse_args(["serve", "--device", "npu", "--cuda-graph", "required"])
    with pytest.raises(SystemExit, match="NPU|npu"):
        serve_command(args, Path("topology.json"), Path("config.json"), {})


@pytest.mark.parametrize("devices", ["-1", "0,0"])
def test_npu_deployment_rejects_invalid_indices(devices: str) -> None:
    args = parser().parse_args(["serve", "--device", "npu", f"--gpus={devices}"])
    with pytest.raises(SystemExit, match="NPU|device"):
        rank_gpus(args)


def test_npu_package_profile_drops_cuda_identity() -> None:
    args = parser().parse_args(["pkg", "init", "-w", "unused-ws", "--device", "npu", "--arch", "Ascend910"])
    assert args.device == "npu"
    previous = TargetProfile(device="cuda", arch="sm100", cuda_version="13.0")
    profile = merge_profile(previous, device="npu")
    assert (profile.device, profile.arch, profile.cuda_version) == ("npu", "", "")
    explicit = probe_environment(device="npu", arch="Ascend910", detect_runtimes=False)
    assert (explicit.device, explicit.arch, explicit.cuda_version) == ("npu", "ascend910", "")


def test_npu_environment_is_detected_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        is_available=lambda: True, get_device_name=lambda index: "Ascend910",
    ), raising=False)
    profile = probe_environment(detect_runtimes=False)
    assert (profile.device, profile.arch, profile.cuda_version) == ("npu", "ascend910", "")
    assert profile_matches_local_host(profile)


def test_npu_profile_does_not_admit_cuda_kernel_packages(tmp_path: Path) -> None:
    profile = TargetProfile(device="npu", arch="ascend910")
    npu = PackageManifest(root=tmp_path, name="npu-kernels", version="0.1.0", category="kernel", description="NPU",
                          compat=CompatSpec(devices=("npu",), archs=("ascend910",)))
    cuda = PackageManifest(root=tmp_path, name="cuda-kernels", version="0.1.0", category="kernel", description="CUDA",
                           compat=CompatSpec(devices=("cuda",), archs=("sm100",)))
    assert check_compat(npu, profile).compatible
    assert not check_compat(cuda, profile).compatible


def test_npu_operator_reports_native_signal_and_checks_peers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signal
    import subprocess
    from typing import Any
    from deploy.ascend import validate

    def run(args: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert args[1:4] == ("-u", "-X", "faulthandler")
        code = -signal.SIGSEGV if args[-1].endswith("test_gdn_npu.py") else 0
        if code:
            kwargs["stderr"].write("Fatal Python error: Segmentation fault\n")
        return subprocess.CompletedProcess(args, code)

    monkeypatch.setattr(validate.subprocess, "run", run)
    result: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="gdn.*SIGSEGV"):
        validate.check_operators(tmp_path, tmp_path / "engine", result)
    ops = result["operators"]
    assert ops["gdn"] == {"returncode": -11, "exit_code": 139, "signal": "SIGSEGV"}
    assert all(ops[op]["returncode"] == 0 for op in ("ple", "attention", "moe"))
    assert "Segmentation fault" in (tmp_path / "gdn.log.stderr").read_text()
