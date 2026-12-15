"""Build a writable, offline RSInfer workspace with pinned upstream base packages."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

COMMIT = "71a35abd8eebbad4bac7c87556046989c4d6a3f6"
DIGEST = "f6acdabef13e49817b964136ae13e3a05364d1fec922599fc2ddc1fad6fa57c2"
URL = f"https://codeload.github.com/open-agent-infra/rsinfer-packages/tar.gz/{COMMIT}"
PORTABLE = ("kernels/reference", "layers/common", "states/kv-paged", "states/swa-slots",
            "policies/fcfs", "policies/prefill-first")
HERE = Path(__file__).resolve().parent


def extract(archive: Path, stage: Path) -> Path:
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"unexpected rsinfer-packages archive, expected SHA-256 {DIGEST}")
    prefix = f"rsinfer-packages-{COMMIT}/packages/"
    with tarfile.open(archive) as src:
        members = [m for m in src if m.isfile() and any(m.name.startswith(prefix + p + "/") for p in PORTABLE)]
        src.extractall(stage, members=members, filter="data")
    base = stage / prefix
    for rel in PORTABLE:
        path = base / rel / "package.toml"
        manifest = path.read_text()
        original = 'devices = ["cpu", "cuda"]'
        if original not in manifest:
            raise ValueError(f"unknown device declaration in {rel}")
        path.write_text(manifest.replace(original, 'devices = ["cpu", "cuda", "npu"]'))
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Pinned tarball, supplied in the A3 bundle")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    args = parser.parse_args()
    if args.workspace.exists():
        raise SystemExit("choose a new workspace to preserve local edits")
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        archive = args.archive
        if not archive:
            archive = stage / "packages.tgz"
            with urlopen(URL, timeout=60) as remote:
                archive.write_bytes(remote.read())
        upstream = extract(archive, stage)
        names = ["qwen4", "kernels-qwen4"]
        if args.device == "npu":
            names.append("kernels-qwen4-npu")
        subprocess.run([sys.executable, str(HERE.parent / "rsinfer.py"), "pkg", "install",
                        *(str(upstream / rel) for rel in PORTABLE),
                        *(str(HERE / "packages" / name) for name in names),
                        "--workspace", str(args.workspace), "--device", args.device, "--no-recommends",
                        "--mode", "copy", "--no-builtin", "--offline"], check=True)


if __name__ == "__main__":
    main()
