"""Validate a complete, local ModelSlim checkpoint without allocating weights or executing repository Python."""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent


def check(root: Path, *, sha256: bool = False) -> dict[str, Any]:
    from models.qwen4_config import Layout, PREFIX
    from frontend.tokenizer.unit import HFTokenizer
    from frontend.interfaces import Message
    manifest = json.loads((HERE / "weights.json").read_text())
    missing = [name for name in manifest if not (root / name).is_file()]
    if missing:
        raise ValueError(f"missing files: {missing}")
    for name, item in manifest.items():
        path = root / name
        if path.suffix == ".safetensors" and path.stat().st_size != item["bytes"]:
            raise ValueError(f"wrong shard size: {name}")
        if sha256:
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"SHA256 mismatch: {name}")
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    if cfg["num_hidden_layers"] != 40 or cfg["num_experts"] != 256 or "fixture_shard_rows" in cfg:
        raise ValueError("expected Qwen4-35B-A3B 40-layer text checkpoint")
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    q = json.loads((root / "quant_model_description.json").read_text())
    shards = set(index.values())
    if shards != {f.name for f in root.glob("*.safetensors")} or len(shards) != 14:
        raise ValueError("need exactly the fourteen indexed .safetensors shards")
    layout = Layout(cfg, 0, 1)
    expected = set(layout.sources)
    keys = {k for k in index if k.startswith(PREFIX) or k == "lm_head.weight"}
    if expected != keys:
        raise ValueError(f"text key mismatch: {sorted(expected ^ keys)[:6]}")
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    for shard in sorted(shards):
        with (root / shard).open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError(f"invalid safetensors header in {shard}")
            header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if index.get(name) != shard or name in seen:
                raise ValueError(f"wrong or duplicate shard for {name}")
            seen.add(name)
            if name not in expected:
                continue
            spec = layout.sources[name]
            if tuple(info["shape"]) != spec.shape or info["dtype"].lower() != spec.fmt:
                raise ValueError(f"invalid layout: {name}")
            if ".mlp.experts." in name and q.get(name) != "W4A8_DYNAMIC":
                raise ValueError(f"expected W4A8_DYNAMIC for {name}")
            if ".self_attn." in name and spec.fmt == "i8" and q.get(name) != "W8A8_DYNAMIC":
                raise ValueError(f"expected W8A8_DYNAMIC for {name}")
            counts[spec.fmt] += 1
    if seen != set(index):
        raise ValueError("index refers to absent tensors")
    tokenizer = HFTokenizer(str(root / "tokenizer-compat"), str(root))
    ids = tokenizer.chat([Message("user", "你好")])
    if not ids or max(ids) >= cfg["vocab_size"] or not tokenizer.stop_token_ids:
        raise ValueError("invalid tokenizer vocabulary, chat template or EOS")
    return dict(shards=len(shards), text_tensors=len(keys), tensors_by_dtype=dict(counts),
                total_tensors=len(index), eos=tokenizer.stop_token_ids, sha256_verified=sha256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--sha256", action="store_true", help="read and hash all 49 GB")
    args = parser.parse_args()
    sys.path[:0] = [str(HERE.parents[1] / "engine"), str(HERE / "packages/qwen4/units")]
    print(json.dumps(check(args.model, sha256=args.sha256), indent=2))
