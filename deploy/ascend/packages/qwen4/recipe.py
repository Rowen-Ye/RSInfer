"""RSInfer recipe for the Qwen4-35B-A3B ModelSlim text checkpoint."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import uuid

import msgspec

NAME = "qwen4"
SERVED_NAME = "Qwen4-35B-A3B"
PAGE_SIZE = 16
ARCHITECTURES = frozenset({"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration",
                           "Qwen4ExpForCausalLM"})
WORKER_ONLY = frozenset({"models.qwen4", "layers.qwen4", "kernels.qwen4", "kernels.qwen4_npu",
                         "state.swa_slots"})


def matches(cfg: dict[str, Any]) -> bool:
    return bool(ARCHITECTURES.intersection(cfg.get("architectures", ()))) or cfg.get("model_type") in (
        "qwen4_moe", "qwen4_exp")


def add_arguments(group: argparse._ArgumentGroup) -> None:
    pass


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    from models.qwen4_config import local_config, states
    c = cfg.get("text_config", cfg)
    ranks = len(args.rank_gpus)
    if args.device not in ("cpu", "npu") or args.dummy:
        raise SystemExit("Qwen4 requires a local ModelSlim checkpoint and --device npu (cpu for fixtures)")
    if not any((args.weights or model).glob("*.safetensors")):
        raise SystemExit("Qwen4 requires safetensors files. Refusing the CLI dummy-weight fallback.")
    if args.speculative_algorithm or args.dtype != "bf16" or args.kv_dtype not in (None, "auto", "bf16"):
        raise SystemExit("Qwen4 eager requires bf16 activations/KV and speculation off")
    if args.device == "npu":
        if len(set(args.rank_gpus)) != ranks:
            raise SystemExit("select distinct NPU devices with --gpus")
        if "fixture_shard_rows" in c:
            raise SystemExit("CPU fixture dimensions cannot run A3 operators")
    local = local_config(c, ranks)
    decls = states(local, args.page_size)
    conf: dict[str, Any] = {
        "model.hf_config": cfg, "model.dtype": "bf16", "sched.domains": 1,
        "qwen4.backend": "ascend" if args.device == "npu" else "reference",
        "alloc.states": msgspec.json.decode(msgspec.json.encode(decls)),
    }
    if not any(s.kind == "kv.paged" for s in decls):
        conf["alloc.radix_cache"] = False
    if not args.tokenizer and (model / "tokenizer-compat" / "tokenizer.json").is_file():
        conf["frontend.tokenizer_path"] = str(model / "tokenizer-compat")
    if ranks > 1:
        meet = args.run.resolve() / "comm"
        meet.mkdir(parents=True, exist_ok=True)
        conf.update({"comm.size": ranks, "comm.device_backend": "hccl" if args.device == "npu" else "gloo",
                     "comm.rendezvous": (meet / uuid.uuid4().hex).as_uri()})
    return conf


def checkpoint(args: argparse.Namespace) -> int:
    raise SystemExit("Use a complete ModelSlim W4A8 directory. The miniature CPU fixture is in the package tests.")
