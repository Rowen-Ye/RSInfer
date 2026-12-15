"""ModelSlim text layout. See Eco-Tech/Qwen4-35B-A3B-w4a8 and vLLM 2d1ba6fb qwen4_exp/amd."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from core.contracts.model import WeightDecl
from core.contracts.state import StateDecl

PREFIX = "model.language_model."
FORMATS = MappingProxyType({"bf16": torch.bfloat16, "i8": torch.int8, "i64": torch.int64, "f32": torch.float32})
type Config = dict[str, Any]
type Spec = tuple[str, tuple[int, ...], str, str]


def small_config() -> Config:
    """One miniature heterogeneous cycle for the CPU checkpoint fixture."""
    return dict(hidden_size=32, vocab_size=128, hc_count=4, hc_lowrank=8, num_hidden_layers=4,
                layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
                linear_key_head_dim=4, linear_value_head_dim=4, linear_conv_kernel_dim=4,
                indexer_kv_heads=1, indexer_n_heads=2, indexer_head_dim=8, indexer_compress_ratio=4,
                indexer_budget=8, partial_rotary_factor=0.5, rope_parameters={"rope_theta": 10000,
                "partial_rotary_factor": 0.5, "rope_type": "default"}, rms_norm_eps=1e-6, num_experts=4,
                num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                ngram_size=3, heads_per_ngram=2, ple_embed_dim=128, ple_conv_kernel_size=4,
                split_ngram_parts=2, ple_layer_ids=[2], eos_token_id=1, ngram_vocab_size_base=32,
                fixture_shard_rows=128, output_gate_type="sigmoid", dtype="bfloat16", hidden_act="silu")


def local_config(cfg: Config, size: int) -> Config:
    result = dict(cfg)
    if size not in (1, 2) or cfg["num_experts"] % size:
        raise ValueError("Qwen4 A3 supports one rank or two ranks with equal expert partitions")
    for key in ("num_key_value_heads", "num_attention_heads", "linear_num_key_heads", "linear_num_value_heads"):
        if cfg[key] % size:
            raise ValueError(f"{key} must divide evenly across ranks")
        result[key] //= size
    if (len(cfg["layer_types"]) != cfg["num_hidden_layers"] or not cfg["layer_types"]
            or set(cfg["layer_types"]) - {"full_attention", "linear_attention", "indexed_attention"}):
        raise ValueError("invalid Qwen4 layer_types")
    if cfg.get("output_gate_type", "sigmoid") != "sigmoid" or cfg.get("hidden_act", "silu") != "silu":
        raise ValueError("expected sigmoid attention gate and SiLU")
    return result


def states(c: Config, page: int) -> list[StateDecl]:
    out: list[StateDecl] = []
    for i, kind in enumerate(c["layer_types"]):
        slot: dict[str, tuple[tuple[int, ...], str]] = {}
        if kind == "linear_attention":
            v, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
            dk = c["linear_key_head_dim"]
            width = 2 * c["linear_num_key_heads"] * dk + v * dv
            slot = {"conv": ((c["linear_conv_kernel_dim"] - 1, width), "bf16"),
                    "temporal": ((v, dv, dk), "f32")}
        else:
            kv = ((page, c["num_key_value_heads"], c["head_dim"]), "bf16")
            index = ((page, c["indexer_kv_heads"], c["indexer_head_dim"]), "bf16")
            out.append(StateDecl("kv.paged", i, {"k": kv, "v": kv, "index_k": index},
                                 "request", tokens_per_item=page))
        if i + 1 in c["ple_layer_ids"]:
            past = (c["ple_conv_kernel_size"] - 1) * c["ngram_size"]
            slot.update({"history": ((c["ngram_size"] - 1,), "i64"),
                         "ple_conv": ((past, c["hidden_size"] * c["hc_count"]), "bf16")})
        if slot:
            out.append(StateDecl("swa.slots", i, slot, "slot", checkpoint_mode="snapshot", slots_per_request=3))
    return out


@dataclass(frozen=True, slots=True)
class Source:
    target: str
    shape: tuple[int, ...]
    fmt: str
    split: str = ""
    index: int = 0


def specs(c: Config) -> Iterator[Spec]:
    h, streams, lo = c["hidden_size"], c["hc_count"], c["hc_lowrank"]
    hc = streams * h

    def mix(p: str, final: bool = False) -> Iterator[Spec]:
        yield p + "hc_norm.weight", (hc,), "bf16", ""
        yield p + "input_mix_weight_down.weight", (lo, hc), "bf16", ""
        yield p + "input_mix_weight_up.weight", (hc, lo), "bf16", ""
        if not final:
            yield p + "block_inject_weight.weight", (streams, hc), "bf16", ""

    yield PREFIX + "embed_tokens.weight", (c["vocab_size"], h), "bf16", ""
    yield "lm_head.weight", (c["vocab_size"], h), "bf16", ""
    yield from mix(PREFIX + "hyper_connection_mixer.", True)
    for i, kind in enumerate(c["layer_types"]):
        base = f"{PREFIX}layers.{i}."
        yield from mix(base + "attn_hyper_connection.")
        yield from mix(base + "mlp_hyper_connection.")
        if i + 1 in c["ple_layer_ids"]:
            p = base + "ple."
            emb = c["ple_embed_dim"]
            yield p + "key_proj.weight", (hc, emb), "bf16", ""
            yield p + "value_proj.weight", (h, emb), "bf16", ""
            yield p + "conv1d.weight", (hc, 1, c["ple_conv_kernel_size"]), "bf16", ""
            for name in ("norm_key", "norm_query", "norm_conv"):
                yield p + name + ".weight", (hc,), "bf16", ""
            p += "ple_embedding."
            heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
            yield p + "layer_multipliers", (c["ngram_size"],), "i64", ""
            for name in ("ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                yield p + name, (heads,), "i64", ""
            # ModelSlim pads the prime-sized vocabularies before splitting the published table.
            rows = c.get("fixture_shard_rows", 1250028)
            yield p + "ngram_embedding.weight", (rows, emb // heads), "i8", "table"
            yield p + "ngram_embedding.scale", (rows, emb // heads // 32), "f32", "table"
        if kind == "linear_attention":
            p = base + "linear_attn."
            nv, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
            width = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + nv * dv
            yield p + "in_proj_qkv.weight", (width, h), "bf16", "qkv"
            yield p + "conv1d.weight", (width, 1, c["linear_conv_kernel_dim"]), "bf16", "qkv"
            yield p + "in_proj_z.weight", (nv * dv, h), "bf16", "rows"
            yield p + "out_proj.weight", (h, nv * dv), "bf16", "cols"
            yield p + "norm.weight", (dv,), "bf16", ""
            for name in ("in_proj_a.weight", "in_proj_b.weight"):
                yield p + name, (nv, h), "bf16", "rows"
            for name in ("dt_bias", "A_log"):
                yield p + name, (nv,), "bf16", "rows"
        else:
            p = base + "self_attn."
            hd = c["head_dim"]
            q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
            idx = c["indexer_head_dim"]
            index_dim = (c["indexer_n_heads"] + c["indexer_kv_heads"]) * idx
            for proj, channels in (("q_proj", q * 2), ("k_proj", kv), ("v_proj", kv),
                                   ("indexer.index_qk_proj", index_dim)):
                split = "" if proj.startswith("indexer") else "rows"
                yield p + proj + ".weight", (channels, h), "i8", split
                for name in ("weight_scale", "weight_offset"):
                    yield p + proj + "." + name, (channels, 1), "f32", split
            yield p + "o_proj.weight", (h, q), "bf16", "cols"
            for name in ("q", "k"):
                yield p + name + "_norm.weight", (hd,), "bf16", ""
                yield p + "indexer." + name + "_layernorm.weight", (idx,), "bf16", ""
        p = base + "mlp."
        yield p + "gate.weight", (c["num_experts"], h), "bf16", ""
        yield p + "shared_expert_gate.weight", (1, h), "bf16", ""
        shared, mid = c["shared_expert_intermediate_size"], c["moe_intermediate_size"]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            down = proj == "down_proj"
            yield p + "shared_expert." + proj + ".weight", ((h, shared) if down else (shared, h)), "bf16", ""
            e = p + "experts." + proj + "."
            n, k = (h, mid) if down else (mid, h)
            yield e + "weight", (n // 2, k), "i8", "expert"
            yield e + "weight_scale", (n, 1), "f32", "expert"
            yield e + "weight_offset", (n, 1), "f32", "expert"
            yield e + "scale_bias", (n, 16 if down else 1), "f32", "expert"


class Layout:
    """One rank's allowlist, loader and storage plan. No checkpoint code is executed."""

    def __init__(self, cfg: Config, rank: int, size: int) -> None:
        self.local = local_config(cfg, size)
        self.cfg, self.rank, self.size = cfg, rank, size
        if not 0 <= rank < size:
            raise ValueError("rank outside group")
        self.sources: dict[str, Source] = {}
        self.decls: list[WeightDecl] = []
        for name, shape, fmt, split in specs(cfg):
            local = shape
            if split == "expert":
                count = cfg["num_experts"] // size
                local = (count, *shape)
                for j in range(count):
                    src = name.replace(".experts.", f".experts.{rank * count + j}.")
                    self.sources[src] = Source(name, shape, fmt, split, j)
            elif split == "table":
                parts = cfg["split_ngram_parts"]
                local = (parts * shape[0], *shape[1:])
                for j in range(parts):
                    src = name.replace(".ngram_embedding.", f".ngram_embedding.shard_{j}.")
                    self.sources[src] = Source(name, shape, fmt, split, j)
            else:
                if split in ("qkv", "rows"):
                    local = (shape[0] // size, *shape[1:])
                elif split == "cols":
                    local = (shape[0], shape[1] // size)
                self.sources[name] = Source(name, shape, fmt, split)
            self.decls.append(WeightDecl(name, local, fmt))

    @staticmethod
    def dtype(d: WeightDecl) -> torch.dtype:
        return FORMATS[d.format]

    @staticmethod
    def allocate(d: WeightDecl) -> torch.Tensor | None:
        if ".ple_embedding." in d.name:
            return torch.empty(d.shape, dtype=FORMATS[d.format], device="cpu")
        return None

    def wants_weight(self, name: str) -> bool:
        return name in self.sources

    def weight_rows(self, name: str) -> None:
        return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], params: Mapping[str, torch.Tensor]) -> set[str]:
        missing = set(self.sources)
        for name, t in weights:
            s = self.sources.get(name)
            if s is None:
                continue
            if name not in missing:
                raise ValueError(f"duplicate Qwen4 tensor {name}")
            missing.remove(name)
            if tuple(t.shape) != s.shape or t.dtype != FORMATS[s.fmt]:
                raise ValueError(f"{name} shape/dtype {tuple(t.shape)} {t.dtype}, expected {s.shape} {s.fmt}")
            target = params[s.target]
            if s.split == "expert":
                target = target[s.index]
            elif s.split == "table":
                target = target.narrow(0, s.index * s.shape[0], s.shape[0])
            elif self.size > 1:
                if s.split == "qkv":
                    k = self.cfg["linear_num_key_heads"] * self.cfg["linear_key_head_dim"]
                    t = torch.cat([a.chunk(self.size)[self.rank] for a in t.split([k, k, t.size(0) - 2 * k])])
                elif s.split in ("cols", "rows"):
                    t = t.chunk(self.size, dim=int(s.split == "cols"))[self.rank]
            target.copy_(t)
        if missing:
            raise ValueError(f"missing {len(missing)} Qwen4 tensors, e.g. {sorted(missing)[:3]}")
        return {d.name for d in self.decls}
