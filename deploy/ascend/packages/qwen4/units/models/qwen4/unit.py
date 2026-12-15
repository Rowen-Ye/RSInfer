"""Text-only Qwen4 decoder assembly. No vLLM runtime or checkpoint Python imports."""
from __future__ import annotations

from typing import Any
import torch

from core.contracts.model import Assembly
from kernels.qwen4_attention import prepare_attention
from kernels.qwen4_moe import prepare_experts
from models.qwen4_config import PREFIX, Config, Layout, states


type T = torch.Tensor
type Weights = dict[str, T]
type Layer = dict[str, Weights]


class Decoder:
    def __init__(self, cfg: Config, services: dict[str, Any], page: int, max_rows: int,
                 context: int, slots: int) -> None:
        self.weights = services["state.weights@1"]
        self.holder = services["state.holder@1"]
        self.embedding = services["layers.embedding@1"]
        self.backend = services["layers.qwen4@1"]
        group = services["comm.group@1"]
        self.layout = Layout(cfg, group.rank, group.size)
        self.cfg = self.layout.local
        decls = states(self.cfg, page)
        self.assembly = Assembly(["layers.qwen4@1"] * cfg["num_hidden_layers"], decls, self.layout.decls)
        self.stores = {d.kind: services["state." + d.kind + "@1"] for d in decls}
        self.backends = {"layers.qwen4@1": self.backend}
        self.capacity = {"swa.slots": slots or max_rows * 3,
                         "kv.paged": max_rows * ((context + page - 1) // page + 1)}
        self.version = -1
        self.layers: list[Layer] = []
        self.final: Weights = {}

    def start(self) -> None:
        self.weights.declare(self.assembly.weights, allocate=self.layout.allocate)
        self.weights.load()
        self.root = self.weights.bind("")
        self.refresh()
        # Count both source tensors and derived W4/W8 layouts, excluding host-only embeddings.
        raw = self.root.buffers()
        size = sum(t.numel() * t.element_size() for k, t in raw.items() if ".ple_embedding." not in k)
        self.holder.size(self.assembly.states, size + self.derived_bytes, fixed_items=self.capacity)
        for kind, store in self.stores.items():
            store.declare([s for s in self.assembly.states if s.kind == kind])

    def refresh(self) -> None:
        # fills also advances on refit abort. Rebuild derived layouts only on actual weight writes.
        if self.version == self.weights.fills:
            return
        self.layers.clear()
        self.final.clear()
        self.derived_bytes = 0
        self.layers.extend({} for _ in self.cfg["layer_types"])
        raw = self.root.buffers()
        self.embed = raw[PREFIX + "embed_tokens.weight"]
        self.head = raw["lm_head.weight"]
        for name, tensor in raw.items():
            if name.startswith(PREFIX + "layers."):
                i, family, suffix = name[len(PREFIX + "layers."):].split(".", 2)
                self.layers[int(i)].setdefault(family, {})[suffix] = tensor
            elif name.startswith(PREFIX + "hyper_connection_mixer."):
                self.final[name[len(PREFIX + "hyper_connection_mixer."):]] = tensor
        if not self.holder.asleep:
            for layer in self.layers:
                if "self_attn" in layer:
                    layer["self_attn"] = prepare_attention(layer["self_attn"])
                if self.layout.size > 1:
                    # Preserve partial products in FP32 through the TP sum. Rounding
                    # each shard to BF16 first can change later expert selection.
                    family, key = (("self_attn", "o_proj.weight") if "self_attn" in layer
                                   else ("linear_attn", "out_proj.weight"))
                    projection = layer[family][key].float()
                    layer[family][key] = projection
                    self.derived_bytes += projection.numel() * projection.element_size()
                if self.head.device.type == "npu":
                    layer["mlp"] = prepare_experts(layer["mlp"])
                for family, prefix in (("self_attn", "qkv_index."), ("mlp", "experts.w")):
                    self.derived_bytes += sum(t.numel() * t.element_size()
                                              for k, t in layer.get(family, {}).items() if k.startswith(prefix))
        self.version = self.weights.fills

    def forward(self, input_ids: T, positions: T, last_index: T) -> T:
        self.refresh()
        ids = input_ids.long()
        x = self.embedding.embed(ids, self.embed).repeat(1, self.cfg["hc_count"])
        for i, w in enumerate(self.layers):
            x = self.backend.block(i, x, ids, positions.long(), w, self.cfg)
        if not last_index.numel():
            return x.new_empty((0, self.cfg["vocab_size"]))
        hidden = self.backend.mix(x.index_select(0, last_index.long()), self.final, self.cfg)[0]
        return self.embedding.logits(hidden, self.head)


class Unit:
    SERVICES = ("state.weights@1", "state.holder@1", "state.kv.paged@1", "state.swa.slots@1",
                "layers.embedding@1", "layers.qwen4@1", "comm.group@1")

    def __init__(self, ctx: Any, config: Any) -> None:
        if config["spec.algorithm"] or config["model.dtype"] != "bf16" or config["state.kv.dtype"] not in (
                "bf16", "auto"):
            raise ValueError("Qwen4 supports BF16 text inference without speculation")
        if "npu" in ctx.platform.devices()[0].capabilities:
            getattr(torch, "npu").config.allow_internal_format = True
        hf = dict(config["model.hf_config"])
        self.model = Decoder(dict(hf.get("text_config", hf)), {name: ctx.use(name) for name in self.SERVICES},
                             config["state.kv.page_size"], config["batch.max_rows"],
                             config["batch.max_context_len"], config["holder.max_slots"])
        ctx.register("state.weights@1", self.model.layout.load_weights, label="Qwen4 ModelSlim loader")
        self.model.start()
        ctx.provide("model@1", self.model)
