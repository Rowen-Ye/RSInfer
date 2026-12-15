"""Packed Qwen4 blocks. RSInfer owns pages, slots, versioned solutions and rollback."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import torch
from core.contracts.plan import PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from layers.solutions import Kernels  # type: ignore[import-not-found]  # provided by layers-common

type T = torch.Tensor
type Config = dict[str, Any]
type Weights = dict[str, T]


class Backend:
    def __init__(self, catalog: Any, config: Any, kv: Any, slots: Any, group: Any) -> None:
        self.kernels = Kernels(catalog, config, "qwen4")
        self.kv, self.slots, self.group = kv, slots, group
        self.phase = "prefill"
        self.generation = 0

    @property
    def binding(self) -> Backend:
        return self

    def buffers(self) -> Mapping[str, T]:
        return {}

    def release_graphs(self) -> None:
        pass

    def resolve(self, states: Sequence[StateDecl]) -> dict[str, dict[str, str]]:
        names = ["hc", "moe"]
        if any("temporal" in d.tensors for d in states):
            names.append("gdn")
        if any("history" in d.tensors for d in states):
            names.append("ple")
        if any("k" in d.tensors for d in states):
            names.append("attention")
        return self.kernels.resolve({phase: {f"qwen4.{op}@1": {} for op in names}
                                     for phase in ("prefill", "decode")})

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        if key.bucket or plan.draft_tokens:
            raise ValueError("Qwen4 only supports non-speculative eager steps")
        self.phase = key.phase
        table = batch.binding.buffers()["req_to_token"]
        device = table.device
        rows = [int(v) for v in plan.rows.values()]
        counts = [int(v) for v in plan.num_tokens.values()]
        bases = [int(v) for v in plan.positions.values()]
        if min(counts, default=1) <= 0:
            raise ValueError("an active Qwen4 row requires at least one token")
        live = batch.ids("swa.slots")

        def longs(data: list[int]) -> T:
            return torch.tensor(data, dtype=torch.long, device=device)

        totals = [p + n for p, n in zip(bases, counts, strict=True)]
        self.lengths = longs(totals)
        self.table = table[:, :max(totals, default=0)].index_select(0, longs(rows) + 1).long()
        self.rows = torch.repeat_interleave(torch.arange(len(rows), device=device), longs(counts),
                                            output_size=sum(counts))
        self.extra: T | None = None
        src = [int(live[r][-1]) + 1 if r >= 0 else 0 for r in rows]
        dst = src.copy()
        # Each in-chunk checkpoint is an extra lane for the recurrent kernels only.
        # Read the original state before writing either the active or snapshot slot.
        tracked, targets, cutoffs = batch.track("swa.slots")
        offsets: dict[int, tuple[int, int]] = {}
        offset = 0
        for j, (row, count) in enumerate(zip(rows, counts, strict=True)):
            offsets[row] = (j, offset)
            offset += count
        extra: list[int] = []
        for row, target, cutoff in zip(tracked, targets, cutoffs, strict=True):
            j, offset = offsets[row]
            n = cutoff - bases[j]
            if not 0 < n <= counts[j]:
                raise ValueError("state checkpoint outside current chunk")
            src.append(src[j])
            dst.append(target + 1)
            counts.append(n)
            bases.append(bases[j])
            extra.extend(range(offset, offset + n))
        if extra:
            self.extra = longs(extra)
        self.src, self.dst = longs(src), longs(dst)
        self.host_counts = tuple(counts)
        self.counts = longs(counts)
        self.starts = self.counts.cumsum(0) - self.counts
        self.fresh = (longs(bases) == 0).unsqueeze(1)

    def extend(self, x: T) -> T:
        return x if self.extra is None else torch.cat((x, x.index_select(0, self.extra)))

    def mix(self, x: T, w: Weights, cfg: Config) -> tuple[T, T | None]:
        return self.kernels(self.phase, "qwen4.hc@1")(x, w, cfg)

    @staticmethod
    def inject(x: T, y: T, gates: T | None) -> T:
        if gates is None:
            raise ValueError("missing residual injection weights")
        return (x.float() + (gates.float().unsqueeze(-1) * y.float().unsqueeze(1)).flatten(1)).to(x.dtype)

    def block(self, i: int, x: T, ids: T, pos: T, w: dict[str, Weights], cfg: Config) -> T:
        buffers = self.slots.bind(i).buffers() if ("ple" in w or "linear_attn" in w) else {}
        if "ple" in w:
            history = buffers["history"].index_select(0, self.src)
            eos = cfg["eos_token_id"]
            history.masked_fill_(self.fresh, eos[0] if isinstance(eos, list) else eos)
            conv = buffers["ple_conv"].index_select(0, self.src)
            out = self.kernels(self.phase, "qwen4.ple@1")(
                self.extend(x), self.extend(ids), w["ple"], cfg, self.starts, self.counts, history, conv)
            buffers["history"].index_copy_(0, self.dst, history)
            buffers["ple_conv"].index_copy_(0, self.dst, conv)
            x = x + out[:x.size(0)]
        mixed, gates = self.mix(x, w["attn_hyper_connection"], cfg)
        if "linear_attn" in w:
            conv = buffers["conv"].index_select(0, self.src)
            state = buffers["temporal"].index_select(0, self.src)
            y = self.kernels(self.phase, "qwen4.gdn@1")(
                self.extend(mixed), w["linear_attn"], cfg, self.counts, conv, state,
                host_lengths=self.host_counts)[:x.size(0)]
            buffers["conv"].index_copy_(0, self.dst, conv)
            buffers["temporal"].index_copy_(0, self.dst, state)
        else:
            y = self.kernels(self.phase, "qwen4.attention@1")(
                mixed, w["self_attn"], cfg, pos, self.rows, self.table[self.rows, pos],
                self.table, self.lengths, self.kv.bind(i).buffers())
        if self.group.size > 1:
            y = self.group.reduce(y.float()).to(x.dtype)
        x = self.inject(x, y, gates)
        mixed, gates = self.mix(x, w["mlp_hyper_connection"], cfg)
        return self.inject(x, self.kernels(self.phase, "qwen4.moe@1")(mixed, w["mlp"], cfg, self.group), gates)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        backend = Backend(ctx.use("kernels.catalog@1"), config, ctx.use("state.kv.paged@1"),
                          ctx.use("state.swa.slots@1"), ctx.use("comm.group@1"))
        if "npu" in ctx.platform.devices()[0].capabilities and any(
                k != "ascend" for k in backend.kernels.backends.values()):
            raise ValueError("Qwen4 on NPU requires Ascend solutions for both phases")
        ctx.provide("layers.qwen4@1", backend)
