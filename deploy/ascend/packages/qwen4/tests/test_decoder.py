"""Actual RSInfer stores, kernel catalog and plan on small ModelSlim safetensors."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import torch
from safetensors.torch import save_file

from core.contracts.columns import Column, ragged
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps, StateTrack
from core.kernels.unit import KernelCatalog
from core.plan.unit import EagerPlan
from core.state.holder.unit import Holder
from core.state.weights.unit import WeightStore
from kernels.qwen4.unit import Unit as Ops
from kernels.reference.unit import Unit as BaseOps  # type: ignore[import-not-found]
from layers.embedding.unit import Embedding  # type: ignore[import-not-found]
from layers.qwen4.unit import Backend
from models.qwen4.unit import Decoder
from models.qwen4_config import Layout, small_config
from platforms.torch_eager import TorchEagerPlatform
from state.kv_paged.unit import KVPool  # type: ignore[import-not-found]
from state.swa_slots.unit import SlotPool  # type: ignore[import-not-found]
from worker.batch.unit import PersistentBatch
from worker.comm.unit import Group


def fixture(root: Path, n: int = 4) -> dict[str, Any]:
    cfg = small_config()
    cfg.update(num_hidden_layers=n, layer_types=(cfg["layer_types"] * ((n + 3) // 4))[:n])
    g = torch.Generator().manual_seed(87)
    tensors: dict[str, torch.Tensor] = {}
    for key, s in Layout(cfg, 0, 1).sources.items():
        if key.endswith("layer_multipliers"):
            a = torch.tensor([173, 71, 59])
        elif key.endswith("ngram_heads_offsets"):
            a = torch.arange(4) * 64
        elif key.endswith("ngram_heads_vocab_sizes"):
            a = torch.full((4,), 61)
        elif s.fmt == "i8":
            a = torch.randint(-64, 64, s.shape, dtype=torch.int8, generator=g)
        elif s.fmt == "f32":
            a = torch.full(s.shape, 0.0 if key.endswith(("offset", "scale_bias")) else 0.012)
        elif key.endswith("linear_attn.norm.weight"):
            a = torch.ones(s.shape, dtype=torch.bfloat16)
        else:
            a = (torch.randn(s.shape, generator=g) * 0.08).bfloat16()
        tensors[key] = a
    for key, bias in tensors.items():
        if key.endswith("scale_bias"):
            prefix = key.removesuffix("scale_bias")
            raw = tensors[prefix + "weight"]
            q = torch.stack((raw << 4 >> 4, raw >> 4), dim=1)
            bias.copy_(q.float().reshape(*bias.shape, -1).sum(-1) * 8 * tensors[prefix + "weight_scale"])
    save_file(tensors, str(root / "fixture.safetensors"))
    (root / "config.json").write_text(json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"],
                                                "model_type": "qwen4_moe", "text_config": cfg}))
    return cfg


def build(root: Path, cfg: dict[str, Any], group: Any = None) -> tuple[Decoder, PersistentBatch, Any]:
    platform = TorchEagerPlatform()
    holder = Holder(0, cpu=True, mem_fraction=0.8, state_ratio=1., max_slots=0, cpu_bytes=1 << 25)
    kv, slots = KVPool(platform, 4, 0, holder), SlotPool(platform, 0, holder)
    catalog = KernelCatalog(["cpu"])
    def register(service: str, item: Any, label: str) -> Any:
        return catalog.register(item)
    ctx = SimpleNamespace(register=register)
    BaseOps(ctx, {})
    Ops(ctx, {})
    group = group or Group()
    backend = Backend(catalog, {"qwen4.backend": "reference", "qwen4.prefill_backend": "",
                                "qwen4.decode_backend": ""}, kv, slots, group)
    store = WeightStore(platform, str(root), 0)
    m = Decoder(cfg, {"state.weights@1": store, "state.holder@1": holder, "state.kv.paged@1": kv,
                      "state.swa.slots@1": slots, "layers.embedding@1": Embedding(catalog),
                      "layers.qwen4@1": backend, "comm.group@1": group}, 4, 2, 32, 6)
    store.register(m.layout.load_weights)
    m.start()
    mapping = backend.resolve(m.assembly.states)
    for phase in ("prefill", "decode"):
        assert all(mapping[phase][f"qwen4.{op}@1"] == f"reference.qwen4.{op}@1"
                   for op in ("hc", "moe", "gdn", "ple", "attention"))
    batch = PersistentBatch(platform, 2, 32, 4)
    rows = Column.of("i32", [0, 1])
    batch.apply(RowDelta(full=True, added=[AddedRow(0, 0), AddedRow(1, 1)]),
                StateOps(assign=[StateAssign("swa.slots", rows, *ragged("i32", [[0], [1]])),
                                 StateAssign("kv.paged", rows, *ragged("i32", [range(0, 8), range(8, 16)]))]))
    return m, batch, EagerPlan(m, [backend])


def run(engine: tuple[Decoder, PersistentBatch, Any], chunks: list[list[int]], bases: list[int],
        *, empty: bool = False, track: bool = False) -> torch.Tensor:
    _, batch, step = engine
    ids = [i for chunk in chunks for i in chunk]
    sizes = list(map(len, chunks))
    positions = [p + j for p, chunk in zip(bases, chunks, strict=True) for j in range(len(chunk))]
    def col(values: list[int]) -> Column:
        return Column.of("i32", values)
    plan = BatchPlan(col(list(range(len(chunks)))), col(sizes), col(bases), Column.of("i64", ids),
                     Column.of("u8", [0] * len(chunks)), "decode" if max(sizes) == 1 else "prefill", 0)
    batch.apply(RowDelta(), StateOps(track=[StateTrack("swa.slots", col([0]), col([2]), col([4]))] if track else []))
    last = torch.tensor(sizes).cumsum(0) - 1
    return step.run(batch, plan, torch.tensor(ids), torch.tensor(positions), last[:0] if empty else last)


def test_prefill_chunks_decode_and_snapshot(tmp_path: Path) -> None:
    cfg = fixture(tmp_path)
    x, y = list(range(2, 16)), [31, 20, 18, 9, 7]
    a, b = build(tmp_path, cfg), build(tmp_path, cfg)
    full = run(a, [x, y], [0, 0], track=True)
    assert full.shape == (2, 128) and torch.isfinite(full).all() and full.abs().max() > 0
    assert run(b, [x[:4], y[:2]], [0, 0], empty=True).shape == (0, 128)
    for i in (0, 1, 2):
        left, right = (m.stores["swa.slots"].bind(i).buffers() for m in (a[0], b[0]))
        for name in left:
            torch.testing.assert_close(left[name][3], right[name][1])
    run(b, [x[4:-1], y[2:-1]], [4, 2])
    decoded = run(b, [x[-1:], y[-1:]], [len(x)-1, len(y)-1])
    torch.testing.assert_close(full, decoded, atol=0.01, rtol=0.01)
    a[0].stores["swa.slots"].copy([2], [0])
    replay = run(a, [x[4:]], [4])
    torch.testing.assert_close(full[:1], replay, atol=0.01, rtol=0.01)
    assert a[0].weights.loads == 1


def test_full_depth_fixture(tmp_path: Path) -> None:
    model = build(tmp_path, fixture(tmp_path, 40))
    logits = run(model, [[2, 3, 4, 5]], [0])
    assert logits.shape == (1, 128) and torch.isfinite(logits).all()
    assert len(model[0].layers) == 40
    assert torch.isfinite(run(model, [[6]], [4])).all()


def test_tp2_projection_rounds_only_after_the_sum(tmp_path: Path) -> None:
    """Exercise two real sharded decoders and a deterministic CPU all-reduce."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    cfg = fixture(tmp_path, 40)
    barrier = Barrier(2, timeout=30)
    parts: dict[int, torch.Tensor] = {}

    class Pair:
        size = 2

        def __init__(self, rank: int) -> None:
            self.rank = rank

        def reduce(self, x: torch.Tensor) -> torch.Tensor:
            parts[self.rank] = x
            barrier.wait()
            total = parts[0] + parts[1]
            barrier.wait()
            return total

    def prefill(obj: tuple[Decoder, PersistentBatch, Any]) -> torch.Tensor:
        run(obj, [list(range(8, 16))], [0], empty=True)
        return run(obj, [list(range(16, 22))], [8])

    target = prefill(build(tmp_path, cfg))
    pair = [build(tmp_path, cfg, Pair(rank)) for rank in range(2)]
    with ThreadPoolExecutor(2) as pool:
        left, right = pool.map(prefill, pair)
    torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert float(torch.nn.functional.cosine_similarity(left.float(), target.float()).min()) > .999
    assert torch.equal(left.argmax(-1), target.argmax(-1))
