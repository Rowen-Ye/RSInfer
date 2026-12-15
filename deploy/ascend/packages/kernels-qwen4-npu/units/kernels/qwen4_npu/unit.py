"""Register Qwen4 Ascend eager implementations."""
from collections.abc import Sequence
from functools import partial
from typing import Any
import torch
from core.contracts.kernels import Implementation, Solution
from kernels.qwen4_npu.attention import attention
from kernels.qwen4_npu.gdn import gdn
from kernels.qwen4_npu.moe import moe
from kernels.qwen4_npu.ple import hc, ple


def sample(catalog: Any, logits: torch.Tensor, temperatures: Sequence[float], top_ps: Sequence[float],
           top_ks: Sequence[int], seeds: Sequence[int], positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Keep argmax on device. The seeded reference uses FP64 Gumbel noise and integer hashing."""
    if all(t < 1e-6 or k == 1 for t, k in zip(temperatures, top_ks, strict=True)):
        return logits.argmax(dim=-1).int()
    host_pos = positions.cpu() if isinstance(positions, torch.Tensor) else positions
    reference = catalog.resolve("reference.sample.seeded@1")
    return reference(logits.to("cpu", copy=True), temperatures, top_ps, top_ks, seeds, host_pos).to(logits.device)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for fn in (attention, gdn, moe, hc, ple):
            name = f"qwen4.{fn.__name__}@1"
            solution = "ascend." + name
            implementation = fn
            if fn is gdn and config.get("qwen4.gdn_decode_window"):
                solution = "ascend.qwen4.gdn_window@1"
                implementation = partial(gdn, decode_window=True)
            item = Solution(solution, name, f"{fn.__module__}:{fn.__name__}", requires=["npu"])
            ctx.register("kernels.catalog@1", Implementation(item, implementation), label=f"solution {solution}")
        item = Solution("ascend.sample.seeded@1", "sample.seeded@1", f"{__name__}:sample", requires=["npu"])
        ctx.register("kernels.catalog@1", Implementation(item, partial(sample, ctx.use("kernels.catalog@1"))),
                     label="solution ascend.sample.seeded@1")
