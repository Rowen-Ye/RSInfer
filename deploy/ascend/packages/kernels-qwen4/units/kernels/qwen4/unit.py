"""Register Qwen4 kernel contracts and reference implementations."""
from typing import Any
from core.contracts.kernels import Definition, Implementation, Solution, Tolerance
from kernels.qwen4.attention import attention
from kernels.qwen4.gdn import gdn
from kernels.qwen4.moe import moe
from kernels.qwen4.ple import hc, ple


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for fn in (attention, gdn, moe, hc, ple):
            name = f"qwen4.{fn.__name__}@1"
            solution = "reference." + name
            ctx.register("kernels.catalog@1", Definition(name, name, solution, Tolerance(0.02, 0.02)),
                         label=f"definition {name}")
            item = Solution(solution, name, f"{fn.__module__}:{fn.__name__}")
            ctx.register("kernels.catalog@1", Implementation(item, fn), label=f"solution {solution}")
