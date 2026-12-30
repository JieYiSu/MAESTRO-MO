"""将用户自建数字孪生模型包装为 EvoX Problem。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from evox.core import Problem


class DigitalTwinProblem(Problem):
    """高保真数字孪生评估器的 EvoX 适配器。

    ``simulator`` 接收一个候选参数向量，返回多个目标值。候选参数可以是
    数字孪生的物理系数、设备响应参数或控制策略参数。外部仿真通常不能被
    ``torch.compile`` 追踪，因此这里明确关闭编译，保证真实评估语义稳定。
    """

    def __init__(
        self,
        simulator: Callable[[Any], Any],
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.simulator = simulator
        self.output_device = torch.device(device) if device is not None else None

    @torch.compiler.disable
    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        if pop.ndim != 2:
            raise ValueError("digital twin population must have shape (batch, dimension)")

        results: list[torch.Tensor] = []
        for candidate in pop.detach().cpu():
            value = self.simulator(candidate)
            tensor = torch.as_tensor(value, dtype=torch.float32).flatten()
            if tensor.numel() == 0:
                raise ValueError("digital twin simulator returned no objectives")
            results.append(tensor)

        objectives = torch.stack(results, dim=0)
        return objectives.to(device=pop.device if self.output_device is None else self.output_device)

