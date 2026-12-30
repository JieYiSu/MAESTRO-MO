"""水下机器人（AUV）四目标昂贵工程优化问题注册入口与冻结参考点管理。"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch

from .auv_hull_mdo import AUVHullMDOProblem
from .auv_path3d import AUVPath3DProblem

ENGINEERING_PROBLEMS: dict[str, type] = {
    "AUV-Path3D": AUVPath3DProblem,
    "AUV-HullMDO": AUVHullMDOProblem,
}


def make_engineering_problem(name: str) -> Any:
    """实例化指定名称的水下机器人工程优化问题。"""

    try:
        cls = ENGINEERING_PROBLEMS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown engineering problem: {name}. Available: {tuple(ENGINEERING_PROBLEMS)}") from exc
    return cls()


@lru_cache(maxsize=16)
def engineering_reference_point(problem_name: str) -> np.ndarray:
    """为同一工程问题生成固定、共享的精确 HV 参考点（4096 均匀样本 95% 分位 × 1.15）。"""

    problem = make_engineering_problem(problem_name)
    rng = torch.Generator(device="cpu").manual_seed(2026 + sum(ord(c) for c in problem_name))
    samples = torch.rand((4096, problem.d), generator=rng, dtype=torch.float32)
    with torch.no_grad():
        fit = problem.evaluate(samples).detach().cpu().double()
    ref = torch.quantile(fit, 0.95, dim=0) * 1.15 + 1e-3
    return ref.numpy()


__all__ = [
    "AUVPath3DProblem",
    "AUVHullMDOProblem",
    "ENGINEERING_PROBLEMS",
    "make_engineering_problem",
    "engineering_reference_point",
]
