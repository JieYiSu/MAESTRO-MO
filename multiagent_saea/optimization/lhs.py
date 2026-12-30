"""全项目统一的确定性拉丁超立方采样（LHS）工具。

确保消融实验（NSGA-II / SAEA-Base / w/o-* / Full）、DTLZ SOTA 对比实验
与水下机器人（AUV）工程对比实验在同一 ``(problem, dim, seed)`` 下共享
逐元素完全一致的初始 100 个 LHS 采样点，彻底消除起跑线偏差。
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc
import torch


def generate_lhs_samples(
    n_samples: int,
    dim: int,
    lb: np.ndarray | torch.Tensor,
    ub: np.ndarray | torch.Tensor,
    seed: int,
) -> np.ndarray:
    """生成严格 1D 分层的拉丁超立方样本，返回 float64 数组 (n_samples, dim)。"""

    n = int(n_samples)
    d = int(dim)
    if n <= 0:
        return np.zeros((0, d), dtype=np.float64)
    if d < 1:
        raise ValueError("dim must be positive")
    lb_arr = np.asarray(lb.detach().cpu().numpy() if isinstance(lb, torch.Tensor) else lb, dtype=np.float64).ravel()
    ub_arr = np.asarray(ub.detach().cpu().numpy() if isinstance(ub, torch.Tensor) else ub, dtype=np.float64).ravel()
    if lb_arr.shape != (d,) or ub_arr.shape != (d,):
        raise ValueError(f"lb and ub must have shape ({d},), got {lb_arr.shape} and {ub_arr.shape}")
    sampler = qmc.LatinHypercube(d=d, seed=int(seed) & 0x7FFFFFFF)
    unit = sampler.random(n=n)
    return lb_arr[None, :] + unit * (ub_arr - lb_arr)[None, :]


def generate_lhs_tensor(
    n_samples: int,
    lb: torch.Tensor,
    ub: torch.Tensor,
    seed: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """生成与指定 PyTorch 设备/精度对齐的确定性 LHS 样本张量。"""

    arr = generate_lhs_samples(n_samples, int(lb.numel()), lb, ub, seed)
    return torch.as_tensor(
        arr,
        device=lb.device if device is None else device,
        dtype=lb.dtype if dtype is None else dtype,
    )
