"""优化指标计算。"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
import torch

from ..optimization.nsga2 import BudgetedNSGA2, _pareto_fronts

try:
    from moocore import hypervolume as _exact_hypervolume
except ImportError:  # pragma: no cover
    _exact_hypervolume = None

def _igd_plus(approximation: torch.Tensor, pareto_front: torch.Tensor) -> float:
    """计算 minimization 方向的 IGD+。"""

    difference = approximation.unsqueeze(0) - pareto_front.unsqueeze(1)
    distance = torch.sqrt(torch.clamp(difference, min=0.0).square().sum(dim=2))
    return float(distance.min(dim=1).values.mean().item())


def _select_result_set(
    population: torch.Tensor,
    fitness: torch.Tensor,
    number_of_results: int,
) -> torch.Tensor:
    """按非支配层取真实解，截断层用归一化最远点采样，避免受数组顺序影响。"""

    if number_of_results < 1:
        raise ValueError("number_of_results must be positive")
    if population.ndim != 2 or fitness.ndim != 2 or population.shape[0] != fitness.shape[0]:
        raise ValueError("population and fitness must be two-dimensional tensors with equal rows")
    finite = torch.isfinite(fitness).all(dim=1)
    filtered_fitness = fitness[finite]
    if filtered_fitness.shape[0] <= number_of_results:
        return filtered_fitness
    # 所有方法共用同一规则，只读取最终真实目标值。先按字典序打破距离并列。
    values = filtered_fitness.detach().cpu().double().numpy()
    order = np.lexsort(values.T[::-1])
    values = values[order]
    chosen: list[int] = []
    for front in _pareto_fronts(torch.from_numpy(values)):
        slots = number_of_results - len(chosen)
        if slots == 0:
            break
        if len(front) <= slots:
            chosen.extend(front)
            continue
        points = values[front]
        lower = points.min(axis=0)
        scaled = (points - lower) / np.maximum(np.ptp(points, axis=0), 1e-12)
        # 从靠近理想点的折中解开始，随后逐次填补覆盖空隙。
        pick = int(np.argmin(np.sum(scaled**2, axis=1)))
        nearest = np.full(len(front), np.inf)
        for _ in range(slots):
            chosen.append(front[pick])
            nearest = np.minimum(nearest, np.sum((scaled - scaled[pick]) ** 2, axis=1))
            nearest[pick] = -np.inf
            pick = int(np.argmax(nearest))
        break
    indices = torch.as_tensor(order[chosen], device=fitness.device)
    return filtered_fitness[indices]


def _normalized_hv(observations: np.ndarray, reference: np.ndarray) -> float:
    """计算参考点归一化后的精确 HV。"""

    observations = np.asarray(observations, dtype=float)
    reference = np.asarray(reference, dtype=float)
    valid = observations[np.isfinite(observations).all(axis=1)]
    valid = valid[(valid <= reference).all(axis=1)]
    if valid.size == 0:
        return 0.0
    if _exact_hypervolume is None:
        raise RuntimeError("moocore is required for the exact benchmark hypervolume")
    volume = float(np.prod(reference))
    if volume <= 0.0:
        return 0.0
    return float(_exact_hypervolume(valid, ref=reference)) / volume


@lru_cache(maxsize=128)
def _benchmark_reference(problem_type: type, n_var: int, n_objs: int) -> np.ndarray:
    """为同一问题和维度生成固定的宽参考点，避免HV被全部过滤。"""

    # 只用固定CPU样本估计该基准问题的常见目标量级，所有方法共享同一个参考点。
    problem = problem_type(d=n_var, m=n_objs)
    generator = torch.Generator(device="cpu").manual_seed(1729 + 17 * n_var + n_objs)
    samples = torch.rand((2048, n_var), generator=generator, device="cpu")
    sampled_fitness = problem.evaluate(samples).detach().cpu()
    pareto_front = problem.pf().detach().cpu()
    sampled_upper = torch.quantile(sampled_fitness, 0.99, dim=0)
    pareto_upper = pareto_front.amax(dim=0)
    # 使用固定的高分位参考点，既覆盖常见的非前沿目标值，也避免过宽参考
    # 让所有方法的HV都接近1。所有方法在同一问题和维度下共享该参考点。
    reference = torch.maximum(sampled_upper, pareto_upper) * 1.25 + 0.1
    return reference.numpy()


def _metrics(problem, algorithm: BudgetedNSGA2, number_of_results: int) -> dict[str, float]:
    fitness = algorithm.fit.detach()
    result_set = _select_result_set(algorithm.pop.detach(), fitness, number_of_results)
    pareto_front = problem.pf().detach().to(device=fitness.device, dtype=fitness.dtype)
    reference = torch.as_tensor(
        _benchmark_reference(type(problem), algorithm.dim, algorithm.n_objs),
        device=fitness.device,
        dtype=fitness.dtype,
    )
    hv_value = _normalized_hv(result_set.cpu().numpy(), reference.cpu().numpy())
    return {
        "hv": hv_value,
        "igd_plus": _igd_plus(result_set, pareto_front),
        "true_evaluations": float(algorithm.true_eval_count.item()),
        "number_of_results": float(result_set.shape[0]),
    }
