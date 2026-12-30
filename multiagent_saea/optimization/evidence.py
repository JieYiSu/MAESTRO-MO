"""在同一真实评估批次中比较旧策略、单轨提案与联合提案。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, TYPE_CHECKING

import numpy as np
import torch
from moocore import hypervolume

from ..runtime.types import AgentAction, PolicyState, SPECIALIST_TRACKS
from .reference import _das_dennis_reference_vectors


# 每个分支通常只获得少量真实样本，低于该优势时视为抽样噪声，不切换当前策略。
MIN_TRUE_ADVANTAGE = 5e-3

if TYPE_CHECKING:
    from .nsga2 import BudgetedNSGA2


@dataclass(frozen=True)
class TrialArm:
    """一种独立试运行策略及其来源动作。"""

    name: str
    action_indices: tuple[int, ...]
    policy: PolicyState


@dataclass(frozen=True)
class ArmResult:
    """单个策略分支获得的真实多目标改变量。"""

    name: str
    evaluations: int
    hv_gain: float
    direction_gain: float
    advantage: float


@dataclass(frozen=True)
class TrialBatch:
    """一次真实评估调用所需的候选点、代理预测与来源标签。"""

    selected: torch.Tensor
    predicted: torch.Tensor
    sizes: tuple[int, ...]
    formula_mask: torch.Tensor
    guided_mask: torch.Tensor


@dataclass(frozen=True)
class TrialResult:
    """同批试运行比较结果。"""

    arms: tuple[ArmResult, ...]
    winner: TrialArm
    individual: dict[int, ArmResult]
    joint_surplus: float | None

    def as_dict(self) -> dict:
        return {
            "winner": self.winner.name,
            "joint_surplus": self.joint_surplus,
            "arms": [vars(row) for row in self.arms],
            "individual": {str(index): vars(row) for index, row in self.individual.items()},
        }


def build_arms(
    incumbent: PolicyState,
    actions: list[AgentAction],
    coordinated: bool,
    policy_builder: Callable[[tuple[int, ...]], PolicyState],
) -> list[TrialArm]:
    """建立控制、单轨和联合分支，确保同轨重复提案仍单独参赛。"""

    arms = [TrialArm("control", (), replace(incumbent))]
    active_indices: list[int] = []
    used_names: set[str] = set()
    for index, action in enumerate(actions):
        if not action.changes_policy or action.track not in SPECIALIST_TRACKS:
            continue
        name = action.track
        if name in used_names:
            name = f"{action.track}_{index}"
        used_names.add(name)
        active_indices.append(index)
        arms.append(TrialArm(name, (index,), policy_builder((index,))))

    if coordinated and len(active_indices) >= 2:
        indices = tuple(active_indices)
        arms.append(TrialArm("joint", indices, policy_builder(indices)))
    return arms


def _objective_gains(
    baseline: np.ndarray,
    samples: np.ndarray,
    directions: np.ndarray,
    reference: np.ndarray,
    initial_hv: float,
) -> tuple[float, float]:
    """对固定旧前沿计算归一化 HV 改善和参考方向改善。"""

    if not np.isfinite(samples).all():
        return 0.0, 0.0
    # baseline 和 samples 必须已经用同一组 origin/span 归一化。
    # 不能在这里根据已归一化 baseline 再次推断尺度，否则会把真实观测映射到错误坐标系。
    points = np.concatenate((baseline, samples), axis=0)
    points = points[np.isfinite(points).all(axis=1)]
    inside = points[(points <= reference).all(axis=1)]
    after_hv = float(hypervolume(inside, ref=reference)) if inside.size else 0.0
    hv_gain = (after_hv - initial_hv) / max(1e-12, initial_hv)

    def best_by_direction(values: np.ndarray) -> np.ndarray:
        weighted = values[:, None, :] / (directions[None, :, :] + 0.02)
        return weighted.max(axis=2).min(axis=0)

    old_best = best_by_direction(baseline)
    new_best = best_by_direction(samples)
    direction_gain = (old_best - new_best) / (1.0 + np.abs(old_best))
    return float(np.clip(hv_gain, -1.0, 1.0)), float(np.clip(direction_gain.mean(), -1.0, 1.0))


def compare_arms(
    arms: list[TrialArm],
    previous: torch.Tensor,
    observations: torch.Tensor,
    sizes: tuple[int, ...] | list[int],
) -> TrialResult:
    """用试运行前冻结的真实前沿，评估每个分支的边际贡献。"""

    if not arms or arms[0].name != "control":
        raise ValueError("the first trial arm must be the control")
    if len(arms) != len(sizes) or sum(sizes) != len(observations) or min(sizes) < 1:
        raise ValueError("each arm must own a nonempty, disjoint portion of the observed batch")

    finite = previous[torch.isfinite(previous).all(dim=1)]
    if finite.numel() == 0:
        raise ValueError("a finite pre-trial front is required")
    baseline_raw = finite.detach().cpu().double().numpy()
    origin = baseline_raw.min(axis=0)
    span = np.maximum(np.ptp(baseline_raw, axis=0), 1e-8)
    baseline = (baseline_raw - origin) / span
    reference = np.full(baseline.shape[1], 1.15, dtype=np.float64)
    baseline = baseline[(baseline <= reference).all(axis=1)]
    initial_hv = float(hypervolume(baseline, ref=reference)) if baseline.size else 0.0
    directions = _das_dennis_reference_vectors(
        int(previous.shape[1]), 24, torch.device("cpu"), torch.float64
    ).numpy()

    observed_raw = observations.detach().cpu().double().numpy()
    if not np.isfinite(observed_raw).all():
        observed_raw = np.nan_to_num(observed_raw, nan=np.inf, posinf=np.inf, neginf=-np.inf)
    observed = (observed_raw - origin) / span
    group_results: list[tuple[TrialArm, float, float, float]] = []
    start = 0
    common_size = min(int(size) for size in sizes)
    for arm, size in zip(arms, sizes):
        # 真实批次可能无法被所有分支整除。只比较每个分支相同长度的前缀，
        # 额外样本仍然已完成真实评估，但不进入分支胜负统计，避免预算不对称。
        group = observed[start : start + common_size]
        start += size
        hv_gain, direction_gain = _objective_gains(
            baseline, group, directions, reference, initial_hv
        )
        # 两个分量使用相同方向，避免以目标均值掩盖真实前沿覆盖。
        score = 0.70 * hv_gain + 0.30 * direction_gain
        group_results.append((arm, hv_gain, direction_gain, score))

    control_score = group_results[0][3]
    results = tuple(
        ArmResult(
            arm.name,
            common_size,
            float(hv_gain),
            float(direction_gain),
            float(score - control_score),
        )
        for arm, hv_gain, direction_gain, score in group_results
    )
    individual = {
        arm.action_indices[0]: result
        for arm, result in zip(arms, results)
        if len(arm.action_indices) == 1
    }

    best_index = max(range(1, len(results)), key=lambda index: results[index].advantage, default=0)
    # 五个点每组时，极小正差异容易来自抽样噪声。要求最小可辨改变量后才替换 incumbent。
    winner = arms[best_index] if results[best_index].advantage > MIN_TRUE_ADVANTAGE else arms[0]
    joint_surplus = None
    if arms[-1].name == "joint":
        joint_score = group_results[-1][3]
        best_single = max(item[3] for item in group_results[:-1])
        joint_surplus = float(joint_score - best_single)
    return TrialResult(results, winner, individual, joint_surplus)


def trial_batch(algorithm: BudgetedNSGA2, arms: list[TrialArm], budget: int) -> TrialBatch:
    """生成每个分支的候选并在一次真实评估批次中平均分配名额。"""

    if not arms or budget < len(arms):
        raise ValueError("the true-evaluation batch must provide at least one slot per arm")

    arm_count = len(arms)
    sizes = tuple(budget // arm_count + int(index < budget % arm_count) for index in range(arm_count))
    initial_rng = algorithm._capture_rng_state()
    saved_policy = algorithm.policy_state
    saved_train_x = algorithm.surrogate.train_x
    saved_train_y = algorithm.surrogate.train_y
    saved_baseline = algorithm._trial_baseline_policy
    saved_trial_active = algorithm._evidence_trial_active
    saved_trial_incumbent = algorithm._evidence_trial_incumbent
    control_rng = initial_rng
    selected_parts: list[torch.Tensor] = []
    prediction_parts: list[torch.Tensor] = []
    formula_parts: list[torch.Tensor] = []
    guided_parts: list[torch.Tensor] = []

    try:
        algorithm._trial_baseline_policy = None
        algorithm._evidence_trial_active = True
        algorithm._evidence_trial_incumbent = replace(arms[0].policy)
        for index, (arm, count) in enumerate(zip(arms, sizes)):
            algorithm._restore_rng_state(initial_rng)
            algorithm.policy_state = replace(arm.policy)
            algorithm.surrogate.train_x = saved_train_x
            algorithm.surrogate.train_y = saved_train_y
            algorithm._sync_policy_state()
            pool = algorithm._generate_offspring_impl()
            formula_mask = algorithm._last_formula_mask
            guided_mask = algorithm._last_guided_mask
            chosen, predicted, _ = algorithm._select_infill(pool, count=count)
            chosen_indices = algorithm._infill_indices
            if chosen_indices is None:
                raise RuntimeError("infill selection did not return candidate indices")

            empty = torch.zeros(pool.shape[0], dtype=torch.bool, device=pool.device)
            formula_source = formula_mask if formula_mask is not None else empty
            guided_source = guided_mask if guided_mask is not None else empty
            formula_parts.append(formula_source[chosen_indices])
            guided_parts.append(guided_source[chosen_indices])
            selected_parts.append(chosen)
            prediction_parts.append(predicted)
            if index == 0:
                control_rng = algorithm._capture_rng_state()
    finally:
        algorithm.policy_state = saved_policy
        algorithm.surrogate.train_x = saved_train_x
        algorithm.surrogate.train_y = saved_train_y
        algorithm._sync_policy_state()
        algorithm._trial_baseline_policy = saved_baseline
        algorithm._evidence_trial_active = saved_trial_active
        algorithm._evidence_trial_incumbent = saved_trial_incumbent
        algorithm._restore_rng_state(control_rng)

    return TrialBatch(
        selected=torch.cat(selected_parts, dim=0),
        predicted=torch.cat(prediction_parts, dim=0),
        sizes=sizes,
        formula_mask=torch.cat(formula_parts, dim=0),
        guided_mask=torch.cat(guided_parts, dim=0),
    )
