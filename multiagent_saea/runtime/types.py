"""多智能体 SAEA 使用的结构化数据类型。

所有从主 Agent 与各专职子 Agent 返回的提案都会先转换为此处定义并校验的类型，
再进入 EvoX 数值执行层，从而将高层算法/模型结构合成与底层张量计算安全解耦。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping


TRACKS = ("evolution", "population", "surrogate")
SPECIALIST_TRACKS = ("evolution", "population", "surrogate")
LEGACY_DUAL_TRACKS = ("evolution", "surrogate")
NON_POLICY_SKILLS = frozenset(
    {"ValidationGate", "QuerySynergyMemory", "SchedulePairedTrial", "CoordinateSubAgents"}
)
INNOVATION_TYPES = (
    "parameter_tuning",
    "operator_synthesis",
    "surrogate_invention",
    "population_invention",
    "coordination_plan",
    "validation",
)
ACQUISITION_MODES = frozenset(
    {"balanced", "lcb", "novelty", "exploit", "pbi_lcb", "ehvi_niche"}
)
SELECTION_STRATEGIES = frozenset(
    {"nsga3", "active_manifold", "asf_nsga3", "pbi_niching"}
)


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class ReliabilitySnapshot:
    """描述当前演化搜索、目标流形覆盖和代理模型状态的诊断快照。

    所有误差和缺陷指标约定归一化到 ``[0, 1]``，越大表示瓶颈越严重；
    ``rank_reliability`` 和 ``hv_improvement`` 为正向质量指标，越大越好。
    """

    rank_reliability: float
    calibration_error: float
    acquisition_error: float
    stagnation: float
    diversity_deficit: float
    coverage_deficit: float
    hv_improvement: float
    remaining_budget: int
    landscape_fingerprint: Mapping[str, float] = field(default_factory=dict)

    def search_diagnostic(self) -> float:
        """计算演化算子搜索轨道的收敛与逃逸瓶颈强度。"""

        hv_deficit = _clip(1.0 - 2.0 * float(self.hv_improvement), 0.0, 1.0)
        values = (
            float(self.stagnation),
            float(self.diversity_deficit),
            float(self.coverage_deficit),
            hv_deficit,
        )
        return _clip(sum(values) / len(values), 0.0, 1.0)

    def population_diagnostic(self) -> float:
        """计算种群与参考方向流形重构轨道的覆盖与均匀性瓶颈强度。"""

        hv_deficit = _clip(1.0 - 2.0 * float(self.hv_improvement), 0.0, 1.0)
        return _clip(
            0.50 * float(self.coverage_deficit)
            + 0.30 * float(self.diversity_deficit)
            + 0.20 * hv_deficit,
            0.0,
            1.0,
        )

    def surrogate_diagnostic(self) -> float:
        """计算代理模型与采集轨道的拟合及排序失真瓶颈强度。"""

        values = (
            1.0 - float(self.rank_reliability),
            float(self.calibration_error),
            float(self.acquisition_error),
        )
        return _clip(sum(values) / len(values), 0.0, 1.0)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rank_reliability": float(self.rank_reliability),
            "calibration_error": float(self.calibration_error),
            "acquisition_error": float(self.acquisition_error),
            "stagnation": float(self.stagnation),
            "diversity_deficit": float(self.diversity_deficit),
            "coverage_deficit": float(self.coverage_deficit),
            "hv_improvement": float(self.hv_improvement),
            "remaining_budget": int(self.remaining_budget),
        }
        if self.landscape_fingerprint:
            payload["landscape_fingerprint"] = {
                str(k): float(v) for k, v in self.landscape_fingerprint.items()
            }
        return payload


@dataclass(frozen=True)
class CoordinatorPlan:
    """主 Agent（Main Coordinator）对多个专职子 Agent 的全局协同调度方案。"""

    priority_tracks: tuple[str, ...] = SPECIALIST_TRACKS
    track_weights: Mapping[str, float] = field(
        default_factory=lambda: {"evolution": 0.5, "population": 0.5, "surrogate": 0.5}
    )
    directives: Mapping[str, str] = field(default_factory=dict)
    coupling_mode: str = "balanced_synergy"
    reason: str = ""
    portfolio_quotas: tuple[float, float, float] | None = None

    def weight_for(self, track: str, default: float = 0.5) -> float:
        raw = self.track_weights.get(track, default)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return default
        return _clip(value, 0.05, 1.0) if math.isfinite(value) else default

    def directive_for(self, track: str) -> str:
        return str(self.directives.get(track, "")).strip()


@dataclass(frozen=True)
class DispatchDecision:
    """主 Agent 对当前优化瓶颈做出的多轨道分派结果。"""

    active_tracks: tuple[str, ...]
    reason: str
    search_diagnostic: float
    surrogate_diagnostic: float
    population_diagnostic: float = 0.0
    coordinator_plan: CoordinatorPlan | None = None


@dataclass(frozen=True)
class AgentAction:
    """由主/子 Agent 提出的、可被执行器验证的结构化创新动作。"""

    track: str
    skill_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    expected_effect: str = ""
    evidence_ids: tuple[str, ...] = ()
    risk: str = ""
    innovation_id: str = ""
    innovation_type: str = "parameter_tuning"
    operator_expression: str = ""
    acquisition_expression: str = ""
    formula_mix_weight: float = 0.25
    novelty_claim: str = ""
    validation_plan: Mapping[str, Any] = field(default_factory=dict)

    @property
    def changes_policy(self) -> bool:
        """返回动作是否会修改 EvoX 当前搜索或代理模型策略。"""

        return self.skill_id not in NON_POLICY_SKILLS

    def validated(self) -> "AgentAction":
        """验证动作合法性并裁剪数值/枚举参数范围。"""

        if self.track not in TRACKS:
            raise ValueError(f"unsupported track: {self.track}")
        if not self.skill_id.strip():
            raise ValueError("skill_id cannot be empty")
        if self.innovation_type not in INNOVATION_TYPES:
            raise ValueError(f"unsupported innovation_type: {self.innovation_type}")

        from ..optimization.operators import (
            validate_acquisition_expression,
            validate_operator_expression,
        )
        from ..optimization.surrogate import normalize_surrogate_family

        normalized_expression = self.operator_expression
        normalized_acquisition_expr = str(self.acquisition_expression or "").strip()
        normalized_innovation_type = self.innovation_type

        if self.track == "surrogate":
            if normalized_innovation_type == "operator_synthesis":
                normalized_innovation_type = "surrogate_invention"
            # 若代理子 Agent 将合法采集公式填在 operator_expression 中，将其提取到
            # acquisition_expression；自由文本元数据则安全清空，不送入演化变异器。
            if not normalized_acquisition_expr and str(normalized_expression or "").strip():
                try:
                    normalized_acquisition_expr = validate_acquisition_expression(normalized_expression)
                except ValueError:
                    normalized_acquisition_expr = ""
            normalized_expression = ""
        elif self.track == "population":
            if normalized_innovation_type == "operator_synthesis":
                normalized_innovation_type = "population_invention"
            normalized_expression = ""
            normalized_acquisition_expr = ""
        else:
            normalized_acquisition_expr = ""
            if normalized_innovation_type != "operator_synthesis":
                normalized_expression = ""

        if normalized_innovation_type == "operator_synthesis":
            if not self.innovation_id.strip():
                raise ValueError("operator synthesis requires innovation_id")
            if not self.operator_expression.strip():
                raise ValueError("operator synthesis requires operator_expression")
            if not self.novelty_claim.strip():
                raise ValueError("operator synthesis requires novelty_claim")
            normalized_expression = validate_operator_expression(self.operator_expression)

        if normalized_acquisition_expr:
            normalized_acquisition_expr = validate_acquisition_expression(normalized_acquisition_expr)

        bounds = {
            "mutation_scale": (0.0, 1.0),
            "mutation_probability": (0.0, 1.0),
            "crossover_probability": (0.0, 1.0),
            "exploration_weight": (0.0, 1.0),
            "uncertainty_weight": (0.0, 1.0),
            "novelty_weight": (0.0, 1.0),
            "reference_bias": (0.0, 1.0),
            "niche_penalty": (0.5, 10.0),
            "offspring_multiplier": (1.0, 8.0),
            "training_window": (64.0, 8192.0),
            "elite_fraction": (0.01, 0.9),
            "length_scale": (1e-6, 10.0),
            "ridge_noise": (1e-6, 0.5),
            "ard_strength": (0.0, 1.0),
            "gp_weight": (0.0, 1.0),
            "trend_weight": (0.0, 1.0),
            "local_weight": (0.0, 1.0),
            "formula_mix_weight": (0.05, 0.45),
        }

        clean_parameters: dict[str, Any] = dict(self.parameters)
        if "acquisition_expression" in clean_parameters and not normalized_acquisition_expr:
            candidate_acq = str(clean_parameters.pop("acquisition_expression") or "").strip()
            if candidate_acq and self.track == "surrogate":
                try:
                    normalized_acquisition_expr = validate_acquisition_expression(candidate_acq)
                except ValueError:
                    normalized_acquisition_expr = ""
        else:
            clean_parameters.pop("acquisition_expression", None)

        for name, (lower, upper) in bounds.items():
            if name not in clean_parameters:
                continue
            value = float(clean_parameters[name])
            if not math.isfinite(value):
                raise ValueError(f"parameter {name} must be finite")
            clean_parameters[name] = _clip(value, lower, upper)

        if "acquisition_mode" in clean_parameters:
            mode = str(clean_parameters["acquisition_mode"]).strip().lower()
            mode_aliases = {
                "pbi": "pbi_lcb",
                "ehvi": "ehvi_niche",
                "maximin": "ehvi_niche",
                "ucb": "lcb",
            }
            mode = mode_aliases.get(mode, mode)
            if mode not in ACQUISITION_MODES:
                raise ValueError(
                    f"acquisition_mode must be one of {', '.join(sorted(ACQUISITION_MODES))}"
                )
            clean_parameters["acquisition_mode"] = mode

        if "surrogate_family" in clean_parameters:
            clean_parameters["surrogate_family"] = normalize_surrogate_family(
                str(clean_parameters["surrogate_family"])
            )

        if "selection_strategy" in clean_parameters:
            strategy = str(clean_parameters["selection_strategy"]).strip().lower()
            strategy_aliases = {
                "active_cone": "active_manifold",
                "manifold": "active_manifold",
                "adaptive": "active_manifold",
                "asf": "asf_nsga3",
                "pbi": "pbi_niching",
            }
            strategy = strategy_aliases.get(strategy, strategy)
            if strategy not in SELECTION_STRATEGIES:
                raise ValueError(
                    f"selection_strategy must be one of {', '.join(sorted(SELECTION_STRATEGIES))}"
                )
            clean_parameters["selection_strategy"] = strategy

        return replace(
            self,
            parameters=clean_parameters,
            innovation_type=normalized_innovation_type,
            operator_expression=normalized_expression,
            acquisition_expression=normalized_acquisition_expr,
        )

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "track": self.track,
            "skill_id": self.skill_id,
            "parameters": dict(self.parameters),
            "expected_effect": self.expected_effect,
            "evidence_ids": list(self.evidence_ids),
            "risk": self.risk,
            "innovation_id": self.innovation_id,
            "innovation_type": self.innovation_type,
            "operator_expression": self.operator_expression,
            "novelty_claim": self.novelty_claim,
            "validation_plan": dict(self.validation_plan),
        }
        if self.acquisition_expression:
            payload["acquisition_expression"] = self.acquisition_expression
        return payload


@dataclass
class PolicyState:
    """EvoX 执行层当前采用的演化算子、种群流形选择与异构代理配置。"""

    mutation_probability: float = 0.2
    crossover_probability: float = 0.9
    exploration_weight: float = 0.35
    uncertainty_weight: float = 0.5
    novelty_weight: float = 0.35
    surrogate_length_scale: float = 0.25
    training_window: int = 4096
    offspring_multiplier: float = 1.0
    elite_fraction: float = 0.2
    reference_bias: float = 0.25
    niche_penalty: float = 3.5
    selection_strategy: str = "active_manifold"
    surrogate_family: str = "local_nw"
    ridge_noise: float = 1e-3
    ard_strength: float = 0.0
    gp_weight: float = 0.45
    trend_weight: float = 0.35
    local_weight: float = 0.20
    acquisition_mode: str = "balanced"
    operator_expression: str = ""
    acquisition_expression: str = ""
    formula_mix_weight: float = 0.25

    def apply(self, action: AgentAction) -> None:
        """把验证后的子 Agent 动作映射到执行层策略与模型架构。"""

        action = action.validated()
        params = action.parameters
        if "mutation_scale" in params:
            self.mutation_probability = float(params["mutation_scale"])
        if "mutation_probability" in params:
            self.mutation_probability = float(params["mutation_probability"])
        if "crossover_probability" in params:
            self.crossover_probability = float(params["crossover_probability"])
        if "exploration_weight" in params:
            self.exploration_weight = float(params["exploration_weight"])
        if "uncertainty_weight" in params:
            self.uncertainty_weight = float(params["uncertainty_weight"])
        if "novelty_weight" in params:
            self.novelty_weight = float(params["novelty_weight"])
        if "training_window" in params:
            self.training_window = int(round(float(params["training_window"])))
        if "offspring_multiplier" in params:
            self.offspring_multiplier = float(params["offspring_multiplier"])
        if "elite_fraction" in params:
            self.elite_fraction = float(params["elite_fraction"])
        if "reference_bias" in params:
            self.reference_bias = _clip(float(params["reference_bias"]), 0.0, 1.0)
        if "niche_penalty" in params:
            self.niche_penalty = _clip(float(params["niche_penalty"]), 0.5, 10.0)
        if "selection_strategy" in params:
            self.selection_strategy = str(params["selection_strategy"]).strip().lower()
        if "surrogate_family" in params:
            self.surrogate_family = str(params["surrogate_family"]).strip().lower()
        if "ridge_noise" in params:
            self.ridge_noise = _clip(float(params["ridge_noise"]), 1e-6, 0.5)
        if "ard_strength" in params:
            self.ard_strength = _clip(float(params["ard_strength"]), 0.0, 1.0)
        if "gp_weight" in params:
            self.gp_weight = _clip(float(params["gp_weight"]), 0.0, 1.0)
        if "trend_weight" in params:
            self.trend_weight = _clip(float(params["trend_weight"]), 0.0, 1.0)
        if "local_weight" in params:
            self.local_weight = _clip(float(params["local_weight"]), 0.0, 1.0)
        if "acquisition_mode" in params:
            self.acquisition_mode = str(params["acquisition_mode"]).strip().lower()
        if "length_scale" in params:
            self.surrogate_length_scale = float(params["length_scale"])

        if (
            action.track == "evolution"
            and action.innovation_type == "operator_synthesis"
            and action.operator_expression
        ):
            from ..optimization.operators import validate_operator_expression

            self.operator_expression = validate_operator_expression(action.operator_expression)
            if "formula_mix_weight" in params:
                self.formula_mix_weight = _clip(
                    float(params["formula_mix_weight"]),
                    0.05,
                    0.45,
                )

        if action.track == "surrogate" and action.acquisition_expression:
            from ..optimization.operators import validate_acquisition_expression

            self.acquisition_expression = validate_acquisition_expression(
                action.acquisition_expression
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "mutation_probability": self.mutation_probability,
            "crossover_probability": self.crossover_probability,
            "exploration_weight": self.exploration_weight,
            "uncertainty_weight": self.uncertainty_weight,
            "novelty_weight": self.novelty_weight,
            "surrogate_length_scale": self.surrogate_length_scale,
            "training_window": self.training_window,
            "offspring_multiplier": self.offspring_multiplier,
            "elite_fraction": self.elite_fraction,
            "reference_bias": self.reference_bias,
            "niche_penalty": self.niche_penalty,
            "selection_strategy": self.selection_strategy,
            "surrogate_family": self.surrogate_family,
            "ridge_noise": self.ridge_noise,
            "ard_strength": self.ard_strength,
            "gp_weight": self.gp_weight,
            "trend_weight": self.trend_weight,
            "local_weight": self.local_weight,
            "acquisition_mode": self.acquisition_mode,
            "operator_expression": self.operator_expression,
            "acquisition_expression": self.acquisition_expression,
            "formula_mix_weight": self.formula_mix_weight,
        }
