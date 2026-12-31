"""实验协议和三创新点主-从多智能体固定基准定义。"""

from __future__ import annotations

from dataclasses import dataclass
import math

from evox.problems.numerical import (
    DTLZ1,
    DTLZ2,
    DTLZ3,
    DTLZ4,
    DTLZ5,
    DTLZ6,
    DTLZ7,
)
from ..runtime.types import SPECIALIST_TRACKS, TRACKS

DTLZ_PROBLEMS = {
    "DTLZ1": DTLZ1,
    "DTLZ2": DTLZ2,
    "DTLZ3": DTLZ3,
    "DTLZ4": DTLZ4,
    "DTLZ5": DTLZ5,
    "DTLZ6": DTLZ6,
    "DTLZ7": DTLZ7,
}

# v45 三创新点协议（方案一）：
# 1. A1: 留一法反事实仲裁与动态三态采样配额主协调器（w/o-Coordinator 严格消融）
# 2. v44 已验证创新点二: 参考方向驱动的结构创新与代理可分二次趋势共演化（w/o-Innovation 严格消融）
# 3. B1: 问题景观指纹与代理残差-跃迁轨迹双层情节记忆（w/o-Memory 严格消融）
ABLATION_VERSION = "three_innovations_v45_loo_portfolio_directional_coevolution_episodic_memory_m4_r25"

DEFAULT_DIMENSIONS = (10, 30, 50)

VARIANTS = (
    "NSGA-II",
    "SAEA-Base",
    "w/o-Coordinator",
    "w/o-Innovation",
    "w/o-Memory",
    "Full",
)

CORE_INNOVATIONS = (
    "loo_counterfactual_arbitration_and_dynamic_infill_portfolio_coordination",
    "reference_direction_parent_reconstruction_and_surrogate_coevolution",
    "landscape_fingerprint_and_residual_transition_episodic_memory",
)

CORE_ABLATION_VARIANTS = (
    "w/o-Coordinator",
    "w/o-Innovation",
    "w/o-Memory",
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    use_surrogate: bool
    use_agents: bool
    innovation_mode: str
    allow_formula_innovation: bool
    use_prior_rag: bool
    use_online_rag: bool
    adaptive_coordination: bool = True
    search_threshold: float = 0.55
    surrogate_threshold: float = 0.55
    population_threshold: float = 0.50
    selection_mode: str = "nsga2"
    # v41 的结构创新模式。legacy_formula 只用于兼容旧代码，正式实验使用 reference_population。
    structure_mode: str = "legacy_formula"
    allow_population_innovation: bool = True
    enable_rollback: bool = True
    use_coordinator_agent: bool | None = None


_VARIANT_SPECS = {
    "NSGA-II": VariantSpec(
        "NSGA-II",
        False,
        False,
        "parameter_tuning",
        False,
        False,
        False,
        False,
        selection_mode="nsga2",
    ),
    "NSGA-III": VariantSpec(
        "NSGA-III",
        False,
        False,
        "parameter_tuning",
        False,
        False,
        False,
        False,
        selection_mode="nsga3",
    ),
    # 三个核心创新点的共同代理辅助基线：固定基础局部核代理 + 固定参考方向选择 + 标准 SBX/PM
    "SAEA-Base": VariantSpec(
        "SAEA-Base",
        True,
        False,
        "parameter_tuning",
        False,
        False,
        False,
        False,
        selection_mode="nsga3",
    ),
    # 消融创新点 1（A1 LOO 反事实仲裁与动态三态采样配额协调器）：保留创新点二与双层记忆
    "w/o-Coordinator": VariantSpec(
        "w/o-Coordinator",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        False,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    ),
    # 消融创新点 2（参考方向结构创新、算子合成与代理趋势共演化）：保留主协调器与双层记忆
    "w/o-Innovation": VariantSpec(
        "w/o-Innovation",
        True,
        True,
        "parameter_tuning",
        False,
        True,
        True,
        True,
        selection_mode="nsga3",
        structure_mode="parameter_only",
        allow_population_innovation=False,
    ),
    # 消融创新点 3（B1 景观指纹与代理残差-跃迁轨迹双层记忆）：保留主协调器与创新点二
    "w/o-Memory": VariantSpec(
        "w/o-Memory",
        True,
        True,
        "innovate",
        True,
        False,
        False,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    ),
    # 完整方法：A1 协调器 + 创新点二 + B1 双层情节记忆
    "Full": VariantSpec(
        "Full",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    ),
    # 无 LLM 对照变体（同动作空间、同门控、同试运行与回滚）
    "Rule-Based": VariantSpec(
        "Rule-Based",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    ),
    "Random-Policy": VariantSpec(
        "Random-Policy",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
    ),
    # 独立消融：保留全部 LLM 协调与记忆，但关闭回滚
    "w/o-Rollback": VariantSpec(
        "w/o-Rollback",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
        enable_rollback=False,
    ),
    # 干净协调器消融：仅移除 Master Coordinator 调用，保留 3 个 specialist 与自适应批大小 q
    "w/o-Coordinator-Clean": VariantSpec(
        "w/o-Coordinator-Clean",
        True,
        True,
        "innovate",
        True,
        True,
        True,
        True,
        selection_mode="adaptive_nsga3",
        structure_mode="dual_synthesis",
        allow_population_innovation=True,
        use_coordinator_agent=False,
    ),
}


def variant_spec(name: str) -> VariantSpec:
    try:
        return _VARIANT_SPECS[name]
    except KeyError as exc:
        raise ValueError(f"unknown ablation variant: {name}") from exc


@dataclass(frozen=True)
class BudgetPlan:
    """把总真实评估预算转换为初始评估和每轮评估批次。"""

    total_evaluations: int
    initial_evaluations: int
    iterations: int
    exact_batch_size: int

    @classmethod
    def for_dimension(cls, n_var: int, total_evaluations: int = 600, iterations: int = 20) -> "BudgetPlan":
        if n_var < 1 or total_evaluations < 1 or iterations < 1:
            raise ValueError("n_var, total_evaluations and iterations must be positive")
        initial = 100 if n_var <= 100 else 200
        remaining = total_evaluations - initial
        if remaining <= 0 or remaining % iterations != 0:
            raise ValueError("remaining evaluation budget must be positive and divisible by iterations")
        return cls(
            total_evaluations=total_evaluations,
            initial_evaluations=initial,
            iterations=iterations,
            exact_batch_size=remaining // iterations,
        )


@dataclass(frozen=True)
class AblationConfig:
    total_evaluations: int = 600
    iterations: int = 20
    population_size: int = 50
    independent_runs: int = 25
    number_of_results: int = 25
    backend_mode: str = "rule"
    llm_max_retries: int = 4
    llm_retry_backoff: float = 2.0
    llm_min_request_interval: float = 0.5
    llm_failure_mode: str = "raise"
    n_var: int = 100
    n_objs: int = 4
    problems: tuple[str, ...] = tuple(DTLZ_PROBLEMS)
    variants: tuple[str, ...] = VARIANTS
    specialist_tracks: tuple[str, ...] = SPECIALIST_TRACKS
    use_coordinator_agent: bool = True
    dispatch_interval: int = 25
    parallel_workers: int = 1
    llm_refresh_period: int = 1
    llm_arbiter_period: int = 1
    llm_max_tokens: int = 1280
    llm_max_format_attempts: int = 2
    llm_cache_size: int = 256
    llm_job_retries: int = 2
    budget_equalization: bool = False
    policy_trial_evaluations: int = 25
    policy_trial_reject_threshold: float = 0.0
    formula_trial_reject_threshold: float = 0.0
    policy_update_rate: float = 0.65
    device: str = "cuda"
    output_dir: str = "outputs/ablation"

    def __post_init__(self) -> None:
        if self.parallel_workers < 1:
            raise ValueError("parallel_workers must be positive")
        if not self.problems or any(problem not in DTLZ_PROBLEMS for problem in self.problems):
            raise ValueError("problems must contain valid DTLZ problem names")
        if not self.variants or any(variant not in _VARIANT_SPECS for variant in self.variants):
            raise ValueError("variants must contain valid ablation variants")
        if not self.specialist_tracks or any(track not in TRACKS for track in self.specialist_tracks):
            raise ValueError("specialist_tracks must contain valid specialist tracks")
        if not isinstance(self.use_coordinator_agent, bool):
            raise ValueError("use_coordinator_agent must be boolean")
        if self.llm_refresh_period < 1:
            raise ValueError("llm_refresh_period must be positive")
        if self.llm_arbiter_period < 1:
            raise ValueError("llm_arbiter_period must be positive")
        if self.llm_max_tokens < 1:
            raise ValueError("llm_max_tokens must be positive")
        if self.llm_max_format_attempts < 1:
            raise ValueError("llm_max_format_attempts must be positive")
        if self.llm_cache_size < 0:
            raise ValueError("llm_cache_size must be non-negative")
        if self.llm_job_retries < 0:
            raise ValueError("llm_job_retries must be non-negative")
        if not isinstance(self.budget_equalization, bool):
            raise ValueError("budget_equalization must be boolean")
        if self.budget_equalization:
            if self.dispatch_interval < 1:
                raise ValueError("dispatch_interval must be positive")
            if self.backend_mode == "llm" and (
                self.llm_cache_size
                or self.llm_max_format_attempts != 1
                or self.llm_failure_mode != "raise"
            ):
                raise ValueError("Equal budgets require no cache, format retries, fallback or job retries")
        if self.policy_trial_evaluations < 1:
            raise ValueError("policy_trial_evaluations must be positive")
        if not math.isfinite(float(self.policy_trial_reject_threshold)):
            raise ValueError("policy_trial_reject_threshold must be finite")
        if not math.isfinite(float(self.formula_trial_reject_threshold)):
            raise ValueError("formula_trial_reject_threshold must be finite")
        if not math.isfinite(float(self.policy_update_rate)) or not 0.0 < float(self.policy_update_rate) <= 1.0:
            raise ValueError("policy_update_rate must be in (0, 1]")


def calls_per_trial_slot(config: AblationConfig) -> int:
    """返回等预算模式下每次策略刷新占用的总 Agent 请求槽位数（主 Agent + 专职子 Agent 群）。"""

    return len(config.specialist_tracks) + (1 if config.use_coordinator_agent else 0)


def agent_schedule(config: AblationConfig) -> tuple[list[int], list[int]]:
    """按完成的真实评估数预先确定分诊和试运行时点，排除预算终点。"""

    plan = BudgetPlan.for_dimension(config.n_var, config.total_evaluations, config.iterations)
    if config.budget_equalization and config.policy_trial_evaluations != plan.exact_batch_size:
        raise ValueError("An equalized trial must use one exact evaluation batch")
    stride = math.ceil(config.dispatch_interval / plan.exact_batch_size) * plan.exact_batch_size
    dispatches = list(range(plan.initial_evaluations, plan.total_evaluations, stride))
    return dispatches, dispatches[:: config.llm_refresh_period]


def parse_dimension_list(value: str) -> list[int]:
    """解析命令行中的多个决策维度，并保持用户给出的顺序。"""

    dimensions: list[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        dimension = int(token)
        if dimension < 1:
            raise ValueError("all dimensions must be positive")
        if dimension not in dimensions:
            dimensions.append(dimension)
    if not dimensions:
        raise ValueError("at least one dimension is required")
    return dimensions


def _format_mean_std(mean: float, std: float) -> str:
    """用适合 Markdown 的形式展示均值和标准差。"""

    def format_value(value: float) -> str:
        absolute = abs(value)
        if absolute >= 10000 or (0 < absolute < 0.001):
            return f"{value:.6e}"
        return f"{value:.6g}"

    return f"{format_value(mean)} ± {format_value(std)}"
