"""EvoX 上运行的预算型异构代理辅助多目标进化算法（支持自适应参考流形与种群重构）。

核心机制：
1. 修复并升级基于参考方向的多目标环境选择（NSGA-III 与 Active-Manifold 自适应流形重构），
   采用基于非支配前沿的 ASF 鲁棒极值归一化与精确欧氏法向距离，攻克退化/不连续/偏置前沿。
2. 在后代生成前实施参考方向父代重构，从稀疏生态位优先选择父代，并与锦标赛选择混合。
3. 基于参考方向分解（Tchebycheff / PBI / Maximin-EHVI）与批内排斥（Batch Repulsion）的多目标
   代理采集，彻底消除传统等权均值标量化在凹前沿（DTLZ2-DTLZ6）上的角点坍缩问题。
4. 零额外真实评估开销的初始留一法（LOO）代理可靠性校准与目标空间真实流形覆盖度诊断。
5. 支持演化参数子 Agent、种群子 Agent（活跃流形参考重构）与代理子 Agent
   （异构 GP/Trend-RBF/ARD 集成架构）三轨协同热更新与安全回滚。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import torch

from evox.core import Algorithm, Mutable
from evox.operators.crossover import simulated_binary
from evox.operators.mutation import polynomial_mutation
from evox.operators.selection import nd_environmental_selection, tournament_selection_multifit
from evox.utils import clamp

from .episodic_memory import (
    EpisodicLandscapeMemory,
    EpisodicMemorySnapshot,
    extract_landscape_fingerprint,
)
from .lhs import generate_lhs_tensor
from .operators import evaluate_acquisition_expression, evaluate_operator_expression
from .reference import (
    ReferenceMating,
    _adapt_reference_manifold,
    _das_dennis_grid_cpu,
    _das_dennis_reference_vectors,
    _front_normalization_scale,
    _pareto_fronts,
    nsga3_environmental_selection,
)
from .surrogate import KernelSurrogate, normalize_surrogate_family
from ..runtime.types import AgentAction, PolicyState, ReliabilitySnapshot

try:
    from moocore import hypervolume as _exact_hypervolume
except ImportError:  # pragma: no cover - 由实验环境提供
    _exact_hypervolume = None


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _compute_mtche_boxes_torch(
    y_nd_norm: torch.Tensor,
    ref_dirs: torch.Tensor,
    *,
    z_ideal: float = -0.05,
    z_ref: float = 1.10,
) -> torch.Tensor:
    """纯 PyTorch 计算各参考方向下修正切比雪夫 (mTche) 诱导的轴平行改进盒上界 ``xi`` (K, M)。"""

    lam = ref_dirs.to(dtype=torch.float64).clamp_min(1e-6)
    lam = lam / lam.sum(dim=1, keepdim=True)
    k_dirs, n_objs = int(lam.shape[0]), int(lam.shape[1])
    if y_nd_norm.numel() == 0:
        return torch.full((k_dirs, n_objs), float(z_ref), device=ref_dirs.device, dtype=torch.float64)
    y = y_nd_norm.to(device=ref_dirs.device, dtype=torch.float64)
    if y.ndim == 1:
        y = y.unsqueeze(0)
    z_star = torch.full((n_objs,), float(z_ideal), device=ref_dirs.device, dtype=torch.float64)
    shifted = (y.unsqueeze(0) - z_star.view(1, 1, n_objs)).clamp_min(0.0)
    mtche = (shifted / lam.unsqueeze(1)).amax(dim=2)  # (K, N_nd)
    s_star = mtche.amin(dim=1, keepdim=True)  # (K, 1)
    xi = z_star.unsqueeze(0) + lam * s_star
    return xi.clamp_max(float(z_ref))


def _dirhv_ei_closed_form_torch(
    mu_norm: torch.Tensor,
    sigma_norm: torch.Tensor,
    xi: torch.Tensor,
    *,
    sigma_eps: float = 1e-9,
    pairwise: bool = False,
) -> torch.Tensor:
    """纯 PyTorch 向量化闭式计算 Expected Direction-based Hypervolume Improvement (DirHV-EI)。"""

    mu = mu_norm.to(dtype=torch.float64)
    sigma = sigma_norm.to(dtype=torch.float64).clamp_min(0.0)
    box = xi.to(device=mu.device, dtype=torch.float64)
    if pairwise:
        diff = box - mu
        safe_s = sigma.clamp_min(sigma_eps)
        z = diff / safe_s
        cdf = 0.5 * (1.0 + torch.erf(z * _INV_SQRT_2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * z.square().clamp_max(700.0))
        term = torch.where(sigma > sigma_eps, diff * cdf + sigma * pdf, diff.clamp_min(0.0))
        return term.clamp_min(0.0).prod(dim=1)

    diff = box.unsqueeze(0) - mu.unsqueeze(1)  # (N, K, M)
    s = sigma.unsqueeze(1)
    safe_s = s.clamp_min(sigma_eps)
    z = diff / safe_s
    cdf = 0.5 * (1.0 + torch.erf(z * _INV_SQRT_2))
    pdf = _INV_SQRT_2PI * torch.exp(-0.5 * z.square().clamp_max(700.0))
    term = torch.where(s > sigma_eps, diff * cdf + s * pdf, diff.clamp_min(0.0))
    return term.clamp_min(0.0).prod(dim=2)


@dataclass(frozen=True)
class PolicyCheckpoint:
    """Agent 策略和代理窗口的可恢复快照。"""

    policy_state: PolicyState
    surrogate_train_x: torch.Tensor
    surrogate_train_y: torch.Tensor


@dataclass(frozen=True)
class TrialCheckpoint:
    """短周期试运行前的完整活动搜索状态。"""

    policy: PolicyCheckpoint
    pop: torch.Tensor
    fit: torch.Tensor
    rank: torch.Tensor
    dis: torch.Tensor
    last_rank_reliability: torch.Tensor
    last_calibration_error: torch.Tensor
    last_acquisition_error: torch.Tensor
    last_hv_improvement: torch.Tensor
    no_improvement_steps: torch.Tensor
    best_scalar: torch.Tensor
    step_count: torch.Tensor
    torch_rng_state: torch.Tensor
    cuda_rng_state: tuple[torch.Tensor, ...] | None
    progress_origin: torch.Tensor | None = None
    progress_span: torch.Tensor | None = None
    progress_reference: torch.Tensor | None = None
    progress_hypervolume: float | None = None
    episodic_memory_snapshot: EpisodicMemorySnapshot | None = None
    coordination_regime: str = "balanced_synergy"
    portfolio_quotas: tuple[float, float, float] | None = None
    trend_trust_scale: float = 1.0


class BudgetedNSGA2(ReferenceMating, Algorithm):
    """使用可演化异构代理模型与流形分解采集的多目标进化优化器。"""

    FORMULA_MIX_WEIGHT = 0.25
    FORMULA_ADVANTAGE_MARGIN = 0.02
    FORMULA_MIN_ACCEPT_FRACTION = 0.12
    FORMULA_MIN_STAGNATION_STEPS = 2
    CONTROL_FALLBACK_MAX_FRACTION = 0.50
    CONTROL_RELIABILITY_THRESHOLD = 0.75
    # Independent switches for controlled experiments. Default behavior is unchanged.
    enable_directional_inner = True
    enable_directional_infill = True

    def __init__(
        self,
        pop_size: int,
        n_objs: int,
        lb: torch.Tensor,
        ub: torch.Tensor,
        offspring_pool_size: int | None = None,
        exact_batch_size: int | None = None,
        initial_evaluation_size: int | None = None,
        max_true_evaluations: int | None = None,
        surrogate_length_scale: float = 0.25,
        use_surrogate: bool = True,
        selection_mode: str = "nsga2",
        allow_formula_innovation: bool = True,
        use_coordinated_portfolio: bool = False,
        use_episodic_memory: bool = False,
        adaptive_batch_size: bool = False,
        initial_sampling: str = "lhs",
        initial_seed: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if initial_sampling not in {"lhs", "random"}:
            raise ValueError("initial_sampling must be 'lhs' or 'random'")
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2")
        if n_objs < 1:
            raise ValueError("n_objs must be positive")
        if lb.ndim != 1 or ub.ndim != 1 or lb.shape != ub.shape:
            raise ValueError("lb and ub must be one-dimensional tensors with equal shape")
        if offspring_pool_size is None:
            offspring_pool_size = pop_size * 3
        if exact_batch_size is None:
            exact_batch_size = max(1, pop_size // 2)
        if offspring_pool_size < exact_batch_size or offspring_pool_size % 2 != 0:
            raise ValueError("offspring_pool_size must be even and at least exact_batch_size")
        if initial_evaluation_size is None:
            initial_evaluation_size = pop_size
        if initial_evaluation_size < pop_size:
            raise ValueError("initial_evaluation_size must be at least pop_size")
        if max_true_evaluations is not None and initial_evaluation_size > max_true_evaluations:
            raise ValueError("initial_evaluation_size cannot exceed max_true_evaluations")
        if selection_mode not in {"nsga2", "nsga3", "adaptive_nsga3"}:
            raise ValueError("selection_mode must be 'nsga2', 'nsga3' or 'adaptive_nsga3'")

        device = torch.get_default_device() if device is None else device
        self.pop_size = int(pop_size)
        self.n_objs = int(n_objs)
        self.dim = int(lb.numel())
        self.offspring_pool_size = int(offspring_pool_size)
        self.exact_batch_size = int(exact_batch_size)
        self.initial_evaluation_size = int(initial_evaluation_size)
        self.max_true_evaluations = max_true_evaluations
        self.use_surrogate = bool(use_surrogate)
        self.selection_mode = selection_mode
        self.allow_formula_innovation = bool(allow_formula_innovation)
        # v45 严格消融边界开关：
        # - use_coordinated_portfolio: 仅在 adaptive_coordination=True 时启用（w/o-Coordinator 关闭）
        # - use_episodic_memory: 仅在 use_online_rag=True 时启用（w/o-Memory 关闭）
        self.use_coordinated_portfolio = bool(use_coordinated_portfolio)
        self.use_episodic_memory = bool(use_episodic_memory)
        self.adaptive_batch_size = bool(adaptive_batch_size)
        self.adaptive_subbatch_updates = 0
        self.effective_batch_sizes: list[int] = []

        self.lb = lb.to(device=device)
        self.ub = ub.to(device=device)
        self.initial_sampling = str(initial_sampling)
        self.initial_seed = None if initial_seed is None else int(initial_seed)
        if self.initial_sampling == "lhs":
            lhs_seed = (
                self.initial_seed
                if self.initial_seed is not None
                else int(torch.randint(0, 2**31 - 1, (), device="cpu").item())
            )
            self._initial_lhs_population: torch.Tensor | None = generate_lhs_tensor(
                self.initial_evaluation_size,
                self.lb,
                self.ub,
                lhs_seed,
                device=device,
                dtype=self.lb.dtype,
            )
            self.pop = Mutable(self._initial_lhs_population[: self.pop_size].clone())
        else:
            self._initial_lhs_population = None
            population = torch.rand((self.pop_size, self.dim), device=device)
            self.pop = Mutable(self.lb + (self.ub - self.lb) * population)
        self.fit = Mutable(torch.full((self.pop_size, self.n_objs), torch.inf, device=device))
        self.rank = Mutable(torch.full((self.pop_size,), torch.inf, device=device))
        self.dis = Mutable(torch.full((self.pop_size,), -torch.inf, device=device))

        self.true_eval_count = Mutable(torch.zeros((), dtype=torch.long, device=device))
        self.step_count = Mutable(torch.zeros((), dtype=torch.long, device=device))
        self.last_rank_reliability = Mutable(torch.tensor(0.5, device=device))
        self.last_calibration_error = Mutable(torch.tensor(0.5, device=device))
        self.last_acquisition_error = Mutable(torch.tensor(0.5, device=device))
        self.last_hv_improvement = Mutable(torch.tensor(0.0, device=device))
        self.no_improvement_steps = Mutable(torch.zeros((), dtype=torch.long, device=device))
        self._best_scalar = Mutable(torch.tensor(torch.inf, device=device))

        self.mutation_probability = Mutable(torch.tensor(0.2, device=device))
        self.crossover_probability = Mutable(torch.tensor(0.9, device=device))
        self.exploration_weight = Mutable(torch.tensor(0.35, device=device))
        self.uncertainty_weight = Mutable(torch.tensor(0.5, device=device))
        self.novelty_weight = Mutable(torch.tensor(0.35, device=device))
        self.policy_state = PolicyState(
            surrogate_length_scale=surrogate_length_scale,
            training_window=4096,
        )
        self._policy_anchor = replace(self.policy_state)
        self._trial_baseline_policy: PolicyState | None = None
        self.formula_activation_attempts = 0
        self.formula_effective_activations = 0
        self.formula_real_trial_evaluations = 0
        # 参考方向驱动的父代重构诊断计数。它反映结构创新是否真正进入后代生成。
        self.population_restructure_attempts = 0
        self.population_restructure_effective = 0
        self.reference_direction_parent_calls = 0
        self.guided_offspring_evaluated = 0
        # v45 A1（留一法反事实仲裁 + 三态动态采样配额）与 B1（双层情节记忆）状态与审计计数
        self.loo_arbitration_calls = 0
        self.loo_model_rejections = 0
        self.portfolio_regime_steps = 0
        self.episodic_residual_rectifications = 0
        self.episodic_transition_offspring = 0
        self._coordination_regime: str = "balanced_synergy"
        self._portfolio_quotas: tuple[float, float, float] | None = None
        self._trend_trust_scale: float = 1.0
        self._init_funnel_r2: float = 0.0
        self._init_multiscale_ratio: float = 1.0
        self._geometry = None
        self._last_guided_mask: torch.Tensor | None = None
        self._last_formula_mask: torch.Tensor | None = None
        self._last_dirhv_ei_matrix: torch.Tensor | None = None
        self._last_dirhv_ei_ref_dirs: torch.Tensor | None = None
        self._count_formula_activation = True
        self._progress_origin: torch.Tensor | None = None
        self._progress_span: torch.Tensor | None = None
        self._progress_reference: torch.Tensor | None = None
        self._progress_hypervolume: float | None = None
        self.episodic_memory = EpisodicLandscapeMemory(enabled=self.use_episodic_memory)
        self.surrogate = KernelSurrogate(length_scale=surrogate_length_scale).to(device=device)

    def _is_true_discontinuous_front(self) -> bool:
        """严格多岛屿不连续前沿判定（MST 分量数 >= 2、主岛屿规模 >= 3 且间断度 >= 0.40）。"""

        geom = self._population_geometry()
        return bool(
            geom.n_components >= 2
            and geom.discontinuity_score >= 0.40
            and geom.component_labels is not None
            and int((torch.bincount(geom.component_labels) >= 3).sum().item()) >= 2
        )

    def _is_discontinuous_or_asymmetric_landscape(self) -> bool:
        """严格几何与尺度门控：仅识别真实多岛屿不连续前沿或强非对称多尺度目标（零误报保护 DTLZ1–6）。"""

        if self._is_nonfunnel_multiscale_landscape() or self._is_true_discontinuous_front():
            return True
        geom = self._population_geometry()
        if geom.finite.numel() > 0 and geom.finite.shape[0] >= 8 and not geom.axis_starved:
            spans = (geom.finite.amax(dim=0) - geom.finite.amin(dim=0)).clamp_min(1e-8)
            if float((spans.amax() / spans.amin()).item()) >= 5.0:
                return True
        return False

    def _is_nonfunnel_multiscale_landscape(self) -> bool:
        """基于初始无偏 LHS 景观特征稳定识别连续、非漏斗、多尺度耦合景观（杜绝后期聚集采样误切）。"""

        if self._init_multiscale_ratio >= 5.0 and self._init_funnel_r2 < 0.80:
            if int(self.initial_evaluation_size) < max(32, 2 * self.dim + 8):
                if self._is_true_discontinuous_front():
                    return False
                if (
                    self.use_surrogate
                    and self.surrogate.train_x.ndim == 2
                    and self.surrogate.train_x.shape[0] >= max(32, 2 * self.dim + 8)
                    and self.surrogate.separable_funnel_r2(self.lb, self.ub) >= 0.80
                ):
                    return False
            return True
        return False

    def init_step(self) -> None:
        """真实评估初始种群、构建代理训练集并通过留一法（LOO）完成真实可靠性校准。"""

        if self._initial_lhs_population is not None:
            initial_population = self._initial_lhs_population.to(
                device=self.pop.device,
                dtype=self.pop.dtype,
            )
        elif self.initial_evaluation_size > self.pop_size:
            extra = torch.rand(
                (self.initial_evaluation_size - self.pop_size, self.dim),
                device=self.pop.device,
            )
            initial_population = torch.cat((self.pop, self.lb + (self.ub - self.lb) * extra), dim=0)
        else:
            initial_population = self.pop

        fitness = self.evaluate(initial_population)
        self.true_eval_count = self.true_eval_count + initial_population.shape[0]
        self.pop = initial_population
        self.fit = fitness
        self._refresh_selection_state()
        if self.use_surrogate:
            self.surrogate.update(initial_population, fitness)
            # 在无偏初始 LHS 档案上一次性固化多尺度比例与可分漏斗 R²，避免后期聚集采样引起门控震荡
            geom_init = self._population_geometry()
            if geom_init.finite.numel() > 0 and geom_init.finite.shape[0] >= 8 and not geom_init.axis_starved:
                spans_init = (geom_init.finite.amax(dim=0) - geom_init.finite.amin(dim=0)).clamp_min(1e-8)
                self._init_multiscale_ratio = float((spans_init.amax() / spans_init.amin()).item())
            else:
                self._init_multiscale_ratio = 1.0
            if self.surrogate.train_x.ndim == 2 and self.surrogate.train_x.shape[0] >= max(32, 2 * self.dim + 8):
                self._init_funnel_r2 = float(self.surrogate.separable_funnel_r2(self.lb, self.ub))
            else:
                self._init_funnel_r2 = 0.0
            loo_pred = self.surrogate.loo_predict()
            if loo_pred is not None:
                loo_error = self._relative_error(loo_pred, fitness)
                self.last_calibration_error = loo_error
                self.last_acquisition_error = loo_error
                self.last_rank_reliability = self._rank_reliability(loo_pred, fitness)
            # P2 Step-0 零成本 LOO 区域代理自启（严格门控：局部窗口 >= 2*dim，且仅在非“连续非漏斗多尺度”的不连续/可分多岛屿前沿启用）
            n_train_init = int(self.surrogate.train_x.shape[0]) if self.surrogate.train_x.ndim == 2 else 0
            est_local_init = min(n_train_init, max(28, min(80, int(round(n_train_init * 0.42)))))
            if (
                self.use_coordinated_portfolio
                and self.allow_formula_innovation
                and est_local_init >= max(24, 2 * self.dim)
                and self.policy_state.surrogate_family != "local_partition_gp"
                and self._is_discontinuous_or_asymmetric_landscape()
                and not self._is_nonfunnel_multiscale_landscape()
            ):
                base_fam = self.policy_state.surrogate_family
                base_loo = loo_pred
                base_score = -1e9
                if base_loo is not None:
                    b_rel = float(self._relative_error(base_loo, fitness).item())
                    b_rank = float(self._rank_reliability(base_loo, fitness).item())
                    base_score = 0.55 * b_rank + 0.45 * (1.0 - b_rel)
                self.surrogate.configure_architecture(surrogate_family="local_partition_gp")
                loc_loo = self.surrogate.loo_predict()
                loc_score = -1e9
                if loc_loo is not None:
                    l_rel = float(self._relative_error(loc_loo, fitness).item())
                    l_rank = float(self._rank_reliability(loc_loo, fitness).item())
                    loc_score = 0.55 * l_rank + 0.45 * (1.0 - l_rel)
                if loc_score >= base_score + 0.030:
                    self.policy_state.surrogate_family = "local_partition_gp"
                    self._policy_anchor = replace(self._policy_anchor, surrogate_family="local_partition_gp")
                    loo_pred = loc_loo
                    if loo_pred is not None:
                        loo_error = self._relative_error(loo_pred, fitness)
                        self.last_calibration_error = loo_error
                        self.last_acquisition_error = loo_error
                        self.last_rank_reliability = self._rank_reliability(loo_pred, fitness)
                else:
                    self.surrogate.configure_architecture(surrogate_family=base_fam)
        self._reset_progress_reference(self.fit)
        self._update_progress_metrics(self.fit)
        # 初始化阶段不算停滞步，避免在尚无演化步时误报停滞
        self.no_improvement_steps = torch.zeros_like(self.no_improvement_steps)

    def _refresh_selection_state(self) -> None:
        if self.selection_mode in {"nsga3", "adaptive_nsga3"}:
            adaptive = self.selection_mode == "adaptive_nsga3"
            self.pop, self.fit, self.rank, self.dis = nsga3_environmental_selection(
                self.pop,
                self.fit,
                self.pop_size,
                reference_bias=float(self.policy_state.reference_bias) if adaptive else 0.0,
                selection_strategy=(
                    str(self.policy_state.selection_strategy) if adaptive else "nsga3"
                ),
                niche_penalty=float(self.policy_state.niche_penalty) if adaptive else 3.5,
            )
        else:
            self.pop, self.fit, self.rank, self.dis = nd_environmental_selection(
                self.pop,
                self.fit,
                self.pop_size,
            )

    @staticmethod
    def _capture_rng_state() -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        return (
            torch.get_rng_state().clone(),
            tuple(state.clone() for state in torch.cuda.get_rng_state_all())
            if torch.cuda.is_available()
            else None,
        )

    @staticmethod
    def _restore_rng_state(
        state: tuple[torch.Tensor, tuple[torch.Tensor, ...] | None],
    ) -> None:
        torch_state, cuda_state = state
        torch.set_rng_state(torch_state.cpu())
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([item.cpu() for item in cuda_state])

    def begin_policy_trial(self, baseline_policy: PolicyState) -> None:
        """打开一个与试运行候选并列的安全基线候选池。"""

        self._trial_baseline_policy = replace(baseline_policy)

    def end_policy_trial(self) -> None:
        """关闭试运行基线快照。"""

        self._trial_baseline_policy = None

    def promote_accepted_policy(self, blend: float = 0.45) -> None:
        """当试运行获得真实正 HV 增益时，温和推进信赖域中心以支持跨轮次累积进化。"""

        blend = max(0.0, min(0.8, float(blend)))
        if blend <= 0.0:
            return
        numeric_fields = (
            "mutation_probability",
            "crossover_probability",
            "exploration_weight",
            "uncertainty_weight",
            "novelty_weight",
            "surrogate_length_scale",
            "offspring_multiplier",
            "elite_fraction",
            "reference_bias",
            "niche_penalty",
            "ridge_noise",
            "ard_strength",
            "gp_weight",
            "trend_weight",
            "local_weight",
        )
        updates: dict[str, object] = {}
        for name in numeric_fields:
            old_val = float(getattr(self._policy_anchor, name))
            new_val = float(getattr(self.policy_state, name))
            # 保留极小锚点偏移量，确保安全影子锚点始终处于激活守护状态
            if abs(new_val - old_val) > 1e-6:
                updates[name] = old_val + blend * (new_val - old_val)
        if updates:
            self._policy_anchor = replace(self._policy_anchor, **updates)

    def _shadow_baseline_policy(self) -> PolicyState | None:
        """返回当前策略的安全影子，避免单次异常动作完全接管候选池。"""

        baseline = self._trial_baseline_policy or self._policy_anchor
        if self.policy_state.as_dict() == baseline.as_dict():
            return None
        return baseline

    def _formula_innovation_active(self) -> bool:
        """试运行期或演化进入短暂停滞后激活算子结构创新。"""

        if not self.allow_formula_innovation:
            return False

        trial_formula = (
            self._trial_baseline_policy is not None
            and bool(self.policy_state.operator_expression)
            and self.policy_state.operator_expression != self._trial_baseline_policy.operator_expression
        )
        return bool(
            self.policy_state.operator_expression
            and (
                trial_formula
                or int(self.no_improvement_steps.item()) >= self.FORMULA_MIN_STAGNATION_STEPS
            )
        )

    def _reference_guided_parent_indices(
        self,
        pool_size: int,
        *,
        trend_available: bool = False,
    ) -> torch.Tensor | None:
        """委托 v44 已验证的 ReferenceMating，并记录诊断统计。"""

        indices = super()._reference_guided_parent_indices(
            pool_size,
            trend_available=trend_available,
        )
        if indices is not None:
            guided_count = self._guided_pair_count(pool_size) * 2
            self.population_restructure_attempts += int(pool_size)
            self.population_restructure_effective += int(guided_count)
            self.reference_direction_parent_calls += 1
        return indices

    def _attach_inner_evolve_if_needed(self, result: torch.Tensor) -> torch.Tensor:
        """在候选生成统一出口处仅执行 1 次代理多代内部演化（提速 2× 且不干扰 preview_action_scores）。"""

        if (
            self.use_surrogate
            and self.use_coordinated_portfolio
            and self._count_formula_activation
            and self.surrogate.train_x.ndim == 2
            and self.surrogate.train_x.shape[0] >= 24
            and self._is_discontinuous_or_asymmetric_landscape()
        ):
            evolved_pop = self._surrogate_inner_evolve(result)
            pad = torch.zeros(evolved_pop.shape[0], dtype=torch.bool, device=result.device)
            if self._last_formula_mask is not None:
                self._last_formula_mask = torch.cat((pad, self._last_formula_mask), dim=0)
            if self._last_guided_mask is not None:
                self._last_guided_mask = torch.cat((pad, self._last_guided_mask), dim=0)
            return torch.cat((evolved_pop, result), dim=0)
        return result

    def _generate_offspring(self) -> torch.Tensor:
        """生成当前策略后代，并与安全基线后代通过多目标代理配对择优。"""

        baseline_policy = self._shadow_baseline_policy()
        if baseline_policy is None:
            self._last_formula_mask = None
            result = self._generate_offspring_impl()
            return self._attach_inner_evolve_if_needed(result)

        paired_rng = self._capture_rng_state()
        current_policy = replace(self.policy_state)
        self.policy_state = replace(baseline_policy)
        self._sync_policy_state()
        after_baseline_rng = paired_rng
        baseline_formula_mask: torch.Tensor | None = None
        candidate_formula_mask: torch.Tensor | None = None
        try:
            baseline_offspring = self._generate_offspring_impl()
            baseline_formula_mask = self._last_formula_mask
            after_baseline_rng = self._capture_rng_state()
            self._restore_rng_state(paired_rng)
            self.policy_state = current_policy
            self._sync_policy_state()
            candidate_offspring = self._generate_offspring_impl()
            candidate_formula_mask = self._last_formula_mask
        finally:
            self.policy_state = current_policy
            self._sync_policy_state()
            self._restore_rng_state(after_baseline_rng)
        selected, selected_formula_mask = self._select_trial_portfolio(
            candidate_offspring,
            baseline_offspring,
            candidate_formula_mask,
            baseline_formula_mask,
            return_mask=True,
        )
        self._last_formula_mask = selected_formula_mask
        return self._attach_inner_evolve_if_needed(selected)

    def _decomposition_portfolio_scores(
        self,
        predictions: torch.Tensor,
        uncertainties: torch.Tensor,
    ) -> torch.Tensor:
        """使用参考方向切比雪夫分解代替等权均值评价候选池，避免凹前沿角点偏置。"""

        finite_fit = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite_fit.numel() > 0:
            joint = torch.cat((finite_fit.to(predictions.dtype), predictions), dim=0)
            ideal = joint.amin(dim=0)
            fronts = _pareto_fronts(finite_fit)
            scale = _front_normalization_scale((finite_fit - ideal).clamp_min(0.0), fronts, self.pop_size)
        else:
            ideal = predictions.amin(dim=0)
            scale = (predictions.amax(dim=0) - ideal).clamp_min(1e-8)

        norm_pred = (predictions - ideal) / scale.to(predictions.dtype).clamp_min(1e-8)
        ref = _das_dennis_reference_vectors(
            int(predictions.shape[1]),
            max(self.pop_size, 16),
            predictions.device,
            predictions.dtype,
        )
        if self.selection_mode == "adaptive_nsga3" and finite_fit.numel() > 0:
            fronts = _pareto_fronts(finite_fit)
            f0_norm = ((finite_fit[fronts[0]] - ideal) / scale).clamp_min(0.0)
            ref = _adapt_reference_manifold(
                ref,
                f0_norm.to(predictions.dtype),
                reference_bias=float(self.policy_state.reference_bias),
                selection_strategy=str(self.policy_state.selection_strategy),
            )
        # Augmented Tchebycheff: 对每个候选取其最擅长参考方向上的切比雪夫分数
        weighted = norm_pred[:, None, :] / (ref[None, :, :] + 0.02)
        asf = weighted.amax(dim=2) + 0.05 * weighted.mean(dim=2)
        best_asf = asf.amin(dim=1)
        return best_asf - float(self.uncertainty_weight.item()) * 0.30 * uncertainties

    def _select_trial_portfolio(
        self,
        candidate_offspring: torch.Tensor,
        baseline_offspring: torch.Tensor,
        candidate_formula_mask: torch.Tensor | None = None,
        baseline_formula_mask: torch.Tensor | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """用多目标分解代理得分在候选策略和安全策略之间配对择优，并保底保留公式试运行样本。"""

        force_formula = (
            self._trial_baseline_policy is not None
            and candidate_formula_mask is not None
            and bool(candidate_formula_mask.any())
        )
        if not self.use_surrogate or self.surrogate.train_x.numel() == 0:
            if force_formula and candidate_offspring.shape == baseline_offspring.shape:
                selected = baseline_offspring.clone()
                selected_mask = (
                    baseline_formula_mask.clone()
                    if baseline_formula_mask is not None
                    else torch.zeros(baseline_offspring.shape[0], dtype=torch.bool, device=baseline_offspring.device)
                )
                f_idx = torch.nonzero(candidate_formula_mask, as_tuple=False).flatten()
                keep_n = min(int(f_idx.numel()), max(1, baseline_offspring.shape[0] // 4))
                chosen_f = f_idx[:keep_n]
                selected[chosen_f] = candidate_offspring[chosen_f]
                selected_mask[chosen_f] = True
                return (selected, selected_mask) if return_mask else selected
            return (
                (baseline_offspring, baseline_formula_mask)
                if return_mask
                else baseline_offspring
            )

        candidate_prediction, candidate_uncertainty = self.surrogate.predict(candidate_offspring)
        baseline_prediction, baseline_uncertainty = self.surrogate.predict(baseline_offspring)
        combined_pred = torch.cat((candidate_prediction, baseline_prediction), dim=0)
        combined_unc = torch.cat((candidate_uncertainty, baseline_uncertainty), dim=0)
        combined_scores = self._decomposition_portfolio_scores(combined_pred, combined_unc)
        n_cand = int(candidate_prediction.shape[0])
        candidate_score = combined_scores[:n_cand]
        baseline_score = combined_scores[n_cand:]

        if candidate_score.shape[0] != baseline_score.shape[0]:
            portfolio_size = max(candidate_score.shape[0], baseline_score.shape[0])
            axis_starved = self._is_objective_axis_starved()
            base_ratio = 0.55 if axis_starved else 0.40
            baseline_count = min(
                baseline_score.shape[0],
                max(1, int(round(portfolio_size * base_ratio))),
            )
            candidate_count = min(
                candidate_score.shape[0],
                max(1, portfolio_size - baseline_count),
            )
            selected_candidate = torch.topk(
                candidate_score,
                k=candidate_count,
                largest=False,
            ).indices
            if force_formula and candidate_formula_mask is not None:
                if not bool(candidate_formula_mask[selected_candidate].any()):
                    f_idx = torch.nonzero(candidate_formula_mask, as_tuple=False).flatten()
                    best_f = f_idx[torch.argmin(candidate_score[f_idx])]
                    selected_candidate = selected_candidate.clone()
                    selected_candidate[-1] = best_f
            if axis_starved and baseline_score.shape[0] > baseline_count:
                exploit_base = max(1, baseline_count // 2)
                top_base = torch.topk(baseline_score, k=exploit_base, largest=False).indices
                rem_mask = torch.ones(
                    baseline_score.shape[0], dtype=torch.bool, device=baseline_score.device
                )
                rem_mask[top_base] = False
                rem_idx = torch.nonzero(rem_mask, as_tuple=False).flatten()
                stride = max(1, int(rem_idx.numel()) // max(1, baseline_count - exploit_base))
                div_base = rem_idx[::stride][: baseline_count - exploit_base]
                selected_baseline = torch.cat((top_base, div_base), dim=0)
            else:
                selected_baseline = torch.topk(
                    baseline_score,
                    k=baseline_count,
                    largest=False,
                ).indices
            selected = torch.cat(
                (
                    candidate_offspring[selected_candidate],
                    baseline_offspring[selected_baseline],
                ),
                dim=0,
            )
            selected_mask = None
            if candidate_formula_mask is not None or baseline_formula_mask is not None:
                candidate_mask = (
                    candidate_formula_mask[selected_candidate]
                    if candidate_formula_mask is not None
                    else torch.zeros(selected_candidate.shape[0], dtype=torch.bool, device=selected.device)
                )
                baseline_mask = (
                    baseline_formula_mask[selected_baseline]
                    if baseline_formula_mask is not None
                    else torch.zeros(selected_baseline.shape[0], dtype=torch.bool, device=selected.device)
                )
                selected_mask = torch.cat((candidate_mask, baseline_mask), dim=0)
            return (selected, selected_mask) if return_mask else selected

        candidate_is_better = candidate_score <= baseline_score + 0.015
        better_indices = torch.nonzero(candidate_is_better, as_tuple=False).flatten()
        max_candidate_count = max(1, int(math.floor(candidate_score.shape[0] * 0.60)))
        if better_indices.numel() > max_candidate_count:
            advantage = baseline_score[better_indices] - candidate_score[better_indices]
            keep = torch.topk(
                advantage,
                k=max_candidate_count,
                largest=True,
            ).indices
            limited_selection = torch.zeros_like(candidate_is_better)
            limited_selection[better_indices[keep]] = True
            candidate_is_better = limited_selection

        if force_formula and candidate_formula_mask is not None:
            chosen_formula = candidate_is_better & candidate_formula_mask
            if not bool(chosen_formula.any()):
                f_idx = torch.nonzero(candidate_formula_mask, as_tuple=False).flatten()
                best_f = f_idx[torch.argmax(baseline_score[f_idx] - candidate_score[f_idx])]
                if int(candidate_is_better.sum().item()) >= max_candidate_count:
                    active_idx = torch.nonzero(candidate_is_better, as_tuple=False).flatten()
                    worst_active = active_idx[
                        torch.argmin(baseline_score[active_idx] - candidate_score[active_idx])
                    ]
                    candidate_is_better = candidate_is_better.clone()
                    candidate_is_better[worst_active] = False
                else:
                    candidate_is_better = candidate_is_better.clone()
                candidate_is_better[best_f] = True

        selected = torch.where(candidate_is_better[:, None], candidate_offspring, baseline_offspring)
        selected_mask = None
        if candidate_formula_mask is not None or baseline_formula_mask is not None:
            candidate_mask = (
                candidate_formula_mask
                if candidate_formula_mask is not None
                else torch.zeros_like(candidate_is_better)
            )
            baseline_mask = (
                baseline_formula_mask
                if baseline_formula_mask is not None
                else torch.zeros_like(candidate_is_better)
            )
            selected_mask = torch.where(candidate_is_better, candidate_mask, baseline_mask)
        return (selected, selected_mask) if return_mask else selected

    @torch.no_grad()
    def _surrogate_inner_evolve(self, gen1_offspring: torch.Tensor) -> torch.Tensor:
        """纯向量化双参考向量 RVEA-APD 代理多代内部演化（零额外真实评估）。"""

        device = self.pop.device
        dtype = self.pop.dtype
        n_in = min(int(self.pop_size), 50, max(2, int(self.pop.shape[0])))
        w_inner = 8

        finite_fit = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite_fit.numel() > 0:
            fronts = _pareto_fronts(finite_fit)
            ideal = finite_fit.amin(dim=0).to(device=device, dtype=dtype)
            scale = _front_normalization_scale(
                (finite_fit.to(device=device, dtype=dtype) - ideal).clamp_min(0.0),
                fronts,
                self.pop_size,
            ).clamp_min(1e-8)
            f0_norm = ((finite_fit[fronts[0]].to(device=device, dtype=dtype) - ideal) / scale).clamp_min(0.0)
        else:
            ideal = torch.zeros(self.n_objs, device=device, dtype=dtype)
            scale = torch.ones(self.n_objs, device=device, dtype=dtype)
            f0_norm = torch.empty((0, self.n_objs), device=device, dtype=dtype)

        # 检测退化流形（如 DTLZ5/6 嵌入式低维流形），避免固定满维射线与宽跳变将其拉离流形
        is_degenerate = False
        if (
            f0_norm.shape[0] >= max(12, self.n_objs * 3)
            and self.n_objs >= 3
            and not self._is_objective_axis_starved()
        ):
            f0_pos = f0_norm.clamp_min(1e-6)
            f0_dirs = f0_pos / f0_pos.sum(dim=1, keepdim=True).clamp_min(1e-8)
            centered = (f0_dirs - f0_dirs.mean(dim=0, keepdim=True)).to(torch.float64)
            svals = torch.linalg.svdvals(centered)
            if svals.numel() >= self.n_objs - 1 and float(svals[0].item()) > 1e-6:
                tail_ratio = float((svals[self.n_objs - 2] / svals[0]).item())
                is_degenerate = tail_ratio < 0.16

        # 连续多尺度非漏斗前沿：启动纯 PyTorch 向量化 MOEA/D-DirHV-EI 协同内层演化（逐目标 EB Kriging + 闭式 DirHV-EI）
        if self.enable_directional_inner and not is_degenerate and self._is_nonfunnel_multiscale_landscape() and self.surrogate.train_x.shape[0] >= 24:
            return self._surrogate_inner_evolve_dirhv(gen1_offspring)

        # 双参考向量集：退化流形 100% 聚焦自适应射线；真不连续前沿采用 60% 固定 + 40% 自适应
        ref_fixed = _das_dennis_reference_vectors(
            self.n_objs,
            max(24, self.pop_size),
            device,
            dtype,
        )
        if self.selection_mode == "adaptive_nsga3" and f0_norm.shape[0] >= 4:
            ref_adapt = _adapt_reference_manifold(
                ref_fixed,
                f0_norm,
                reference_bias=float(self.policy_state.reference_bias),
                selection_strategy=str(self.policy_state.selection_strategy),
            )
            if is_degenerate:
                ref_inner = ref_adapt
            else:
                half_f = max(1, int(round(int(ref_fixed.shape[0]) * 0.60)))
                half_a = max(1, int(ref_adapt.shape[0]) - half_f)
                idx_f = torch.linspace(0, int(ref_fixed.shape[0]) - 1, half_f, device=device).long()
                idx_a = torch.linspace(0, int(ref_adapt.shape[0]) - 1, half_a, device=device).long()
                ref_inner = torch.cat((ref_fixed[idx_f], ref_adapt[idx_a]), dim=0)
        else:
            ref_inner = ref_fixed

        ref_unit = ref_inner / torch.linalg.vector_norm(ref_inner, dim=1, keepdim=True).clamp_min(1e-12)
        n_refs = int(ref_unit.shape[0])
        # 预计算每个参考向量到最近邻参考向量的夹角 gamma
        cos_rr = (ref_unit @ ref_unit.transpose(0, 1)).clamp(-1.0, 1.0)
        cos_rr.fill_diagonal_(-1.0)
        ang_rr = torch.acos(cos_rr)
        gamma = ang_rr.amin(dim=1).clamp_min(1e-3)

        total_budget = max(1, int(self.max_true_evaluations or 600))
        progress = max(0.0, min(1.0, float(self.true_eval_count.item()) / float(total_budget)))
        beta_lcb = min(
            0.32,
            (0.14 + 0.22 * float(self.policy_state.uncertainty_weight)) * (1.0 - 0.45 * progress),
        )
        use_mem_rectify = self.use_episodic_memory and self.episodic_memory.residual_count >= 8
        rectify_w = 0.25 + 0.40 * float(self.last_calibration_error.item()) if use_mem_rectify else 0.0

        def eval_lcb(x_mat: torch.Tensor) -> torch.Tensor:
            mu, unc = self.surrogate.predict(x_mat)
            mu_norm = (mu - ideal) / scale
            if use_mem_rectify:
                bias_pen = self.episodic_memory.residual_bias_penalty(
                    x_mat,
                    self.lb,
                    self.ub,
                    scale,
                )
                mu_norm = mu_norm + (rectify_w * bias_pen).unsqueeze(1)
            return mu_norm - beta_lcb * unc.unsqueeze(1)

        # 退化流形保留 100% 精英聚焦；满维/不连续前沿保留 80% 精英 + 20% 历史档案最远锚点
        if is_degenerate:
            inner_pop = self.pop[:n_in].detach().clone()
        else:
            n_elite = max(2, int(round(n_in * 0.80)))
            elite_pop = self.pop[:n_elite].detach().clone()
            n_div = n_in - n_elite
            if (
                n_div >= 2
                and self.surrogate.train_x.ndim == 2
                and self.surrogate.train_x.shape[0] > self.pop.shape[0]
            ):
                arch_x = self.surrogate.train_x.detach().to(device=device, dtype=dtype)
                span_d = (self.ub - self.lb).clamp_min(1e-8)
                arch_s = arch_x / span_d
                cur_s = elite_pop / span_d
                min_d = torch.cdist(arch_s, cur_s).amin(dim=1)
                picked_div: list[int] = []
                for _ in range(min(n_div, int(arch_x.shape[0]))):
                    pick_i = int(torch.argmax(min_d).item())
                    if float(min_d[pick_i].item()) <= 1e-6:
                        break
                    picked_div.append(pick_i)
                    d_new = torch.linalg.vector_norm(arch_s - arch_s[pick_i : pick_i + 1], dim=1)
                    min_d = torch.minimum(min_d, d_new)
                    min_d[pick_i] = -1.0
                if picked_div:
                    div_pop = arch_x[torch.tensor(picked_div, device=device, dtype=torch.long)]
                    inner_pop = torch.cat((elite_pop, div_pop), dim=0)
                    if inner_pop.shape[0] < n_in:
                        pad_n = n_in - int(inner_pop.shape[0])
                        inner_pop = torch.cat((inner_pop, self.pop[n_elite : n_elite + pad_n].detach().clone()), dim=0)
                else:
                    inner_pop = self.pop[:n_in].detach().clone()
            else:
                inner_pop = self.pop[:n_in].detach().clone()
        inner_f = eval_lcb(inner_pop)
        formula_active = self._formula_innovation_active()
        pro_c = float(self.crossover_probability.item())
        pro_m = float(self.mutation_probability.item())

        for gen in range(1, w_inner + 1):
            inner_t = float(gen) / float(max(1, w_inner))
            if gen == 1:
                off = gen1_offspring
            else:
                # 偶池大小供 SBX 成对交叉
                m_cnt = int(inner_pop.shape[0])
                perm = torch.randperm(m_cnt, device=device)
                if m_cnt % 2 == 1:
                    perm = torch.cat((perm, perm[:1]), dim=0)
                parents = inner_pop[perm]
                off = simulated_binary(parents, pro_c=pro_c, dis_c=20.0)
                n_off = int(off.shape[0])
                n_wide = 0 if is_degenerate else max(0, n_off // 4)
                if n_wide >= 2:
                    off_fine = polynomial_mutation(
                        off[: n_off - n_wide], self.lb, self.ub, pro_m=pro_m, dis_m=20.0
                    )
                    off_wide = polynomial_mutation(
                        off[n_off - n_wide :], self.lb, self.ub, pro_m=max(pro_m, 1.0 / max(1.0, float(self.dim)) * 1.5), dis_m=5.0
                    )
                    off = torch.cat((off_fine, off_wide), dim=0)
                else:
                    off = polynomial_mutation(off, self.lb, self.ub, pro_m=pro_m, dis_m=20.0)
                if formula_active and gen == w_inner // 2 and off.shape[0] >= 4:
                    # 在演化中段对半数后代施加局部差分精英扰动以延续创新算子方向性
                    half_o = off.shape[0] // 2
                    r1 = torch.randint(0, m_cnt, (half_o,), device=device)
                    r2 = torch.randint(0, m_cnt, (half_o,), device=device)
                    scale_f = 0.25 + 0.30 * float(self.policy_state.formula_mix_weight)
                    diff_step = inner_pop[r1] - inner_pop[r2]
                    off_mid = off.clone()
                    off_mid[:half_o] = off[:half_o] + scale_f * diff_step
                    off = off_mid
                off = clamp(off, self.lb, self.ub)

            off_f = eval_lcb(off)
            comb_x = torch.cat((inner_pop, off), dim=0)
            comb_f = torch.cat((inner_f, off_f), dim=0)
            # 在选择后保留对应 inner_f，避免下一代重复预测父代
            n_comb = int(comb_x.shape[0])
            if n_comb <= n_in:
                inner_pop, inner_f = comb_x, comb_f
            else:
                f_min = comb_f.amin(dim=0, keepdim=True)
                f_span = (comb_f.amax(dim=0, keepdim=True) - f_min).clamp_min(1e-6)
                f_s = (comb_f - f_min) / f_span
                f_norm = torch.linalg.vector_norm(f_s, dim=1)
                f_unit = f_s / f_norm.unsqueeze(1).clamp_min(1e-12)
                cos_mat = (f_unit @ ref_unit.transpose(0, 1)).clamp(-1.0, 1.0)
                ang_mat = torch.acos(cos_mat)
                assoc = ang_mat.argmin(dim=1)
                ang_assoc = ang_mat.gather(1, assoc[:, None]).squeeze(1)
                penalty = 1.0 + float(self.n_objs) * (inner_t * inner_t) * (ang_assoc / gamma[assoc])
                apd = penalty * f_norm
                order_cpu = torch.argsort(apd).tolist()
                assoc_cpu = assoc.tolist()
                seen_cpu = [False] * n_refs
                picked_idx: list[int] = []
                picked_set: set[int] = set()
                for pos in order_cpu:
                    ref_id = assoc_cpu[pos]
                    if not seen_cpu[ref_id]:
                        seen_cpu[ref_id] = True
                        picked_idx.append(pos)
                        picked_set.add(pos)
                        if len(picked_idx) >= n_in:
                            break
                if len(picked_idx) < n_in:
                    for pos in order_cpu:
                        if pos not in picked_set:
                            picked_idx.append(pos)
                            if len(picked_idx) >= n_in:
                                break
                idx_t = torch.tensor(picked_idx, device=device, dtype=torch.long)
                inner_pop = comb_x[idx_t]
                inner_f = comb_f[idx_t]

        return inner_pop

    @torch.no_grad()
    def _surrogate_inner_evolve_dirhv(self, gen1_offspring: torch.Tensor) -> torch.Tensor:
        """连续多尺度非漏斗前沿上的纯 PyTorch 向量化 MOEA/D-DirHV-EI 内层协同演化（零额外真实评估）。"""

        device = self.pop.device
        dtype = self.pop.dtype
        w_inner = 20
        arch_x = self.surrogate.train_x.detach().to(device=device, dtype=dtype)
        arch_y = self.surrogate.train_y.detach().to(device=device, dtype=dtype)
        finite_mask = torch.isfinite(arch_y).all(dim=1)
        if int(finite_mask.sum().item()) < 8:
            return self.pop[: min(self.pop_size, int(self.pop.shape[0]))].detach().clone()
        arch_x = arch_x[finite_mask]
        arch_y = arch_y[finite_mask]

        y_min = arch_y.amin(dim=0)
        y_span = (arch_y.amax(dim=0) - y_min).clamp_min(1e-8)
        y_all_norm = (arch_y - y_min) / y_span
        nd_idx = self.surrogate._nondominated_indices(y_all_norm)
        y_nd_norm = y_all_norm[nd_idx] if nd_idx.numel() > 0 else y_all_norm

        ref_fixed = _das_dennis_reference_vectors(
            self.n_objs,
            max(24, self.pop_size),
            device,
            dtype,
        )
        n_dirs = int(ref_fixed.shape[0])
        xi_all = _compute_mtche_boxes_torch(y_nd_norm, ref_fixed, z_ideal=-0.05, z_ref=1.10)

        neighbor_k = max(5, min(n_dirs, int(math.ceil(0.1 * n_dirs))))
        dist_w = torch.cdist(ref_fixed.to(torch.float64), ref_fixed.to(torch.float64))
        neighbors = torch.topk(dist_w, k=neighbor_k, dim=1, largest=False).indices
        neighbors_np = neighbors.detach().cpu().numpy()

        # 初始种群：优先使用全档案非支配解，不足时按归一化目标收敛度（最小 L2 范数）补齐，避免极端碰撞劣解污染初始种群
        span_d = (self.ub - self.lb).clamp_min(1e-8)
        if nd_idx.numel() >= n_dirs:
            init_idx = nd_idx[:n_dirs]
            pop_x = arch_x[init_idx].clone()
        else:
            picked_init: list[int] = nd_idx.tolist()
            picked_mask = torch.zeros(int(arch_x.shape[0]), dtype=torch.bool, device=device)
            if picked_init:
                picked_mask[nd_idx] = True
            need = n_dirs - len(picked_init)
            rem_idx = torch.nonzero(~picked_mask, as_tuple=False).flatten()
            if need > 0 and rem_idx.numel() > 0:
                rem_norms = y_all_norm[rem_idx].square().sum(dim=1)
                best_rem = rem_idx[torch.argsort(rem_norms)[:need]]
                picked_init.extend(best_rem.tolist())
            pop_x = arch_x[torch.tensor(picked_init, device=device, dtype=torch.long)].clone()
            if pop_x.shape[0] < n_dirs:
                pad = n_dirs - int(pop_x.shape[0])
                rand_pad = self.lb + torch.rand((pad, self.dim), device=device, dtype=dtype) * span_d
                pop_x = torch.cat((pop_x, rand_pad), dim=0)

        use_mem_rectify = self.use_episodic_memory and self.episodic_memory.residual_count >= 8
        rectify_w = (0.15 * (0.25 + 0.40 * float(self.last_calibration_error.item()))) if use_mem_rectify else 0.0

        def eval_eb(x_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            mu_n, sd_n, _, _ = self.surrogate.predict_per_obj_eb(x_mat)
            if use_mem_rectify and rectify_w > 0.0:
                bias_pen = self.episodic_memory.residual_bias_penalty(x_mat, self.lb, self.ub, y_span)
                mu_n = mu_n + (rectify_w * bias_pen).unsqueeze(1)
            return mu_n, sd_n

        mu_p, sd_p = eval_eb(pop_x)
        pop_ei_np = _dirhv_ei_closed_form_torch(mu_p, sd_p, xi_all, pairwise=True).detach().cpu().numpy()
        pop_x_np = pop_x.detach().cpu().numpy().copy()

        formula_active = self._formula_innovation_active()
        # EvoX polynomial_mutation 内部已执行 site < pro_m / d，此处传入 PlatEMO 标准的 pro_m=1.0（即精确 1/d 每维变异率）
        nr_replace = 2

        for gen in range(1, w_inner + 1):
            pop_x = torch.as_tensor(pop_x_np, device=device, dtype=dtype)
            if gen == 1 and gen1_offspring.ndim == 2 and gen1_offspring.shape[0] > 0:
                # 第 1 代融入主流程创新算子与情节记忆跃迁后代
                if gen1_offspring.shape[0] >= n_dirs:
                    off = gen1_offspring[:n_dirs].detach().clone()
                else:
                    need_o = n_dirs - int(gen1_offspring.shape[0])
                    p2_i = torch.randint(0, n_dirs, (need_o,), device=device)
                    # EvoX simulated_binary 配对前半与后半 x[:n//2] vs x[n//2:]
                    pair_p = torch.cat((pop_x[:need_o], pop_x[p2_i]), dim=0)
                    extra_o = simulated_binary(pair_p, pro_c=1.0, dis_c=20.0)[:need_o]
                    extra_o = polynomial_mutation(extra_o, self.lb, self.ub, pro_m=1.0, dis_m=20.0)
                    off = torch.cat((gen1_offspring.detach().clone(), extra_o), dim=0)
                off = clamp(off, self.lb, self.ub)
            else:
                # MOEA/D 标准配对：parent1 固定为各方向自身当前最优解 pop_x[k]，parent2 以 0.9 概率取邻域
                use_nb = torch.rand(n_dirs, device=device) < 0.90
                nb_pos2 = torch.randint(0, neighbor_k, (n_dirs,), device=device)
                nb_i2 = neighbors.gather(1, nb_pos2[:, None]).squeeze(1)
                gl_i2 = torch.randint(0, n_dirs, (n_dirs,), device=device)
                idx2 = torch.where(use_nb, nb_i2, gl_i2)
                # EvoX simulated_binary 配对前半与后半 x[:n//2] vs x[n//2:]
                pair_parents = torch.cat((pop_x, pop_x[idx2]), dim=0)
                off = simulated_binary(pair_parents, pro_c=1.0, dis_c=20.0)[:n_dirs]
                n_wide = max(0, n_dirs // 10)
                if n_wide >= 2:
                    off_fine = polynomial_mutation(
                        off[: n_dirs - n_wide], self.lb, self.ub, pro_m=1.0, dis_m=20.0
                    )
                    off_wide = polynomial_mutation(
                        off[n_dirs - n_wide :], self.lb, self.ub, pro_m=1.5, dis_m=10.0
                    )
                    off = torch.cat((off_fine, off_wide), dim=0)
                else:
                    off = polynomial_mutation(off, self.lb, self.ub, pro_m=1.0, dis_m=20.0)
                if formula_active and gen == w_inner // 2 and n_dirs >= 4:
                    half_o = n_dirs // 2
                    r1 = torch.randint(0, n_dirs, (half_o,), device=device)
                    r2 = torch.randint(0, n_dirs, (half_o,), device=device)
                    scale_f = 0.25 + 0.30 * float(self.policy_state.formula_mix_weight)
                    off_mid = off.clone()
                    off_mid[:half_o] = off[:half_o] + scale_f * (pop_x[r1] - pop_x[r2])
                    off = off_mid
                off = clamp(off, self.lb, self.ub)

            mu_o, sd_o = eval_eb(off)
            ei_o_np = _dirhv_ei_closed_form_torch(mu_o, sd_o, xi_all, pairwise=False).detach().cpu().numpy()
            off_np = off.detach().cpu().numpy()
            n_off = int(off_np.shape[0])
            for k in range(n_off):
                nb = neighbors_np[k % n_dirs]
                ei_nb = ei_o_np[k, nb]
                diff = ei_nb - pop_ei_np[nb]
                imp_mask = diff > 0.0
                if np.any(imp_mask):
                    imp_pos = np.flatnonzero(imp_mask)
                    if imp_pos.size > nr_replace:
                        imp_pos = imp_pos[np.argsort(-diff[imp_pos])[:nr_replace]]
                    targets = nb[imp_pos]
                    pop_x_np[targets] = off_np[k]
                    pop_ei_np[targets] = ei_nb[imp_pos]

        pop_x = torch.as_tensor(pop_x_np, device=device, dtype=dtype)
        # 追加围绕最终 MOEA/D 前沿种群的一轮局部探索候选
        p2_e = torch.randint(0, n_dirs, (n_dirs,), device=device)
        pair_e = torch.cat((pop_x, pop_x[p2_e]), dim=0)
        extra_cand = simulated_binary(pair_e, pro_c=1.0, dis_c=20.0)[:n_dirs]
        extra_cand = polynomial_mutation(extra_cand, self.lb, self.ub, pro_m=1.0, dis_m=20.0)
        extra_cand = clamp(extra_cand, self.lb, self.ub)
        return torch.cat((pop_x, extra_cand), dim=0)

    def _generate_offspring_impl(self) -> torch.Tensor:
        """生成廉价候选池，并为演化算子公式注入逐行非支配前沿引导（pbest）与切向差分向量。"""

        pool_size = max(
            self.exact_batch_size,
            int(round(self.offspring_pool_size * self.policy_state.offspring_multiplier)),
        )
        if pool_size % 2:
            pool_size += 1
        self._last_guided_mask = None
        parent_index = None
        trend = None
        if self.selection_mode == "adaptive_nsga3" and int(self.step_count.item()) > 0:
            trend = (
                self.surrogate.convergence_target(self.lb, self.ub)
                if self.use_surrogate
                else None
            )
            parent_index = self._reference_guided_parent_indices(
                pool_size,
                trend_available=(trend is not None),
            )
        if parent_index is None:
            parent_index = tournament_selection_multifit(
                pool_size,
                [-self.dis, self.rank],
            )
            parents = self.pop[parent_index]
        else:
            parents = self.pop[parent_index]
            pairs = self._guided_pair_count(pool_size)
            guided = (torch.arange(pool_size, device=parents.device) % (pool_size // 2)) < pairs
            self._last_guided_mask = guided
            if trend is not None:
                target, movable = trend
                step = (0.35 + 0.35 * float(self.policy_state.reference_bias)) * float(
                    self._trend_trust_scale
                )
                shifted = torch.lerp(parents, target.expand_as(parents), step)
                parents = torch.where(
                    guided[:, None] & movable[None, :],
                    shifted,
                    parents,
                )
        baseline_offspring = simulated_binary(
            parents,
            pro_c=float(self.crossover_probability.item()),
            dis_c=20.0,
        )
        baseline_offspring = polynomial_mutation(
            baseline_offspring,
            self.lb,
            self.ub,
            pro_m=float(self.mutation_probability.item()),
            dis_m=20.0,
        )
        baseline_offspring = clamp(baseline_offspring, self.lb, self.ub)

        # B1 双层情节记忆：在非 guided 槽位注入基于历史 Pareto 突破跃迁向量 Δx 的互补子代
        if (
            self.use_episodic_memory
            and self.episodic_memory.transition_count >= 4
            and pool_size >= 6
        ):
            if self._last_guided_mask is not None:
                avail_slots = torch.nonzero(~self._last_guided_mask, as_tuple=False).flatten()
            else:
                avail_slots = torch.arange(pool_size, device=parents.device)
            trans_cap = max(2, min(pool_size // 4, int(round(0.22 * pool_size))))
            trans_n = min(trans_cap, int(avail_slots.numel()))
            if trans_n >= 2:
                chosen_slots = avail_slots[:trans_n]
                trans_children, generated = self.episodic_memory.sample_transition_offspring(
                    parents[chosen_slots],
                    self.lb,
                    self.ub,
                    max_count=trans_n,
                )
                if generated > 0:
                    baseline_offspring = baseline_offspring.clone()
                    baseline_offspring[chosen_slots[:generated]] = trans_children
                    if self._count_formula_activation:
                        self.episodic_transition_offspring += int(generated)

        if self._formula_innovation_active():
            pop_n = int(self.pop.shape[0])
            elite_count = max(1, min(pop_n, int(round(pop_n * self.policy_state.elite_fraction))))
            elite_pool = self.pop[:elite_count]
            # MOEA/D 邻域配对：为每个父代从决策空间最近的 k 个非支配个体中采样局部 pbest，
            # 避免在不连续前沿（DTLZ7）或凹球面前沿（DTLZ2/4/5）上跨象限插值落入劣解谷底！
            if elite_count >= 3:
                neighbor_k = min(elite_count, max(2, elite_count // 3))
                p_to_e = torch.cdist(parents, elite_pool)
                nearest_elites = torch.topk(p_to_e, k=neighbor_k, dim=1, largest=False).indices
                local_choice = torch.randint(0, neighbor_k, (pool_size, 1), device=parents.device)
                pbest_idx = nearest_elites.gather(1, local_choice).squeeze(1)
            else:
                pbest_idx = torch.randint(0, elite_count, (pool_size,), device=parents.device)
            pbest = elite_pool[pbest_idx]
            centroid = elite_pool.mean(dim=0, keepdim=True).expand_as(parents)

            if pop_n >= 4:
                nb_pop_k = min(pop_n, max(3, pop_n // 3))
                p_to_pop = torch.cdist(parents, self.pop)
                nb_idx = torch.topk(p_to_pop, k=nb_pop_k, dim=1, largest=False).indices
                c1 = torch.randint(0, nb_pop_k, (pool_size, 1), device=parents.device)
                c2 = torch.randint(0, nb_pop_k, (pool_size, 1), device=parents.device)
                r1 = nb_idx.gather(1, c1).squeeze(1)
                r2 = nb_idx.gather(1, c2).squeeze(1)
            else:
                r1 = torch.randint(0, pop_n, (pool_size,), device=parents.device)
                r2 = torch.randint(0, pop_n, (pool_size,), device=parents.device)
            rand_diff = self.pop[r1] - self.pop[r2]

            diagnostics = self.diagnostics_snapshot()
            noise = torch.rand_like(parents)
            gaussian = torch.randn_like(parents)
            cauchy = torch.tan(torch.pi * (noise - 0.5)).clamp(-4.0, 4.0)
            levy = (gaussian / gaussian.abs().clamp_min(1e-2).pow(1.0 / 1.5)).clamp(-4.0, 4.0)
            rem_budget = max(0, (self.max_true_evaluations or 0) - int(self.true_eval_count.item()))
            total_budget = max(1, int(self.max_true_evaluations or max(1, rem_budget)))

            variables = {
                "parent": parents,
                "elite": pbest,
                "best": pbest,
                "pbest": pbest,
                "diff": pbest - parents,
                "pbest_diff": pbest - parents,
                "rand_diff": rand_diff,
                "centroid": centroid,
                "opposition": self.lb.unsqueeze(0) + self.ub.unsqueeze(0) - parents,
                "lb": self.lb.unsqueeze(0).expand_as(parents),
                "ub": self.ub.unsqueeze(0).expand_as(parents),
                "span": (self.ub - self.lb).unsqueeze(0).expand_as(parents),
                "rand": noise,
                "randn": gaussian,
                "cauchy": cauchy,
                "levy": levy,
                "scale": torch.as_tensor(self.policy_state.mutation_probability, device=parents.device),
                "stagnation": (self.no_improvement_steps.float() / 10.0).clamp(0.0, 1.0),
                "step": self.step_count.float(),
                "coverage_deficit": diagnostics.coverage_deficit,
                "diversity_deficit": diagnostics.diversity_deficit,
                "population_spread": 1.0 - diagnostics.diversity_deficit,
                "front_pressure": diagnostics.coverage_deficit,
                "rank_reliability": self.last_rank_reliability,
                "calibration_error": self.last_calibration_error,
                "acquisition_error": self.last_acquisition_error,
                "hv_improvement": self.last_hv_improvement,
                "remaining_budget": torch.as_tensor(rem_budget, device=parents.device, dtype=parents.dtype),
                "budget_ratio": torch.as_tensor(
                    float(rem_budget) / float(total_budget),
                    device=parents.device,
                    dtype=parents.dtype,
                ),
                "uncertainty": self.last_acquisition_error,
                "predicted_improvement": self.last_hv_improvement,
                "predicted_value": self.last_hv_improvement,
                "surrogate_gain": self.last_hv_improvement,
                "rank_error": 1.0 - self.last_rank_reliability,
                "elite_direction": pbest - parents,
                "mutation_scale": torch.as_tensor(
                    self.policy_state.mutation_probability,
                    device=parents.device,
                ),
                "noise": gaussian,
                "gaussian": gaussian,
                "uniform": noise,
                "population_mean": centroid,
                "parent_diff": pbest - parents,
                "exploration_weight": torch.as_tensor(
                    self.policy_state.exploration_weight,
                    device=parents.device,
                ),
                "novelty_weight": self.novelty_weight,
                "uncertainty_weight": torch.as_tensor(
                    self.policy_state.uncertainty_weight,
                    device=parents.device,
                ),
                "reference_bias": torch.as_tensor(
                    self.policy_state.reference_bias,
                    device=parents.device,
                ),
                "mutation_probability": self.mutation_probability,
                "crossover_probability": self.crossover_probability,
                "length_scale": torch.as_tensor(
                    self.policy_state.surrogate_length_scale,
                    device=parents.device,
                ),
                "elite_fraction": torch.as_tensor(
                    self.policy_state.elite_fraction,
                    device=parents.device,
                ),
                "offspring_multiplier": torch.as_tensor(
                    self.policy_state.offspring_multiplier,
                    device=parents.device,
                ),
                "training_window": torch.as_tensor(
                    self.policy_state.training_window,
                    device=parents.device,
                ),
            }
            formula_output = evaluate_operator_expression(self.policy_state.operator_expression, variables)
            try:
                formula_output = torch.broadcast_to(formula_output, parents.shape)
            except RuntimeError as exc:
                raise ValueError(
                    "operator expression output must be broadcastable to the offspring pool shape"
                ) from exc
            formula_offspring = clamp(formula_output, self.lb, self.ub)
            # v44 已验证的维度缩放二项式交叉（dual_synthesis）
            mix_w = float(self.policy_state.formula_mix_weight)
            dim_scale = min(1.0, math.sqrt(10.0 / float(max(1, self.dim))))
            cr_prob = max(
                2.0 / float(max(1, self.dim)),
                min(0.75, (0.28 + 0.8 * mix_w) * dim_scale),
            )
            coord_mask = (torch.rand_like(parents) <= cr_prob).to(parents.dtype)
            j_rand = torch.randint(
                0,
                max(1, self.dim),
                (parents.shape[0], 1),
                device=parents.device,
            )
            coord_mask.scatter_(1, j_rand, 1.0)
            step_blend = min(0.85, 0.42 + 0.7 * mix_w)
            mixed_offspring = clamp(
                baseline_offspring + coord_mask * step_blend * (formula_offspring - baseline_offspring),
                self.lb,
                self.ub,
            )
            if self._count_formula_activation:
                self.formula_activation_attempts += int(mixed_offspring.shape[0])
            screened_offspring, formula_mask = self._screen_formula_offspring(
                baseline_offspring,
                mixed_offspring,
            )
            self._last_formula_mask = formula_mask
            result = screened_offspring
        else:
            self._last_formula_mask = None
            result = baseline_offspring
        return result

    def _screen_formula_offspring(
        self,
        baseline_offspring: torch.Tensor,
        mixed_offspring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """用多目标分解代理分数预筛选公式后代，避免等权均值误杀凹前沿创新解。"""

        if not self.use_surrogate or self.surrogate.train_x.numel() == 0:
            formula_mask = torch.ones(
                mixed_offspring.shape[0], dtype=torch.bool, device=mixed_offspring.device
            )
            if self._count_formula_activation:
                self.formula_effective_activations += int(formula_mask.sum().item())
            return mixed_offspring, formula_mask

        baseline_prediction, baseline_uncertainty = self.surrogate.predict(baseline_offspring)
        mixed_prediction, mixed_uncertainty = self.surrogate.predict(mixed_offspring)
        combined_pred = torch.cat((baseline_prediction, mixed_prediction), dim=0)
        combined_unc = torch.cat((baseline_uncertainty, mixed_uncertainty), dim=0)
        scores = self._decomposition_portfolio_scores(combined_pred, combined_unc)
        half = int(baseline_prediction.shape[0])
        baseline_score = scores[:half]
        mixed_score = scores[half:]

        accept_formula = mixed_score + self.FORMULA_ADVANTAGE_MARGIN <= baseline_score
        minimum_count = max(
            1,
            int(math.ceil(float(accept_formula.numel()) * self.FORMULA_MIN_ACCEPT_FRACTION)),
        )
        if int(accept_formula.sum().item()) < minimum_count:
            advantage = baseline_score - mixed_score
            fallback_count = min(minimum_count, int(accept_formula.numel()))
            fallback_index = torch.topk(advantage, k=fallback_count, largest=True).indices
            accept_formula = torch.zeros_like(accept_formula)
            accept_formula[fallback_index] = True
        if self._count_formula_activation:
            self.formula_effective_activations += int(accept_formula.sum().item())
        return torch.where(accept_formula[:, None], mixed_offspring, baseline_offspring), accept_formula

    def _compute_decomposition_acquisition(
        self,
        candidates: torch.Tensor,
        prediction: torch.Tensor,
        uncertainty: torch.Tensor,
        disagreement: torch.Tensor,
        policy: PolicyState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算基于参考流形分解、Maximin 前沿推进与代理采集公式的多目标采集得分。"""

        finite_fit = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite_fit.numel() > 0:
            fronts = _pareto_fronts(finite_fit)
            f0 = finite_fit[fronts[0]].to(dtype=prediction.dtype)
            ideal = torch.minimum(finite_fit.amin(dim=0).to(prediction.dtype), prediction.amin(dim=0))
            scale = _front_normalization_scale(
                (finite_fit.to(prediction.dtype) - ideal).clamp_min(0.0),
                fronts,
                self.pop_size,
            )
            f0_norm = ((f0 - ideal) / scale).clamp_min(0.0)
        else:
            ideal = prediction.amin(dim=0)
            scale = (prediction.amax(dim=0) - ideal).clamp_min(1e-8)
            f0_norm = torch.empty((0, self.n_objs), device=prediction.device, dtype=prediction.dtype)

        rem_budget = max(0, (self.max_true_evaluations or 0) - int(self.true_eval_count.item()))
        total_budget = max(1, int(self.max_true_evaluations or max(1, rem_budget)))
        budget_ratio = float(rem_budget) / float(total_budget)
        stage_explore = 0.45 + 0.55 * budget_ratio

        norm_pred = (prediction - ideal) / scale.clamp_min(1e-8)
        # B1 双层情节记忆：对代理反复低估（假极小陷阱）的局部区域施加核化乐观偏置纠偏
        if self.use_episodic_memory and self.episodic_memory.residual_count >= 8:
            bias_pen = self.episodic_memory.residual_bias_penalty(
                candidates,
                self.lb,
                self.ub,
                scale.clamp_min(1e-8),
            )
            rectify_w = 0.25 + 0.40 * float(self.last_calibration_error.item())
            norm_pred = norm_pred + (rectify_w * bias_pen).unsqueeze(1)
            if self._count_formula_activation:
                self.episodic_residual_rectifications += 1
        exploration_scale = max(0.25, min(2.0, float(policy.exploration_weight) / 0.35)) * stage_explore
        unc_w = float(policy.uncertainty_weight)
        nov_w = float(policy.novelty_weight)
        lcb_shift = min(0.24, 0.12 * exploration_scale * unc_w)
        norm_lcb = norm_pred - lcb_shift * uncertainty.unsqueeze(1)

        base_ref = _das_dennis_reference_vectors(
            self.n_objs,
            max(self.pop_size, self.exact_batch_size * 2),
            prediction.device,
            prediction.dtype,
        )
        if self.selection_mode == "adaptive_nsga3" and f0_norm.shape[0] >= 3:
            ref = _adapt_reference_manifold(
                base_ref,
                f0_norm,
                reference_bias=float(policy.reference_bias),
                selection_strategy=str(policy.selection_strategy),
            )
        else:
            ref = base_ref

        ref_unit = ref / torch.linalg.vector_norm(ref, dim=1, keepdim=True).clamp_min(1e-12)
        d1 = norm_lcb @ ref_unit.transpose(0, 1)
        perp = torch.linalg.vector_norm(
            norm_lcb.clamp_min(0.0)[:, None, :] - d1.clamp_min(0.0)[:, :, None] * ref_unit[None, :, :],
            dim=2,
        )
        theta = float(policy.niche_penalty) if self.selection_mode == "adaptive_nsga3" else 3.5
        pbi_mat = d1 + theta * perp
        best_ref = torch.argmin(pbi_mat, dim=1)
        pbi = pbi_mat.gather(1, best_ref[:, None]).squeeze(1)

        weighted = norm_lcb[:, None, :] / (ref[None, :, :] + 0.02)
        tch_mat = weighted.amax(dim=2) + 0.05 * weighted.mean(dim=2)
        tchebycheff = tch_mat.amin(dim=1)

        # 统计当前非支配前沿在各参考方向上的生态位稀疏度、射线相对锚点与目标角度新颖度
        if f0_norm.shape[0] > 0:
            f0_d1 = (f0_norm @ ref_unit.transpose(0, 1)).clamp_min(0.0)
            f0_perp = torch.linalg.vector_norm(
                f0_norm[:, None, :] - f0_d1[:, :, None] * ref_unit[None, :, :],
                dim=2,
            )
            f0_assoc = f0_perp.argmin(dim=1)
            archive_counts = torch.bincount(f0_assoc, minlength=int(ref.shape[0])).to(prediction.dtype)
            niche_sparsity = 1.0 / (1.0 + archive_counts[best_ref])

            # 射线相对改进率：仅在非对称/不连续前沿（如 DTLZ7、AUV）启用，避免光滑对称前沿被噪声放大
            if f0_norm.shape[0] >= 4 and self._is_discontinuous_or_asymmetric_landscape():
                f0_pbi_k = (f0_d1 + theta * f0_perp).amin(dim=0)
                f0_w = f0_norm[:, None, :] / (ref[None, :, :] + 0.02)
                f0_tch_k = (f0_w.amax(dim=2) + 0.05 * f0_w.mean(dim=2)).amin(dim=0)
                eff_pbi = (
                    (pbi - f0_pbi_k[best_ref]) / f0_pbi_k[best_ref].clamp_min(0.35)
                ).clamp(-1.5, 2.5)
                eff_tch = (
                    ((tch_mat - f0_tch_k.unsqueeze(0)) / f0_tch_k.clamp_min(0.35).unsqueeze(0)).amin(dim=1)
                ).clamp(-1.5, 2.5)
            else:
                eff_pbi = pbi
                eff_tch = tchebycheff

            # Maximin Expected Pareto Improvement: 相对所有首层解至少在一个目标上有推进的幅度
            margin = (f0_norm.unsqueeze(0) - norm_lcb.unsqueeze(1)).amax(dim=2)
            ehvi_proxy = margin.amin(dim=1).clamp(-0.5, 1.5)

            cand_unit = norm_pred.clamp_min(1e-6)
            cand_unit = cand_unit / torch.linalg.vector_norm(cand_unit, dim=1, keepdim=True).clamp_min(1e-12)
            f0_unit = f0_norm.clamp_min(1e-6)
            f0_unit = f0_unit / torch.linalg.vector_norm(f0_unit, dim=1, keepdim=True).clamp_min(1e-12)
            max_cos = (cand_unit @ f0_unit.transpose(0, 1)).clamp(-1.0, 1.0).amax(dim=1)
            angle_diversity = torch.sqrt((1.0 - max_cos.square()).clamp_min(0.0))
        else:
            eff_pbi = pbi
            eff_tch = tchebycheff
            niche_sparsity = torch.ones_like(uncertainty)
            ehvi_proxy = -norm_lcb.mean(dim=1)
            angle_diversity = torch.ones_like(uncertainty)

        # 决策空间真实采样新颖性：相对已有真实样本集的最近归一化距离
        span = (self.ub - self.lb).clamp_min(1e-8)
        if self.surrogate.train_x.numel() > 0:
            ref_points = self.surrogate.train_x[-min(256, int(self.surrogate.train_x.shape[0])) :].to(
                device=candidates.device, dtype=candidates.dtype
            )
            min_dec_dist = torch.cdist(candidates / span, ref_points / span).amin(dim=1)
        else:
            center = self.pop.mean(dim=0, keepdim=True)
            min_dec_dist = torch.linalg.vector_norm((candidates - center) / span, dim=1)
        novelty = (min_dec_dist - min_dec_dist.amin()) / (
            min_dec_dist.amax() - min_dec_dist.amin()
        ).clamp_min(1e-8)

        mode = policy.acquisition_mode
        if mode == "pbi_lcb":
            base_score = (
                eff_pbi
                - 0.38 * ehvi_proxy
                - 0.16 * exploration_scale * (nov_w * niche_sparsity + 0.35 * unc_w * disagreement)
            )
        elif mode == "ehvi_niche":
            base_score = (
                0.50 * eff_tch
                - 0.50 * ehvi_proxy
                - 0.18 * exploration_scale * (nov_w * angle_diversity + 0.35 * unc_w * disagreement)
            )
        elif mode == "lcb":
            base_score = (
                eff_tch
                - 0.30 * ehvi_proxy
                - 0.18 * exploration_scale * unc_w * (0.5 * uncertainty + 0.5 * disagreement)
            )
        elif mode == "novelty":
            base_score = (
                eff_tch
                - 0.28 * exploration_scale * nov_w * (0.45 * novelty + 0.35 * angle_diversity + 0.20 * niche_sparsity)
            )
        elif mode == "exploit":
            base_score = 0.55 * eff_tch + 0.45 * eff_pbi - 0.42 * ehvi_proxy
        else:
            base_score = (
                0.55 * eff_tch
                + 0.45 * eff_pbi
                - 0.34 * ehvi_proxy
                - 0.15 * exploration_scale * (
                    0.35 * unc_w * disagreement
                    + nov_w * (0.35 * novelty + 0.40 * niche_sparsity + 0.25 * angle_diversity)
                )
            )

        self._last_dirhv_ei_matrix = None
        self._last_dirhv_ei_ref_dirs = None
        if (
            self.enable_directional_infill
            and self.use_surrogate
            and self.use_coordinated_portfolio
            and self.surrogate.train_x.ndim == 2
            and self.surrogate.train_x.shape[0] >= 24
            and self._is_nonfunnel_multiscale_landscape()
        ):
            arch_y = self.surrogate.train_y.detach().to(device=candidates.device, dtype=prediction.dtype)
            fin_a = torch.isfinite(arch_y).all(dim=1)
            if int(fin_a.sum().item()) >= 8:
                arch_y_f = arch_y[fin_a]
                mu_n, sd_n, y_min_eb, y_span_eb = self.surrogate.predict_per_obj_eb(candidates)
                if self.use_episodic_memory and self.episodic_memory.residual_count >= 8:
                    rectify_w_eb = 0.15 * (0.25 + 0.40 * float(self.last_calibration_error.item()))
                    bias_pen_eb = self.episodic_memory.residual_bias_penalty(
                        candidates,
                        self.lb,
                        self.ub,
                        y_span_eb,
                    )
                    mu_n = mu_n + (rectify_w_eb * bias_pen_eb).unsqueeze(1)
                y_arch_norm = (arch_y_f - y_min_eb) / y_span_eb
                nd_a = self.surrogate._nondominated_indices(y_arch_norm)
                y_nd_eb = y_arch_norm[nd_a] if nd_a.numel() > 0 else y_arch_norm
                xi_eb = _compute_mtche_boxes_torch(y_nd_eb, base_ref, z_ideal=-0.05, z_ref=1.10)
                ei_mat = _dirhv_ei_closed_form_torch(mu_n, sd_n, xi_eb, pairwise=False)
                self._last_dirhv_ei_matrix = ei_mat
                self._last_dirhv_ei_ref_dirs = base_ref
                ei_max = ei_mat.amax(dim=1).to(dtype=base_score.dtype)
                ei_pos = ei_max[ei_max > 0.0]
                ei_scale = float(torch.median(ei_pos).item()) if ei_pos.numel() > 0 else 1e-6
                ei_term = -torch.log1p(ei_max / max(1e-9, ei_scale))
                e_std = ei_term.std(unbiased=False).clamp_min(1e-6)
                b_std = base_score.std(unbiased=False).clamp_min(1e-6)
                ei_aligned = (ei_term - ei_term.mean()) / e_std * b_std + base_score.mean()
                base_score = 0.25 * base_score + 0.75 * ei_aligned

        if policy.acquisition_expression:
            rem_budget = max(0, (self.max_true_evaluations or 0) - int(self.true_eval_count.item()))
            total_budget = max(1, int(self.max_true_evaluations or max(1, rem_budget)))
            diag = self.diagnostics_snapshot()
            acq_vars = {
                "tchebycheff": tchebycheff,
                "pbi": pbi,
                "pred_mean": norm_pred.mean(dim=1),
                "pred_min": norm_pred.amin(dim=1),
                "pred_max": norm_pred.amax(dim=1),
                "ehvi_proxy": ehvi_proxy,
                "uncertainty": uncertainty,
                "disagreement": disagreement,
                "novelty": novelty,
                "angle_diversity": angle_diversity,
                "niche_sparsity": niche_sparsity,
                "rank_reliability": diag.rank_reliability,
                "calibration_error": diag.calibration_error,
                "acquisition_error": diag.acquisition_error,
                "stagnation": diag.stagnation,
                "coverage_deficit": diag.coverage_deficit,
                "diversity_deficit": diag.diversity_deficit,
                "hv_improvement": diag.hv_improvement,
                "remaining_budget": float(rem_budget),
                "budget_ratio": float(rem_budget) / float(total_budget),
                "exploration_weight": float(policy.exploration_weight),
                "uncertainty_weight": unc_w,
                "novelty_weight": nov_w,
                "reference_bias": float(policy.reference_bias),
                "predicted_improvement": ehvi_proxy,
                "predicted_value": tchebycheff,
                "rank_error": 1.0 - diag.rank_reliability,
            }
            try:
                custom_raw = evaluate_acquisition_expression(policy.acquisition_expression, acq_vars)
                custom_1d = torch.broadcast_to(custom_raw, tchebycheff.shape).clone()
                c_std = custom_1d.std(unbiased=False).clamp_min(1e-6)
                b_std = base_score.std(unbiased=False).clamp_min(1e-6)
                custom_norm = (custom_1d - custom_1d.mean()) / c_std * b_std + base_score.mean()
                base_score = 0.45 * base_score + 0.55 * custom_norm
            except (ValueError, RuntimeError):
                pass

        return base_score, best_ref, norm_pred

    def _select_niche_diverse_batch(
        self,
        candidates: torch.Tensor,
        score: torch.Tensor,
        best_ref: torch.Tensor,
        norm_pred: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        """结合生态位轮转惩罚与决策/目标空间批内排斥选择多样化的真实评估批次。"""

        if count <= 0:
            return torch.empty(0, dtype=torch.long, device=candidates.device)
        n_cand = int(candidates.shape[0])
        if count >= n_cand:
            return torch.arange(n_cand, device=candidates.device, dtype=torch.long)

        span = (self.ub - self.lb).clamp_min(1e-8)
        scaled_cand = candidates / span
        dec_radius = 0.08 * math.sqrt(float(max(1, self.dim)))
        score_span = (score.quantile(0.85) - score.amin()).clamp_min(0.05)

        n_refs = int(best_ref.amax().item()) + 1 if best_ref.numel() > 0 else 1
        batch_niche_hits = torch.zeros(n_refs, device=candidates.device, dtype=score.dtype)
        chosen_mask = torch.zeros(n_cand, device=candidates.device, dtype=torch.bool)
        min_dec_dist = torch.full((n_cand,), torch.inf, device=candidates.device, dtype=score.dtype)
        min_obj_dist = torch.full((n_cand,), torch.inf, device=candidates.device, dtype=score.dtype)
        selected_list: list[int] = []

        for _ in range(count):
            niche_pen = 0.40 * score_span * batch_niche_hits[best_ref]
            dec_repulsion = 1.25 * score_span * torch.exp(-min_dec_dist / max(1e-4, dec_radius))
            obj_repulsion = 0.65 * score_span * torch.exp(-min_obj_dist / 0.08)
            effective_score = score + niche_pen + dec_repulsion + obj_repulsion
            effective_score = torch.where(
                chosen_mask,
                torch.full_like(effective_score, torch.inf),
                effective_score,
            )
            pick = int(torch.argmin(effective_score).item())
            selected_list.append(pick)
            chosen_mask[pick] = True
            batch_niche_hits[best_ref[pick]] += 1.0

            d_dec = torch.linalg.vector_norm(scaled_cand - scaled_cand[pick : pick + 1], dim=1)
            d_obj = torch.linalg.vector_norm(norm_pred - norm_pred[pick : pick + 1], dim=1)
            min_dec_dist = torch.minimum(min_dec_dist, d_dec)
            min_obj_dist = torch.minimum(min_obj_dist, d_obj)

        return torch.tensor(selected_list, device=candidates.device, dtype=torch.long)

    def set_coordination_contract(
        self,
        regime: str,
        portfolio_quotas: tuple[float, float, float] | None = None,
    ) -> None:
        """接收主协调器下发的阶段态合同与推荐三态采样配额（仅 A1 启用）。"""

        if not self.use_coordinated_portfolio:
            return
        self._coordination_regime = str(regime or "balanced_synergy").strip() or "balanced_synergy"
        if portfolio_quotas is not None and len(portfolio_quotas) == 3:
            cleaned = [max(0.05, float(q)) if math.isfinite(float(q)) else 0.33 for q in portfolio_quotas]
            total = sum(cleaned)
            if total > 1e-8:
                self._portfolio_quotas = (cleaned[0] / total, cleaned[1] / total, cleaned[2] / total)
            else:
                self._portfolio_quotas = None
        else:
            self._portfolio_quotas = None

    @torch.no_grad()
    def arbitrate_surrogate_action_loo(
        self,
        action: AgentAction,
        trust_rate: float = 1.0,
        allow_structural_candidates: bool = True,
    ) -> tuple[AgentAction, dict[str, object]]:
        """A1 留一法（LOO）反事实仲裁：零额外真实评估拦截劣化代理切换并阻尼不可靠趋势步长。"""

        if (
            not self.use_coordinated_portfolio
            or not self.use_surrogate
            or action.track != "surrogate"
            or not action.changes_policy
            or self.surrogate.train_x.ndim != 2
            or self.surrogate.train_x.shape[0] < 24
        ):
            return action, {"status": "skipped"}

        self.loo_arbitration_calls += 1
        saved_policy = replace(self.policy_state)
        saved_arch = (
            self.surrogate.surrogate_family,
            self.surrogate.length_scale,
            self.surrogate.ridge_noise,
            self.surrogate.ard_strength,
            self.surrogate.gp_weight,
            self.surrogate.trend_weight,
            self.surrogate.local_weight,
        )

        def eval_current_loo() -> tuple[float, float, float]:
            loo = self.surrogate.loo_predict()
            if loo is None:
                return 0.0, 0.5, 0.5
            rel = float(self._relative_error(loo, self.surrogate.train_y).item())
            rank = float(self._rank_reliability(loo, self.surrogate.train_y).item())
            score = 0.55 * rank + 0.45 * (1.0 - rel)
            return score, rank, rel

        def restore_arch() -> None:
            self.policy_state = replace(saved_policy)
            self.surrogate.set_length_scale(saved_arch[1])
            self.surrogate.configure_architecture(
                surrogate_family=saved_arch[0],
                ridge_noise=saved_arch[2],
                ard_strength=saved_arch[3],
                gp_weight=saved_arch[4],
                trend_weight=saved_arch[5],
                local_weight=saved_arch[6],
            )

        try:
            inc_score, inc_rank, inc_rel = eval_current_loo()
            # 根据提议动作构造待仲裁配置
            self.apply_action(action, trust_rate=trust_rate)
            prop_family = self.policy_state.surrogate_family
            prop_score, prop_rank, prop_rel = eval_current_loo()

            best_label = "proposed"
            best_family = prop_family
            best_score, best_rank, best_rel = prop_score, prop_rank, prop_rel

            # 反事实评估异构候选模型族（零额外真实评估；仅在局部窗口满足自由度 >= 2*dim 且非“连续非漏斗多尺度”景观时纳入 local_partition_gp）
            if allow_structural_candidates:
                n_train_arb = int(self.surrogate.train_x.shape[0])
                est_local_arb = min(n_train_arb, max(28, min(80, int(round(n_train_arb * 0.42)))))
                allow_local_gp = (
                    est_local_arb >= max(24, 2 * self.dim)
                    and self._is_discontinuous_or_asymmetric_landscape()
                    and not self._is_nonfunnel_multiscale_landscape()
                )
                candidates = (
                    ("hybrid_gp_trend", "local_partition_gp", "matern52_gp", "rbf_trend")
                    if allow_local_gp
                    else ("hybrid_gp_trend", "matern52_gp", "rbf_trend")
                )
                for fam in candidates:
                    if fam == prop_family or fam == saved_arch[0]:
                        continue
                    self.surrogate.configure_architecture(
                        surrogate_family=fam,
                        ridge_noise=self.surrogate.ridge_noise,
                        ard_strength=max(
                            self.surrogate.ard_strength,
                            0.40 if fam in {"hybrid_gp_trend", "local_partition_gp"} else self.surrogate.ard_strength,
                        ),
                    )
                    c_score, c_rank, c_rel = eval_current_loo()
                    margin = 0.015 if fam in {"hybrid_gp_trend", "local_partition_gp"} else 0.045
                    if c_score > best_score + margin:
                        best_label = f"counterfactual_{fam}"
                        best_family = fam
                        best_score, best_rank, best_rel = c_score, c_rank, c_rel

            restore_arch()
            # 趋势目标本身已通过留出二次验证，只在高误差下做适度温和阻尼
            eff_rank = inc_rank if best_score < inc_score - 0.020 else best_rank
            self._trend_trust_scale = max(0.70, min(1.0, 0.55 + 0.65 * eff_rank))

            # 若最优候选显著劣于 incumbent，反事实拦截本次结构切换
            if best_score < inc_score - 0.020:
                self.loo_model_rejections += 1
                clean_params = {
                    k: v
                    for k, v in action.parameters.items()
                    if k
                    not in {
                        "surrogate_family",
                        "ridge_noise",
                        "ard_strength",
                        "gp_weight",
                        "trend_weight",
                        "local_weight",
                        "length_scale",
                    }
                }
                rejected = replace(
                    action,
                    parameters=clean_params,
                    validation_plan={
                        **dict(action.validation_plan),
                        "loo_arbitration": "rejected_switch",
                        "loo_incumbent": round(inc_score, 4),
                        "loo_proposed": round(prop_score, 4),
                    },
                ).validated()
                return rejected, {
                    "status": "rejected_switch",
                    "incumbent_score": round(inc_score, 4),
                    "proposed_score": round(prop_score, 4),
                    "selected_score": round(inc_score, 4),
                    "selected_family": saved_arch[0],
                    "trend_trust_scale": round(self._trend_trust_scale, 4),
                }

            if best_label.startswith("counterfactual_"):
                new_params = {**dict(action.parameters), "surrogate_family": best_family}
                selected = replace(
                    action,
                    parameters=new_params,
                    validation_plan={
                        **dict(action.validation_plan),
                        "loo_arbitration": best_label,
                        "loo_incumbent": round(inc_score, 4),
                        "loo_proposed": round(prop_score, 4),
                        "loo_selected": round(best_score, 4),
                    },
                ).validated()
                return selected, {
                    "status": best_label,
                    "incumbent_score": round(inc_score, 4),
                    "proposed_score": round(prop_score, 4),
                    "selected_score": round(best_score, 4),
                    "selected_family": best_family,
                    "trend_trust_scale": round(self._trend_trust_scale, 4),
                }

            return action, {
                "status": "accepted",
                "incumbent_score": round(inc_score, 4),
                "proposed_score": round(prop_score, 4),
                "selected_score": round(prop_score, 4),
                "selected_family": prop_family,
                "trend_trust_scale": round(self._trend_trust_scale, 4),
            }
        except (TypeError, ValueError, RuntimeError):
            restore_arch()
            return action, {"status": "error"}
        finally:
            restore_arch()
            self._sync_policy_state()

    def _compute_dynamic_portfolio_quotas(self, batch_size: int) -> tuple[int, int, int]:
        """A1 动态三态采样配额（严格满足 exploit + manifold + escape == batch_size）。"""

        if batch_size <= 2:
            return batch_size, 0, 0
        total_budget = max(1, int(self.max_true_evaluations or 600))
        progress = max(0.0, min(1.0, float(self.true_eval_count.item()) / float(total_budget)))
        cal_err = float(self.last_calibration_error.item())
        rank_rel = float(self.last_rank_reliability.item())
        stag = float((self.no_improvement_steps.float() / 8.0).clamp(0.0, 1.0).item())
        cov_def = self._objective_coverage_deficit()
        axis_starved = self._is_objective_axis_starved()

        if progress < 0.35:
            q_exp, q_man, q_esc = 0.62, 0.26, 0.12
        elif progress < 0.70:
            q_exp, q_man, q_esc = 0.68, 0.24, 0.08
        else:
            q_exp, q_man, q_esc = 0.74, 0.22, 0.04

        if axis_starved or cov_def >= 0.40 or self._coordination_regime == "manifold_expansion":
            shift = 0.10 if axis_starved else 0.06
            q_man = min(0.38, q_man + shift)
            q_exp = max(0.50, q_exp - shift * 0.80)
            q_esc = max(0.04, q_esc - shift * 0.20)

        if (
            cal_err >= 0.45
            or rank_rel < 0.58
            or stag >= 0.50
            or self._coordination_regime in {"surrogate_first", "convergence_escape"}
        ):
            esc_boost = 0.08 if (cal_err >= 0.48 or rank_rel < 0.55) else 0.04
            q_esc = min(0.18, q_esc + esc_boost)
            q_exp = max(0.52, q_exp - esc_boost * 0.75)
            q_man = max(0.18, q_man - esc_boost * 0.25)

        if self._portfolio_quotas is not None:
            pe, pm, ps = self._portfolio_quotas
            q_exp = 0.60 * q_exp + 0.40 * pe
            q_man = 0.60 * q_man + 0.40 * pm
            q_esc = 0.60 * q_esc + 0.40 * ps

        s = max(1e-8, q_exp + q_man + q_esc)
        q_exp, q_man, q_esc = q_exp / s, q_man / s, q_esc / s
        exploit_q = max(1, int(round(batch_size * q_exp)))
        manifold_q = max(1, int(round(batch_size * q_man)))
        escape_q = batch_size - exploit_q - manifold_q
        if escape_q < 0:
            manifold_q = max(0, manifold_q + escape_q)
            escape_q = batch_size - exploit_q - manifold_q
        return exploit_q, manifold_q, escape_q

    def _select_coordinated_portfolio_batch(
        self,
        candidates: torch.Tensor,
        score: torch.Tensor,
        best_ref: torch.Tensor,
        norm_pred: torch.Tensor,
        uncertainty: torch.Tensor,
        disagreement: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        """A1 统一批内三态配额选择：共享单一 chosen_mask 与全局排斥状态，绝不分裂小批。"""

        if count <= 0:
            return torch.empty(0, dtype=torch.long, device=candidates.device)
        n_cand = int(candidates.shape[0])
        if count >= n_cand:
            return torch.arange(n_cand, device=candidates.device, dtype=torch.long)

        exploit_q, manifold_q, escape_q = self._compute_dynamic_portfolio_quotas(count)
        self.portfolio_regime_steps += 1

        span = (self.ub - self.lb).clamp_min(1e-8)
        scaled_cand = candidates / span
        dec_radius = 0.08 * math.sqrt(float(max(1, self.dim)))
        score_span = (score.quantile(0.85) - score.amin()).clamp_min(0.05)

        n_refs = int(best_ref.amax().item()) + 1 if best_ref.numel() > 0 else 1
        batch_niche_hits = torch.zeros(n_refs, device=candidates.device, dtype=score.dtype)
        chosen_mask = torch.zeros(n_cand, device=candidates.device, dtype=torch.bool)
        min_dec_dist = torch.full((n_cand,), torch.inf, device=candidates.device, dtype=score.dtype)
        min_obj_dist = torch.full((n_cand,), torch.inf, device=candidates.device, dtype=score.dtype)
        selected_list: list[int] = []

        # 预计算目标空间单位方向向量与真实前沿稀缺轴权重（供 Slot 2 manifold 配额）
        cand_pos = norm_pred.clamp_min(1e-6)
        cand_unit = cand_pos / torch.linalg.vector_norm(cand_pos, dim=1, keepdim=True).clamp_min(1e-12)
        finite_fit = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite_fit.numel() > 0:
            fronts = _pareto_fronts(finite_fit)
            f0 = finite_fit[fronts[0]].to(dtype=norm_pred.dtype)
            ideal = finite_fit.amin(dim=0).to(dtype=norm_pred.dtype)
            f_scale = _front_normalization_scale(
                (finite_fit.to(dtype=norm_pred.dtype) - ideal).clamp_min(0.0),
                fronts,
                self.pop_size,
            )
            f0_norm = ((f0 - ideal) / f_scale).clamp_min(1e-6)
            f0_unit = f0_norm / torch.linalg.vector_norm(f0_norm, dim=1, keepdim=True).clamp_min(1e-12)
            # 识别真实前沿覆盖最稀疏的目标轴
            f0_dirs = f0_norm / f0_norm.sum(dim=1, keepdim=True).clamp_min(1e-8)
            axis_density = f0_dirs.mean(dim=0).clamp_min(1e-3)
            axis_starve_weight = (axis_density.mean() / axis_density).clamp(0.5, 2.5)
            axis_bonus = ((cand_pos / cand_pos.sum(dim=1, keepdim=True).clamp_min(1e-8)) * axis_starve_weight.unsqueeze(0)).sum(dim=1)
            max_cos_archive = (cand_unit @ f0_unit.transpose(0, 1)).clamp(-1.0, 1.0).amax(dim=1)
            angle_div = torch.sqrt((1.0 - max_cos_archive.square()).clamp_min(0.0))
        else:
            axis_bonus = torch.ones(n_cand, device=candidates.device, dtype=score.dtype)
            angle_div = torch.ones(n_cand, device=candidates.device, dtype=score.dtype)

        # 预计算决策空间到已有真实档案的归一化新颖度（供 Slot 3 escape 配额）
        if self.surrogate.train_x.numel() > 0:
            ref_pts = self.surrogate.train_x[-min(256, int(self.surrogate.train_x.shape[0])) :].to(
                device=candidates.device, dtype=candidates.dtype
            )
            dec_nov = torch.cdist(scaled_cand, ref_pts / span).amin(dim=1)
        else:
            dec_nov = torch.linalg.vector_norm(scaled_cand - scaled_cand.mean(dim=0, keepdim=True), dim=1)
        dec_nov_norm = (dec_nov - dec_nov.amin()) / (dec_nov.amax() - dec_nov.amin()).clamp_min(1e-8)

        # 前 45% 质量门控，确保 manifold 配额专注在 Pareto 竞争力强的稀疏参考射线与边界轴
        q45 = score.quantile(0.45)
        manifold_quality_penalty = torch.where(
            score <= q45,
            torch.zeros_like(score),
            1.15 * (score - q45).clamp_min(0.0),
        )

        # 预计算归一化不确定性与分歧度（仅在前沿有竞争力区域内引导逃逸，绝不浪费真实评估于远端劣解）
        epistemic = (0.55 * uncertainty + 0.45 * disagreement).clamp(0.0, 1.0)
        esc_utility = 0.55 * epistemic + 0.45 * dec_nov_norm
        cal_err = float(self.last_calibration_error.item())
        quality_tie_w = max(0.55, 0.85 - 0.30 * cal_err)

        def commit(pick_idx: int) -> None:
            selected_list.append(pick_idx)
            chosen_mask[pick_idx] = True
            batch_niche_hits[best_ref[pick_idx]] += 1.0
            d_dec = torch.linalg.vector_norm(scaled_cand - scaled_cand[pick_idx : pick_idx + 1], dim=1)
            d_obj = torch.linalg.vector_norm(norm_pred - norm_pred[pick_idx : pick_idx + 1], dim=1)
            min_dec_dist.copy_(torch.minimum(min_dec_dist, d_dec))
            min_obj_dist.copy_(torch.minimum(min_obj_dist, d_obj))

        # 连续多尺度非漏斗前沿：当 DirHV-EI 矩阵可用时，在三态动态配额内用子模贪心边际 DirHV-EI 覆盖挑选 exploit_q + manifold_q
        ei_mat = self._last_dirhv_ei_matrix
        use_dirhv_batch = ei_mat is not None and ei_mat.shape[0] == n_cand
        a_ei: torch.Tensor | None = None
        cur_max_ei: torch.Tensor | None = None
        avail_ei: torch.Tensor | None = None
        dist_thresh_ei = 1e-3 * math.sqrt(float(max(1, self.dim)))
        if use_dirhv_batch:
            a_ei = ei_mat.to(device=candidates.device, dtype=torch.float64).clamp_min(0.0)
            k_dirs = int(a_ei.shape[1])
            cur_max_ei = torch.zeros(k_dirs, device=candidates.device, dtype=torch.float64)
            avail_ei = torch.ones(n_cand, dtype=torch.bool, device=candidates.device)
            if self.surrogate.train_x.numel() > 0:
                arch_s = self.surrogate.train_x.to(device=candidates.device, dtype=scaled_cand.dtype) / span
                d_to_arch = torch.cdist(scaled_cand, arch_s).amin(dim=1)
                non_dup = d_to_arch >= dist_thresh_ei
                if int(non_dup.sum().item()) >= count:
                    avail_ei &= non_dup

        def commit_ei(pick_idx: int) -> None:
            selected_list.append(pick_idx)
            chosen_mask[pick_idx] = True
            if avail_ei is not None and cur_max_ei is not None and a_ei is not None:
                avail_ei[pick_idx] = False
                cur_max_ei.copy_(torch.maximum(cur_max_ei, a_ei[pick_idx]))
            batch_niche_hits[best_ref[pick_idx]] += 1.0
            d_dec = torch.linalg.vector_norm(scaled_cand - scaled_cand[pick_idx : pick_idx + 1], dim=1)
            d_obj = torch.linalg.vector_norm(norm_pred - norm_pred[pick_idx : pick_idx + 1], dim=1)
            min_dec_dist.copy_(torch.minimum(min_dec_dist, d_dec))
            min_obj_dist.copy_(torch.minimum(min_obj_dist, d_obj))
            if avail_ei is not None:
                avail_ei.logical_and_(d_dec >= dist_thresh_ei)

        if use_dirhv_batch and a_ei is not None and cur_max_ei is not None and avail_ei is not None and (exploit_q + manifold_q) > 0:
            ei_cov_q = exploit_q + manifold_q
            for _ in range(ei_cov_q):
                gains = (a_ei - cur_max_ei.unsqueeze(0)).clamp_min(0.0).sum(dim=1)
                gains = torch.where(avail_ei, gains, torch.full_like(gains, -torch.inf))
                best = int(torch.argmax(gains).item())
                if not bool(torch.isfinite(gains[best]).item()):
                    rem_gains = (a_ei - cur_max_ei.unsqueeze(0)).clamp_min(0.0).sum(dim=1)
                    rem_gains = torch.where(chosen_mask, torch.full_like(rem_gains, -torch.inf), rem_gains)
                    best = int(torch.argmax(rem_gains).item())
                commit_ei(best)
        else:
            # Slot 1: exploit_q —— 校准分解采集推进 Pareto 收敛
            for _ in range(exploit_q):
                niche_pen = 0.42 * score_span * batch_niche_hits[best_ref]
                dec_repulsion = 1.25 * score_span * torch.exp(-min_dec_dist / max(1e-4, dec_radius))
                obj_repulsion = 0.65 * score_span * torch.exp(-min_obj_dist / 0.08)
                eff = score + niche_pen + dec_repulsion + obj_repulsion
                eff = torch.where(chosen_mask, torch.full_like(eff, torch.inf), eff)
                commit(int(torch.argmin(eff).item()))

            # P1: 若首层前沿呈现不连续多岛屿结构，为 Slot 2 计算稀疏岛屿覆岛奖励
            geometry = self._population_geometry()
            island_sparse_bonus = torch.zeros(n_cand, device=candidates.device, dtype=score.dtype)
            if (
                geometry.n_components >= 2
                and geometry.discontinuity_score >= 0.25
                and geometry.component_labels is not None
                and geometry.fronts
                and len(geometry.fronts[0]) == int(geometry.component_labels.shape[0])
                and finite_fit.numel() > 0
            ):
                f0_comp_norm = geometry.normalized[geometry.fronts[0]].to(device=candidates.device, dtype=norm_pred.dtype)
                d_cand_f0 = torch.cdist(norm_pred, f0_comp_norm)
                nearest_f0_idx = d_cand_f0.argmin(dim=1)
                f0_lbl = geometry.component_labels.to(device=candidates.device)
                cand_island = f0_lbl[nearest_f0_idx]
                isl_counts = torch.bincount(f0_lbl, minlength=geometry.n_components).clamp_min(1).to(dtype=score.dtype)
                inv_density = (isl_counts.amax() / isl_counts).clamp(1.0, 3.0)
                inv_density = inv_density / inv_density.amax().clamp_min(1e-6)
                island_sparse_bonus = inv_density[cand_island]

            # Slot 2: manifold_q —— 稀疏/饥饿参考方向射线、边界轴与不连续稀疏岛屿覆盖
            for _ in range(manifold_q):
                niche_pen = 0.65 * score_span * batch_niche_hits[best_ref]
                dec_repulsion = 1.20 * score_span * torch.exp(-min_dec_dist / max(1e-4, dec_radius))
                obj_repulsion = 0.90 * score_span * torch.exp(-min_obj_dist / 0.11)
                man_loss = (
                    0.70 * score
                    + manifold_quality_penalty
                    - 0.30 * score_span * angle_div
                    - 0.22 * score_span * axis_bonus
                    - 0.28 * score_span * island_sparse_bonus
                    + niche_pen
                    + dec_repulsion
                    + obj_repulsion
                )
                man_loss = torch.where(chosen_mask, torch.full_like(man_loss, torch.inf), man_loss)
                commit(int(torch.argmin(man_loss).item()))

        # Slot 3: escape_q —— 高质量前沿邻域内的高认知不确定性与决策新颖度逃逸（LCB / 正边际 DirHV-EI 协同）
        for _ in range(escape_q):
            if use_dirhv_batch and a_ei is not None and cur_max_ei is not None and avail_ei is not None:
                marginal_ei = (a_ei - cur_max_ei.unsqueeze(0)).clamp_min(0.0).sum(dim=1)
                esc_gain = marginal_ei * (1.0 + 0.50 * esc_utility.to(dtype=torch.float64))
                esc_gain = torch.where(avail_ei, esc_gain, torch.full_like(esc_gain, -torch.inf))
                best = int(torch.argmax(esc_gain).item())
                if bool(torch.isfinite(esc_gain[best]).item()) and float(marginal_ei[best].item()) > 0.0:
                    commit_ei(best)
                    continue
                rem_marginal = torch.where(chosen_mask, torch.full_like(marginal_ei, -torch.inf), marginal_ei)
                best_rem = int(torch.argmax(rem_marginal).item())
                if bool(torch.isfinite(rem_marginal[best_rem]).item()) and float(rem_marginal[best_rem].item()) > 0.0:
                    commit_ei(best_rem)
                    continue
            niche_pen = 0.40 * score_span * batch_niche_hits[best_ref]
            dec_repulsion = 1.35 * score_span * torch.exp(-min_dec_dist / max(1e-4, dec_radius * 1.15))
            obj_repulsion = 0.55 * score_span * torch.exp(-min_obj_dist / 0.09)
            esc_loss = (
                quality_tie_w * score
                - 0.42 * score_span * esc_utility
                + niche_pen
                + dec_repulsion
                + obj_repulsion
            )
            esc_loss = torch.where(chosen_mask, torch.full_like(esc_loss, torch.inf), esc_loss)
            commit(int(torch.argmin(esc_loss).item()))

        self._last_dirhv_ei_matrix = None
        self._last_dirhv_ei_ref_dirs = None

        return torch.tensor(selected_list, device=candidates.device, dtype=torch.long)

    def _select_infill(self, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """用异构代理预测、多目标流形分解与批内排斥选择高价值真实评估批次。"""

        if not self.use_surrogate:
            batch_size = min(self.exact_batch_size, candidates.shape[0])
            selected_index = torch.randperm(candidates.shape[0], device=candidates.device)[:batch_size]
            return (
                candidates[selected_index],
                torch.zeros((batch_size, self.n_objs), device=candidates.device, dtype=candidates.dtype),
                torch.zeros(batch_size, device=candidates.device, dtype=candidates.dtype),
            )

        prediction, uncertainty, disagreement = self.surrogate.predict(
            candidates,
            return_disagreement=True,
        )
        score, best_ref, norm_pred = self._compute_decomposition_acquisition(
            candidates,
            prediction,
            uncertainty,
            disagreement,
            self.policy_state,
        )
        saved_dirhv_ei_matrix = self._last_dirhv_ei_matrix
        saved_dirhv_ei_ref_dirs = self._last_dirhv_ei_ref_dirs
        # 仅在尚未验证的试运行单批次中混入 20% 基线采集锚点；一旦策略被真实评估接受，
        # 100% 执行新策略采集函数，释放模型与采集创新的完整增益。
        if self._trial_baseline_policy is not None:
            base_score, _, _ = self._compute_decomposition_acquisition(
                candidates,
                prediction,
                uncertainty,
                disagreement,
                self._trial_baseline_policy,
            )
            score = 0.80 * score + 0.20 * base_score
        self._last_dirhv_ei_matrix = saved_dirhv_ei_matrix
        self._last_dirhv_ei_ref_dirs = saved_dirhv_ei_ref_dirs

        batch_size = min(self.exact_batch_size, candidates.shape[0])
        control_fraction = self._control_fallback_fraction()
        control_count = min(batch_size, int(round(batch_size * control_fraction)))
        # P3 微批保护：q<=6 时避免随机控制回退稀释掉 40% 宝贵真实评估名额
        if batch_size <= 6:
            min_rel = 0.35 if self._is_nonfunnel_multiscale_landscape() else 0.55
            if float(self.last_rank_reliability.item()) >= min_rel:
                control_count = 0
            else:
                control_count = min(1, control_count)
        acquisition_count = batch_size - control_count
        try:
            if acquisition_count > 0:
                if self.use_coordinated_portfolio:
                    acquisition_index = self._select_coordinated_portfolio_batch(
                        candidates,
                        score,
                        best_ref,
                        norm_pred,
                        uncertainty,
                        disagreement,
                        acquisition_count,
                    )
                else:
                    acquisition_index = self._select_niche_diverse_batch(
                        candidates,
                        score,
                        best_ref,
                        norm_pred,
                        acquisition_count,
                    )
            else:
                acquisition_index = torch.empty(0, dtype=torch.long, device=candidates.device)
        finally:
            self._last_dirhv_ei_matrix = None
            self._last_dirhv_ei_ref_dirs = None

        if control_count > 0:
            available = torch.ones(candidates.shape[0], dtype=torch.bool, device=candidates.device)
            available[acquisition_index] = False
            available_index = torch.nonzero(available, as_tuple=False).flatten()
            if available_index.numel() < control_count:
                available_index = torch.arange(candidates.shape[0], device=candidates.device)
            permutation = torch.randperm(available_index.numel(), device=candidates.device)
            control_index = available_index[permutation[:control_count]]
            selected_index = torch.cat((acquisition_index, control_index), dim=0)
        else:
            selected_index = acquisition_index

        if (
            self._trial_baseline_policy is not None
            and self._last_formula_mask is not None
            and bool(self._last_formula_mask.any())
            and selected_index.numel() > 0
        ):
            formula_indices = torch.nonzero(self._last_formula_mask, as_tuple=False).flatten()
            selected_formula = self._last_formula_mask[selected_index]
            if not bool(selected_formula.any()):
                best_formula_pos = formula_indices[torch.argmin(score[formula_indices])]
                selected_index = selected_index.clone()
                selected_index[-1] = best_formula_pos
            self.formula_real_trial_evaluations += int(
                self._last_formula_mask[selected_index].sum().item()
            )
        return candidates[selected_index], prediction[selected_index], uncertainty[selected_index]

    @torch.no_grad()
    def preview_action_scores(
        self,
        actions: list[AgentAction] | tuple[AgentAction, ...],
        trust_rates: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """用代理影子批次估计各轨道提案相对基线的多目标损失变化（负值代表优于基线，正值代表退化）。"""

        if not self.use_surrogate or self.surrogate.train_x.numel() == 0:
            return {}
        effective_actions = [action for action in actions if action.changes_policy]
        if not effective_actions:
            return {}
        trust_rates = trust_rates or {}
        baseline_policy = replace(self.policy_state)
        baseline_rng = self._capture_rng_state()
        previous_count_formula_activation = self._count_formula_activation
        self._count_formula_activation = False

        # 固定使用调用前的参考代理模型做统一客观裁判，防止代理轨道自改模型自评得分
        evaluator_family = self.surrogate.surrogate_family
        evaluator_ls = self.surrogate.length_scale
        evaluator_ridge = self.surrogate.ridge_noise
        evaluator_ard = self.surrogate.ard_strength

        def policy_loss() -> float:
            candidates = self._generate_offspring_impl()
            if candidates.ndim != 2 or candidates.shape[0] == 0:
                return 0.0
            cand_pred, cand_unc, cand_dis = self.surrogate.predict(candidates, return_disagreement=True)
            acq_score, best_ref, norm_pred = self._compute_decomposition_acquisition(
                candidates,
                cand_pred,
                cand_unc,
                cand_dis,
                self.policy_state,
            )
            batch_size = min(self.exact_batch_size, candidates.shape[0])
            selected = self._select_niche_diverse_batch(
                candidates,
                acq_score,
                best_ref,
                norm_pred,
                batch_size,
            )
            selected_candidates = candidates[selected]

            # 在统一评估核上计算所选批次的多目标分解损失与生态位覆盖度（越小越好）
            saved_arch = (
                self.surrogate.surrogate_family,
                self.surrogate.length_scale,
                self.surrogate.ridge_noise,
                self.surrogate.ard_strength,
            )
            try:
                self.surrogate.configure_architecture(
                    surrogate_family=evaluator_family,
                    ridge_noise=evaluator_ridge,
                    ard_strength=evaluator_ard,
                )
                self.surrogate.set_length_scale(evaluator_ls)
                eval_pred, eval_unc = self.surrogate.predict(selected_candidates)
                decomp_loss = self._decomposition_portfolio_scores(eval_pred, eval_unc).mean()
                unique_rays = float(best_ref[selected].unique().numel()) / float(max(1, batch_size))
                # 若代理轨道切换了模型族，同时加入新模型自身的 LOO 相对误差改进项
                loo_bonus = 0.0
            finally:
                self.surrogate.configure_architecture(
                    surrogate_family=saved_arch[0],
                    ridge_noise=saved_arch[2],
                    ard_strength=saved_arch[3],
                )
                self.surrogate.set_length_scale(saved_arch[1])

            if self.surrogate.surrogate_family != evaluator_family or abs(self.surrogate.length_scale - evaluator_ls) > 1e-6:
                new_loo = self.surrogate.loo_predict()
                if new_loo is not None:
                    new_rel = float(self._relative_error(new_loo, self.surrogate.train_y).item())
                    new_rank = float(self._rank_reliability(new_loo, self.surrogate.train_y).item())
                    old_rel = float(self.last_calibration_error.item())
                    old_rank = float(self.last_rank_reliability.item())
                    loo_bonus = 0.35 * (old_rel - new_rel) + 0.35 * (new_rank - old_rank)

            return float(decomp_loss.item()) - 0.08 * unique_rays - loo_bonus

        try:
            baseline_loss = policy_loss()
            scores: dict[str, float] = {}
            for action in effective_actions:
                self._restore_rng_state(baseline_rng)
                self.policy_state = replace(baseline_policy)
                self._sync_policy_state()
                self.apply_action(action, trust_rate=float(trust_rates.get(action.track, 1.0)))
                # 返回 loss_new - loss_base：负值表示改进，正值表示退化（与协调器门控约定严格一致）
                scores[action.track] = policy_loss() - baseline_loss
            return scores
        except (TypeError, ValueError, RuntimeError):
            return {}
        finally:
            self.policy_state = baseline_policy
            self._sync_policy_state()
            self._restore_rng_state(baseline_rng)
            self._count_formula_activation = previous_count_formula_activation

    def _control_fallback_fraction(self) -> float:
        """根据代理排序可靠性计算标准后代控制采样比例。"""

        reliability = float(self.last_rank_reliability.detach().item())
        maximum_fraction = self.CONTROL_FALLBACK_MAX_FRACTION
        if self.dim >= 50:
            if self.policy_state.surrogate_family == "local_nw":
                maximum_fraction = min(0.60, maximum_fraction + 0.10)
            else:
                maximum_fraction = 0.35
        return max(
            0.0,
            min(
                maximum_fraction,
                (self.CONTROL_RELIABILITY_THRESHOLD - reliability)
                / max(self.CONTROL_RELIABILITY_THRESHOLD, 1e-8)
                * maximum_fraction,
            ),
        )

    @staticmethod
    def _relative_error(predicted: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        denominator = observed.abs().mean(dim=0, keepdim=True).clamp_min(1e-6)
        per_obj = ((predicted - observed).abs() / denominator).mean(dim=0).clamp(0.0, 1.0)
        return per_obj.mean().clamp(0.0, 1.0)

    @staticmethod
    def _rank_reliability(predicted: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """按各目标独立计算批内排序一致性再取均值，消除非支配权衡解在等权和下的虚假平局噪声。"""

        count = int(predicted.shape[0])
        if count <= 1:
            return torch.ones((), device=predicted.device, dtype=predicted.dtype)
        maximum_distance = max(
            1.0,
            float(count) / 2.0 if count % 2 == 0 else (count * count - 1.0) / (2.0 * count),
        )
        n_objs = int(predicted.shape[1]) if predicted.ndim == 2 else 1
        if predicted.ndim == 1:
            predicted = predicted.unsqueeze(1)
            observed = observed.unsqueeze(1)
        reliabilities: list[torch.Tensor] = []
        for obj_idx in range(n_objs):
            pred_rank = torch.argsort(torch.argsort(predicted[:, obj_idx]))
            obs_rank = torch.argsort(torch.argsort(observed[:, obj_idx]))
            rank_dist = (pred_rank - obs_rank).abs().float().mean()
            reliabilities.append((1.0 - rank_dist / maximum_distance).clamp(0.0, 1.0))
        return torch.stack(reliabilities).mean().clamp(0.0, 1.0)

    def _reset_progress_reference(self, fitness: torch.Tensor) -> None:
        """冻结初始目标空间尺度，后续所有 HV 改进使用同一坐标系。"""

        finite = fitness.detach()[torch.isfinite(fitness).all(dim=1)]
        if finite.numel() == 0:
            self._progress_origin = None
            self._progress_span = None
            self._progress_reference = None
            self._progress_hypervolume = None
            return
        origin = finite.amin(dim=0)
        span = (finite.amax(dim=0) - origin).clamp_min(1e-8)
        reference = torch.full_like(origin, 1.15)
        self._progress_origin = origin.detach().clone()
        self._progress_span = span.detach().clone()
        self._progress_reference = reference.detach().clone()
        self._progress_hypervolume = self._fixed_progress_hypervolume(finite)

    def _fixed_progress_hypervolume(self, fitness: torch.Tensor) -> float:
        """在冻结尺度下计算归一化 HV，数值越大表示真实前沿覆盖越好。"""

        if (
            self._progress_origin is None
            or self._progress_span is None
            or self._progress_reference is None
        ):
            return 0.0
        finite = fitness.detach()[torch.isfinite(fitness).all(dim=1)]
        if finite.numel() == 0:
            return 0.0
        normalized = (finite - self._progress_origin.to(finite)) / self._progress_span.to(finite)
        reference = self._progress_reference.to(device=finite.device, dtype=finite.dtype)
        valid = normalized[(normalized <= reference).all(dim=1)]
        if valid.numel() == 0:
            return 0.0
        valid_np = valid.to(device="cpu", dtype=torch.float64).numpy()
        reference_np = reference.to(device="cpu", dtype=torch.float64).numpy()
        if _exact_hypervolume is not None:
            volume = float(_exact_hypervolume(valid_np, ref=reference_np))
        else:
            clipped = np.clip(valid_np / np.maximum(reference_np, 1e-12), 0.0, 1.0)
            volume = float(1.0 - clipped.mean(axis=1).min())
        return volume / max(float(np.prod(reference_np)), 1e-12)

    def _update_progress_metrics(self, fitness: torch.Tensor) -> None:
        """同时维护真实固定参考 HV 改进与标量收敛状态。"""

        archive_fit = self.fit.detach()
        finite_mask = torch.isfinite(archive_fit).all(dim=1)
        target_fit = archive_fit[finite_mask] if bool(finite_mask.any()) else fitness
        scalar = target_fit.mean(dim=1).amin()
        previous = self._best_scalar.clone()
        finite_previous = torch.isfinite(previous)
        self._best_scalar = torch.where(
            finite_previous,
            torch.minimum(previous, scalar),
            scalar,
        )
        current_hv = self._fixed_progress_hypervolume(target_fit)
        previous_hv = current_hv if self._progress_hypervolume is None else self._progress_hypervolume
        hv_gain = (current_hv - previous_hv) / max(abs(previous_hv), 1e-12)
        self._progress_hypervolume = current_hv
        self.last_hv_improvement = torch.as_tensor(
            max(-1.0, min(1.0, hv_gain)),
            device=self.pop.device,
            dtype=self.last_hv_improvement.dtype,
        )
        hv_improved = hv_gain > 1e-6
        self.no_improvement_steps = torch.where(
            torch.as_tensor(hv_improved, device=self.pop.device),
            torch.zeros_like(self.no_improvement_steps),
            self.no_improvement_steps + 1,
        )

    def observed_scalar_quality(self) -> float:
        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.numel() == 0:
            return float("inf")
        return float(finite.mean(dim=1).amin().item())

    def objective_bounds(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.numel() == 0:
            return None
        return finite.amin(dim=0).detach().clone(), finite.amax(dim=0).detach().clone()

    def observed_multiobjective_quality(
        self,
        bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> float:
        """用覆盖单纯形的 Das-Dennis 多参考方向切比雪夫均值评价整条前沿，越小越好。"""

        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.numel() == 0:
            return float("inf")
        if bounds is None:
            bounds = self.objective_bounds()
        if bounds is None:
            return float("inf")
        lower, upper = bounds
        lower = lower.to(device=finite.device, dtype=finite.dtype)
        upper = upper.to(device=finite.device, dtype=finite.dtype)
        normalized = (finite - lower) / (upper - lower).clamp_min(1e-8)
        ref = _das_dennis_reference_vectors(
            self.n_objs,
            max(16, self.pop_size // 2),
            finite.device,
            finite.dtype,
        )
        asf = (normalized[:, None, :] / (ref[None, :, :] + 0.02)).amax(dim=2)
        best_by_ray = asf.amin(dim=0)
        return float(best_by_ray.mean().item())

    def quality_reference(self) -> torch.Tensor | None:
        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.numel() == 0:
            return None
        minimum = finite.amin(dim=0)
        maximum = finite.amax(dim=0)
        margin = (maximum - minimum).clamp_min(1e-3) * 0.15
        return maximum + margin + 1e-3

    def observed_hypervolume(self, reference: torch.Tensor | None = None) -> float:
        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.numel() == 0:
            return 0.0
        if reference is None:
            reference = self.quality_reference()
        if reference is None:
            return 0.0
        reference_cpu = reference.detach().to(device="cpu", dtype=torch.float64).numpy()
        observations = finite.to(device="cpu", dtype=torch.float64).numpy()
        valid = observations[np.isfinite(observations).all(axis=1)]
        valid = valid[(valid <= reference_cpu).all(axis=1)]
        if valid.size == 0:
            return 0.0
        volume = float(np.prod(reference_cpu))
        if volume <= 0.0:
            return 0.0
        if _exact_hypervolume is not None:
            return float(_exact_hypervolume(valid, ref=reference_cpu)) / volume

        normalized = np.clip(valid / np.maximum(reference_cpu, 1e-12), 0.0, 1.0)
        return float(1.0 - normalized.mean(axis=1).min())

    def _choose_adaptive_subbatch_size(self, remaining_step_budget: int) -> int:
        """P3 自适应微批次调度：仅在不连续/强非对称/非漏斗景观下直接启用 q=5 序贯微批，光滑漏斗保留 q=25 统一组合。"""

        if (
            not (self.adaptive_batch_size and self.use_surrogate and self.use_coordinated_portfolio)
            or remaining_step_budget <= 5
        ):
            return int(remaining_step_budget)
        if not self._is_discontinuous_or_asymmetric_landscape():
            return int(remaining_step_budget)
        return min(5, int(remaining_step_budget))

    def step(self) -> None:
        """完成一轮候选生成、异构代理分解筛选和有限真实评估（支持 P3 自适应序贯微批次）。"""

        if self.max_true_evaluations is not None:
            remaining_total = self.max_true_evaluations - int(self.true_eval_count.item())
            if remaining_total <= 0:
                return
            target_budget = min(self.exact_batch_size, remaining_total)
        else:
            target_budget = self.exact_batch_size

        step_used = 0
        saved_exact_batch = self.exact_batch_size
        # 宏步开头计算一次微批大小，避免微批循环内重复执行 separable_funnel_r2 回归
        step_sub_q = self._choose_adaptive_subbatch_size(target_budget)
        step_observed_list: list[torch.Tensor] = []
        last_batch_error: torch.Tensor | None = None
        last_batch_rank: torch.Tensor | None = None
        try:
            while step_used < target_budget:
                rem_step = target_budget - step_used
                sub_q = min(step_sub_q, rem_step)
                self.exact_batch_size = sub_q
                candidates = self._generate_offspring()
                selected, predicted, _ = self._select_infill(candidates)
                if selected.shape[0] > rem_step:
                    selected = selected[:rem_step]
                    predicted = predicted[:rem_step]
                actual_q = int(selected.shape[0])
                if actual_q <= 0:
                    break

                observed = self.evaluate(selected)
                self.true_eval_count = self.true_eval_count + actual_q
                step_used += actual_q
                step_observed_list.append(observed)
                self.adaptive_subbatch_updates += 1
                self.effective_batch_sizes.append(actual_q)

                if self.use_episodic_memory:
                    # 在代理重训前写入分区域残差偏置场与 Pareto 突破跃迁向量
                    self.episodic_memory.record_batch(
                        x_eval=selected,
                        y_obs=observed,
                        y_pred=predicted if self.use_surrogate else None,
                        lb=self.lb,
                        ub=self.ub,
                        prev_x=self.surrogate.train_x if self.surrogate.train_x.numel() > 0 else self.pop,
                        prev_y=self.surrogate.train_y if self.surrogate.train_y.numel() > 0 else self.fit,
                    )
                if self._last_guided_mask is not None:
                    self.guided_offspring_evaluated += int(self._last_guided_mask.sum().item())
                if self.use_surrogate:
                    batch_error = self._relative_error(predicted, observed)
                    batch_rank = self._rank_reliability(predicted, observed)
                    last_batch_error = batch_error
                    last_batch_rank = batch_rank
                    self.surrogate.update(selected, observed)
                    # 微批内轻量更新，避免在每个 q=5 子批重复触发 cholesky_inverse 精确 LOO
                    self.last_calibration_error = batch_error
                    self.last_rank_reliability = batch_rank
                    self.last_acquisition_error = batch_error

                self.pop = torch.cat((self.pop, selected), dim=0)
                self.fit = torch.cat((self.fit, observed), dim=0)
                self._refresh_selection_state()

            # 宏步结束统一计算一次精确 LOO 与固定参考 4D HV 改进，保持 P3 提速
            if self.use_surrogate and last_batch_error is not None and last_batch_rank is not None:
                loo_pred = self.surrogate.loo_predict()
                if loo_pred is not None:
                    loo_err = self._relative_error(loo_pred, self.surrogate.train_y)
                    loo_rank = self._rank_reliability(loo_pred, self.surrogate.train_y)
                    self.last_calibration_error = 0.50 * loo_err + 0.50 * last_batch_error
                    self.last_rank_reliability = 0.45 * loo_rank + 0.55 * last_batch_rank
            if step_observed_list:
                self._update_progress_metrics(torch.cat(step_observed_list, dim=0))
        finally:
            self.exact_batch_size = saved_exact_batch

        self.step_count = self.step_count + 1

    def apply_action(self, action: AgentAction, trust_rate: float = 1.0) -> None:
        if not math.isfinite(float(trust_rate)) or not 0.0 <= float(trust_rate) <= 1.0:
            raise ValueError("trust_rate must be between 0 and 1")
        if not self.allow_formula_innovation and (
            action.operator_expression
            or action.acquisition_expression
            or action.innovation_type == "operator_synthesis"
        ):
            # 正式 v41 协议不允许旧公式动作绕过控制器进入执行层。
            action = replace(
                action,
                innovation_id="",
                innovation_type="parameter_tuning",
                operator_expression="",
                acquisition_expression="",
                novelty_claim="",
                validation_plan={},
            )
        action = action.validated()
        if not action.changes_policy:
            return
        self.policy_state.apply(self._temper_action(action, float(trust_rate)))
        self._sync_policy_state()

    def _temper_action(self, action: AgentAction, trust_rate: float) -> AgentAction:
        """按主 Agent 分配的信任度平滑融合连续参数，结构/模型族切换在充足信任下直接激活。"""

        if trust_rate >= 1.0:
            return action
        parameter_states = {
            "mutation_scale": "mutation_probability",
            "mutation_probability": "mutation_probability",
            "crossover_probability": "crossover_probability",
            "exploration_weight": "exploration_weight",
            "uncertainty_weight": "uncertainty_weight",
            "novelty_weight": "novelty_weight",
            "reference_bias": "reference_bias",
            "niche_penalty": "niche_penalty",
            "offspring_multiplier": "offspring_multiplier",
            "training_window": "training_window",
            "elite_fraction": "elite_fraction",
            "length_scale": "surrogate_length_scale",
            "ridge_noise": "ridge_noise",
            "ard_strength": "ard_strength",
            "gp_weight": "gp_weight",
            "trend_weight": "trend_weight",
            "local_weight": "local_weight",
        }
        parameters = dict(action.parameters)
        deviation_limits = {
            "mutation_probability": 0.35,
            "crossover_probability": 0.25,
            "exploration_weight": 0.40,
            "uncertainty_weight": 0.40,
            "novelty_weight": 0.40,
            "reference_bias": 0.70,
            "niche_penalty": 4.5,
            "surrogate_length_scale": 0.45,
            "training_window": 3072.0,
            "offspring_multiplier": 2.5,
            "elite_fraction": 0.35,
            "ridge_noise": 0.15,
            "ard_strength": 0.85,
            "gp_weight": 0.60,
            "trend_weight": 0.60,
            "local_weight": 0.60,
        }
        for parameter_name, state_name in parameter_states.items():
            if parameter_name not in parameters:
                continue
            current = float(getattr(self.policy_state, state_name))
            requested = float(parameters[parameter_name])
            blended = current + trust_rate * (requested - current)
            anchor = float(getattr(self._policy_anchor, state_name))
            limit = deviation_limits.get(state_name)
            if limit is not None:
                blended = max(anchor - limit, min(anchor + limit, blended))
            parameters[parameter_name] = blended

        # 信任度极低（例如预览显示严重退化 <= 0.12）时，阻止激进替换离散模型族与选择策略
        if trust_rate <= 0.12:
            parameters.pop("surrogate_family", None)
            parameters.pop("selection_strategy", None)
            parameters.pop("acquisition_mode", None)
            return replace(
                action,
                parameters=parameters,
                acquisition_expression="",
            ).validated()

        return replace(action, parameters=parameters).validated()

    def snapshot_policy(self) -> PolicyCheckpoint:
        return PolicyCheckpoint(
            policy_state=replace(self.policy_state),
            surrogate_train_x=self.surrogate.train_x.detach().clone(),
            surrogate_train_y=self.surrogate.train_y.detach().clone(),
        )

    def restore_policy(self, checkpoint: PolicyCheckpoint) -> None:
        self.policy_state = replace(checkpoint.policy_state)
        self.surrogate.train_x = checkpoint.surrogate_train_x.to(device=self.pop.device)
        self.surrogate.train_y = checkpoint.surrogate_train_y.to(device=self.pop.device)
        self._sync_policy_state()

    def rollback_policy_preserve_observations(self, checkpoint: TrialCheckpoint) -> None:
        self.policy_state = replace(checkpoint.policy.policy_state)
        self._sync_policy_state()

    def snapshot_trial_state(self) -> TrialCheckpoint:
        return TrialCheckpoint(
            policy=self.snapshot_policy(),
            pop=self.pop.detach().clone(),
            fit=self.fit.detach().clone(),
            rank=self.rank.detach().clone(),
            dis=self.dis.detach().clone(),
            last_rank_reliability=self.last_rank_reliability.detach().clone(),
            last_calibration_error=self.last_calibration_error.detach().clone(),
            last_acquisition_error=self.last_acquisition_error.detach().clone(),
            last_hv_improvement=self.last_hv_improvement.detach().clone(),
            no_improvement_steps=self.no_improvement_steps.detach().clone(),
            best_scalar=self._best_scalar.detach().clone(),
            step_count=self.step_count.detach().clone(),
            torch_rng_state=torch.get_rng_state().clone(),
            cuda_rng_state=(
                tuple(state.clone() for state in torch.cuda.get_rng_state_all())
                if self.pop.is_cuda
                else None
            ),
            progress_origin=(
                None if self._progress_origin is None else self._progress_origin.detach().clone()
            ),
            progress_span=(
                None if self._progress_span is None else self._progress_span.detach().clone()
            ),
            progress_reference=(
                None
                if self._progress_reference is None
                else self._progress_reference.detach().clone()
            ),
            progress_hypervolume=self._progress_hypervolume,
            episodic_memory_snapshot=(
                self.episodic_memory.snapshot() if self.use_episodic_memory else None
            ),
            coordination_regime=self._coordination_regime,
            portfolio_quotas=self._portfolio_quotas,
            trend_trust_scale=float(self._trend_trust_scale),
        )

    def restore_trial_state(self, checkpoint: TrialCheckpoint) -> None:
        device = self.pop.device
        self.pop = checkpoint.pop.to(device=device)
        self.fit = checkpoint.fit.to(device=device)
        self.rank = checkpoint.rank.to(device=device)
        self.dis = checkpoint.dis.to(device=device)
        self.last_rank_reliability = checkpoint.last_rank_reliability.to(device=device)
        self.last_calibration_error = checkpoint.last_calibration_error.to(device=device)
        self.last_acquisition_error = checkpoint.last_acquisition_error.to(device=device)
        self.last_hv_improvement = checkpoint.last_hv_improvement.to(device=device)
        self.no_improvement_steps = checkpoint.no_improvement_steps.to(device=device)
        self._best_scalar = checkpoint.best_scalar.to(device=device)
        self.step_count = checkpoint.step_count.to(device=device)
        self._progress_origin = (
            None
            if checkpoint.progress_origin is None
            else checkpoint.progress_origin.to(device=device)
        )
        self._progress_span = (
            None
            if checkpoint.progress_span is None
            else checkpoint.progress_span.to(device=device)
        )
        self._progress_reference = (
            None
            if checkpoint.progress_reference is None
            else checkpoint.progress_reference.to(device=device)
        )
        self._progress_hypervolume = checkpoint.progress_hypervolume
        if checkpoint.episodic_memory_snapshot is not None and self.use_episodic_memory:
            self.episodic_memory.restore(checkpoint.episodic_memory_snapshot, device=device)
        self._coordination_regime = str(checkpoint.coordination_regime)
        self._portfolio_quotas = checkpoint.portfolio_quotas
        self._trend_trust_scale = float(checkpoint.trend_trust_scale)
        torch.set_rng_state(checkpoint.torch_rng_state.cpu())
        if checkpoint.cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.to(device="cpu") for state in checkpoint.cuda_rng_state]
            )
        self.policy_state = replace(checkpoint.policy.policy_state)
        self.surrogate.train_x = checkpoint.policy.surrogate_train_x.to(device=device)
        self.surrogate.train_y = checkpoint.policy.surrogate_train_y.to(device=device)
        self.surrogate._invalidate_caches()
        self._sync_policy_state()

    def _sync_policy_state(self) -> None:
        self.mutation_probability = torch.as_tensor(
            self.policy_state.mutation_probability,
            device=self.pop.device,
        )
        self.crossover_probability = torch.as_tensor(
            self.policy_state.crossover_probability,
            device=self.pop.device,
        )
        self.exploration_weight = torch.as_tensor(
            self.policy_state.exploration_weight,
            device=self.pop.device,
        )
        self.uncertainty_weight = torch.as_tensor(
            self.policy_state.uncertainty_weight,
            device=self.pop.device,
        )
        self.novelty_weight = torch.as_tensor(
            self.policy_state.novelty_weight,
            device=self.pop.device,
        )
        self.surrogate.set_length_scale(self.policy_state.surrogate_length_scale)
        self.surrogate.set_max_points(self.policy_state.training_window)
        self.surrogate.configure_architecture(
            surrogate_family=self.policy_state.surrogate_family,
            ridge_noise=self.policy_state.ridge_noise,
            ard_strength=self.policy_state.ard_strength,
            gp_weight=self.policy_state.gp_weight,
            trend_weight=self.policy_state.trend_weight,
            local_weight=self.policy_state.local_weight,
        )

    def _objective_coverage_deficit(self) -> float:
        """在目标空间真实计算首层非支配前沿对参考流形的覆盖缺失度与间距不均匀度。"""

        finite = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        if finite.shape[0] < 3:
            return 0.85
        fronts = _pareto_fronts(finite)
        f0 = finite[fronts[0]]
        ideal = finite.amin(dim=0)
        scale = _front_normalization_scale((finite - ideal).clamp_min(0.0), fronts, self.pop_size)
        f0_norm = ((f0 - ideal) / scale).clamp_min(0.0)

        ref = _das_dennis_reference_vectors(self.n_objs, self.pop_size, finite.device, finite.dtype)
        ref_unit = ref / torch.linalg.vector_norm(ref, dim=1, keepdim=True).clamp_min(1e-12)
        d1 = (f0_norm @ ref_unit.transpose(0, 1)).clamp_min(0.0)
        perp = torch.linalg.vector_norm(
            f0_norm[:, None, :] - d1[:, :, None] * ref_unit[None, :, :],
            dim=2,
        )
        assoc = perp.argmin(dim=1)
        active_ratio = float(assoc.unique().numel()) / float(max(1, min(self.pop_size, int(ref.shape[0]))))

        if f0_norm.shape[0] >= 3:
            pw = torch.cdist(f0_norm, f0_norm)
            pw.fill_diagonal_(torch.inf)
            nn_dist = pw.amin(dim=1)
            cv = float((nn_dist.std(unbiased=False) / nn_dist.mean().clamp_min(1e-6)).item())
            uniformity = math.exp(-0.7 * cv)
        else:
            uniformity = 0.25
        coverage = 0.65 * active_ratio + 0.35 * uniformity
        return max(0.0, min(1.0, 1.0 - coverage))

    def landscape_fingerprint(self) -> dict[str, float]:
        """零成本提取当前真实档案的 5 维归一化问题景观指纹。"""

        train_x = self.surrogate.train_x
        train_y = self.surrogate.train_y
        loo_pred = self.surrogate.loo_predict() if (self.use_surrogate and train_x.shape[0] >= 8) else None
        funnel_r2 = (
            self.surrogate.separable_funnel_r2(self.lb, self.ub)
            if (self.use_surrogate and train_x.shape[0] >= 8)
            else 0.0
        )
        finite_fit = self.fit.detach()[torch.isfinite(self.fit).all(dim=1)]
        front0_y = None
        if finite_fit.shape[0] >= 4:
            fronts = _pareto_fronts(finite_fit)
            if fronts and fronts[0]:
                front0_y = finite_fit[fronts[0]]
        return extract_landscape_fingerprint(
            train_x=train_x,
            train_y=train_y,
            lb=self.lb,
            ub=self.ub,
            loo_mean=loo_pred,
            front0_y=front0_y,
            funnel_r2=funnel_r2,
        )

    def diagnostics_snapshot(self) -> ReliabilitySnapshot:
        """将 EvoX 内部演化、目标空间流形覆盖与代理可靠性状态转换为主 Agent 诊断快照。"""

        scale = (self.ub - self.lb).clamp_min(1e-8)
        # 均匀分布 [0, 1] 的理论标准差约为 0.2887，按此归一化使满覆盖均匀种群的缺失度接近 0
        normalized_std = ((self.pop.std(dim=0) / (0.29 * scale)).clamp(0.0, 1.0)).mean()
        diversity_deficit = (1.0 - normalized_std).clamp(0.0, 1.0)
        coverage_deficit = self._objective_coverage_deficit()
        stagnation = (self.no_improvement_steps.float() / 8.0).clamp(0.0, 1.0)
        remaining = 0
        if self.max_true_evaluations is not None:
            remaining = max(0, self.max_true_evaluations - int(self.true_eval_count.item()))
        return ReliabilitySnapshot(
            rank_reliability=float(self.last_rank_reliability.item()),
            calibration_error=float(self.last_calibration_error.item()),
            acquisition_error=float(self.last_acquisition_error.item()),
            stagnation=float(stagnation.item()),
            diversity_deficit=float(diversity_deficit.item()),
            coverage_deficit=float(coverage_deficit),
            hv_improvement=float(self.last_hv_improvement.item()),
            remaining_budget=remaining,
            landscape_fingerprint=self.landscape_fingerprint(),
        )

    def record_step(self) -> dict[str, torch.Tensor]:
        return {
            "true_eval_count": self.true_eval_count,
            "rank_reliability": self.last_rank_reliability,
            "calibration_error": self.last_calibration_error,
            "acquisition_error": self.last_acquisition_error,
        }


class BudgetedNSGA3(BudgetedNSGA2):
    """显式命名的预算型 NSGA-III 执行器。

    复用预算、代理和试运行实现，默认打开自适应参考方向环境选择。
    ``BudgetedNSGA2`` 继续保留，便于旧示例和旧断点读取。
    """

    def __init__(self, *args, selection_mode: str = "adaptive_nsga3", **kwargs) -> None:
        super().__init__(*args, selection_mode=selection_mode, **kwargs)
