"""EvoX 工作流与主-从多智能体调度器之间的协同执行与验证层。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from evox.workflows import StdWorkflow

from ..agents.controller import UnifiedAgentController
from ..optimization.nsga2 import BudgetedNSGA2, TrialCheckpoint
from .types import AgentAction, DispatchDecision, ReliabilitySnapshot


@dataclass
class DispatchLog:
    decision: DispatchDecision
    actions: list[AgentAction] = field(default_factory=list)
    true_evaluation_count: int = 0
    trial_status: str = "no_action"
    trial_gain: float = 0.0
    objective_gain: float = 0.0
    hypervolume_gain: float = 0.0
    diagnostic_gain: float = 0.0
    trial_evaluations: int = 0


@dataclass
class _PolicyTrial:
    """一组新多智能体策略的短周期真实评估试运行状态。"""

    snapshot: ReliabilitySnapshot
    actions: list[AgentAction]
    previous_state: TrialCheckpoint
    start_evaluation_count: int
    required_evaluations: int
    baseline_objective: float
    objective_bounds: tuple[object, object] | None
    quality_reference: object | None
    baseline_hypervolume: float
    decision: DispatchDecision
    trust_rates: dict[str, float]
    preview_scores: dict[str, float]
    joint_member_indices: tuple[int, ...] = ()


class AdaptiveEvoXRunner:
    """在 EvoX step 之间触发主从多智能体调度、行为预验证和选择性回滚。"""

    def __init__(
        self,
        algorithm: BudgetedNSGA2,
        problem,
        controller: UnifiedAgentController,
        dispatch_interval: int = 5,
        monitor=None,
        device=None,
        trial_evaluations: int | None = None,
        trial_reject_threshold: float = 0.0,
        formula_trial_reject_threshold: float = 0.05,
        policy_update_rate: float = 0.5,
        enable_rollback: bool = True,
    ) -> None:
        if dispatch_interval < 1:
            raise ValueError("dispatch_interval must be positive")
        if trial_evaluations is not None and trial_evaluations < 1:
            raise ValueError("trial_evaluations must be positive when provided")
        if not math.isfinite(float(trial_reject_threshold)):
            raise ValueError("trial_reject_threshold must be finite")
        if not math.isfinite(float(formula_trial_reject_threshold)):
            raise ValueError("formula_trial_reject_threshold must be finite")
        if not math.isfinite(float(policy_update_rate)) or not 0.0 < float(policy_update_rate) <= 1.0:
            raise ValueError("policy_update_rate must be in (0, 1]")
        self.algorithm = algorithm
        self._source_algorithm = algorithm
        self.controller = controller
        self.dispatch_interval = int(dispatch_interval)
        default_trial_evaluations = int(getattr(algorithm, "exact_batch_size", 1))
        self.trial_evaluations = max(
            1,
            min(
                int(trial_evaluations or default_trial_evaluations),
                default_trial_evaluations,
            ),
        )
        self.trial_reject_threshold = float(trial_reject_threshold)
        self.formula_trial_reject_threshold = float(formula_trial_reject_threshold)
        self.policy_update_rate = float(policy_update_rate)
        self.enable_rollback = bool(enable_rollback)
        self.workflow = StdWorkflow(
            algorithm,
            problem,
            monitor=monitor,
            device=device,
        )
        self.algorithm = self.workflow.algorithm
        self.logs: list[DispatchLog] = []
        self._last_dispatch_count = 0
        self._active_trial: _PolicyTrial | None = None
        self.trial_count = 0
        self.accepted_trial_count = 0
        self.rollback_count = 0
        self.partial_rollback_count = 0
        self._preview_scores: dict[str, float] = {}
        self.trial_slot_evaluations: list[int] = []
        self.arbitration_trace: list[dict[str, object]] = []
        self.evidence_trace: list[dict[str, object]] = []

    def init(self) -> None:
        self.workflow.init_step()
        self._dispatch_if_needed(force=True)

    def step(self) -> None:
        try:
            self.workflow.step()
        except (ValueError, TypeError, RuntimeError) as exc:
            if not self._is_trial_execution_error(exc):
                raise
            self._close_trial_if_ready(force=True, error=str(exc))
            self.workflow.step()
        self._close_trial_if_ready()
        self._dispatch_if_needed(force=False)

    def run(self, steps: int) -> list[DispatchLog]:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.init()
        for _ in range(steps):
            self.step()
        self._close_trial_if_ready(force=True)
        self._sync_source_algorithm()
        return self.logs

    def _sync_source_algorithm(self) -> None:
        """把 EvoX 执行副本的最终状态完整同步回调用方持有的算法对象。"""

        source = self._source_algorithm
        execution = self.algorithm
        tensor_fields = (
            "pop",
            "fit",
            "rank",
            "dis",
            "true_eval_count",
            "step_count",
            "last_rank_reliability",
            "last_calibration_error",
            "last_acquisition_error",
            "last_hv_improvement",
            "no_improvement_steps",
            "_best_scalar",
        )
        for field_name in tensor_fields:
            value = getattr(execution, field_name)
            setattr(source, field_name, value.detach().clone())
        source.policy_state = replace(execution.policy_state)
        source._policy_anchor = replace(execution._policy_anchor)
        source._trial_baseline_policy = None
        source.formula_activation_attempts = int(execution.formula_activation_attempts)
        source.formula_effective_activations = int(execution.formula_effective_activations)
        source.formula_real_trial_evaluations = int(execution.formula_real_trial_evaluations)
        source._progress_origin = (
            None if execution._progress_origin is None else execution._progress_origin.detach().clone()
        )
        source._progress_span = (
            None if execution._progress_span is None else execution._progress_span.detach().clone()
        )
        source._progress_reference = (
            None if execution._progress_reference is None else execution._progress_reference.detach().clone()
        )
        source._progress_hypervolume = execution._progress_hypervolume
        source.population_restructure_attempts = int(execution.population_restructure_attempts)
        source.population_restructure_effective = int(execution.population_restructure_effective)
        source.reference_direction_parent_calls = int(execution.reference_direction_parent_calls)
        source.guided_offspring_evaluated = int(execution.guided_offspring_evaluated)
        source.loo_arbitration_calls = int(execution.loo_arbitration_calls)
        source.loo_model_rejections = int(execution.loo_model_rejections)
        source.portfolio_regime_steps = int(execution.portfolio_regime_steps)
        source.episodic_residual_rectifications = int(execution.episodic_residual_rectifications)
        source.episodic_transition_offspring = int(execution.episodic_transition_offspring)
        source._coordination_regime = str(execution._coordination_regime)
        source._portfolio_quotas = execution._portfolio_quotas
        source._trend_trust_scale = float(execution._trend_trust_scale)
        if getattr(execution, "use_episodic_memory", False):
            source.episodic_memory.restore(
                execution.episodic_memory.snapshot(),
                device=source.pop.device,
            )
        source.surrogate.train_x = execution.surrogate.train_x.detach().clone()
        source.surrogate.train_y = execution.surrogate.train_y.detach().clone()
        source.surrogate._invalidate_caches()
        source._sync_policy_state()

    def _dispatch_if_needed(self, force: bool) -> None:
        count = int(self.algorithm.true_eval_count.item())
        max_evaluations = getattr(self.algorithm, "max_true_evaluations", None)
        if max_evaluations is not None and count >= int(max_evaluations):
            self._close_trial_if_ready(force=True)
            return
        if not force and count - self._last_dispatch_count < self.dispatch_interval:
            return

        self._close_trial_if_ready(force=True)
        snapshot = self.algorithm.diagnostics_snapshot()
        decision, actions = self.controller.propose(snapshot)
        if actions:
            self.trial_slot_evaluations.append(count)
        else:
            self.logs.append(DispatchLog(decision=decision, true_evaluation_count=count))
            self._last_dispatch_count = count
            return

        previous_state = self.algorithm.snapshot_trial_state()
        quality_reference = self.algorithm.quality_reference()
        if quality_reference is not None:
            quality_reference = quality_reference.detach().clone()
        objective_bounds = self.algorithm.objective_bounds()
        if objective_bounds is not None:
            objective_bounds = tuple(item.detach().clone() for item in objective_bounds)
        baseline_hypervolume = self.algorithm.observed_hypervolume(quality_reference)
        trust_rates: dict[str, float] = {}
        self._preview_scores = self.algorithm.preview_action_scores(actions)

        # A1 主协调器合同下发与零成本留一法（LOO）反事实仲裁
        is_coordinated = bool(getattr(self.controller, "adaptive_coordination", False))
        if is_coordinated and decision.coordinator_plan is not None:
            plan = decision.coordinator_plan
            self.algorithm.set_coordination_contract(
                plan.coupling_mode,
                plan.portfolio_quotas,
            )

        applied_actions: list[AgentAction] = []
        allow_structural = getattr(self.controller, "innovation_mode", "innovate") == "innovate"
        for action in actions:
            trust_rate = self._action_trust_rate(action, decision)
            trust_rates[action.track] = trust_rate
            if action.track == "evolution" and action.innovation_type == "operator_synthesis":
                action = replace(
                    action,
                    parameters={
                        **dict(action.parameters),
                        "formula_mix_weight": max(
                            0.08,
                            min(0.38, 0.08 + 0.28 * trust_rate),
                        ),
                    },
                ).validated()
            if is_coordinated and action.track == "surrogate" and action.changes_policy:
                arbitrated, arb_info = self.algorithm.arbitrate_surrogate_action_loo(
                    action,
                    trust_rate=trust_rate,
                    allow_structural_candidates=allow_structural,
                )
                action = arbitrated
                self.arbitration_trace.append(
                    {
                        "evaluation_count": count,
                        **arb_info,
                    }
                )
            applied_actions.append(action)

        actions = applied_actions
        effective_actions = [action for action in actions if action.changes_policy]
        if effective_actions:
            incumbent = replace(self.algorithm.policy_state)
            # v45 严禁 5-arm 批分裂：整批 25 个真实评估点共享全局 Pareto 生态位排斥
            self.algorithm.begin_policy_trial(incumbent)
            for action in effective_actions:
                self.algorithm.apply_action(
                    action,
                    trust_rate=trust_rates.get(action.track, self.policy_update_rate),
                )
            self._active_trial = _PolicyTrial(
                snapshot=snapshot,
                actions=list(actions),
                previous_state=previous_state,
                start_evaluation_count=count,
                required_evaluations=self.trial_evaluations,
                baseline_objective=self.algorithm.observed_multiobjective_quality(objective_bounds),
                objective_bounds=objective_bounds,
                quality_reference=quality_reference,
                baseline_hypervolume=baseline_hypervolume,
                decision=decision,
                trust_rates=trust_rates,
                preview_scores=dict(self._preview_scores),
                joint_member_indices=(),
            )
            self.trial_count += 1
        self.logs.append(
            DispatchLog(
                decision=decision,
                actions=actions,
                true_evaluation_count=count,
                trial_status="pending" if effective_actions else "no_action",
            )
        )
        self._last_dispatch_count = count
        self._preview_scores = {}

    @staticmethod
    def _raw_track_diagnostic(track: str, decision: DispatchDecision) -> float:
        if track == "evolution":
            return max(0.0, float(decision.search_diagnostic))
        if track == "population":
            return max(0.0, float(decision.population_diagnostic))
        if track == "surrogate":
            return max(0.0, float(decision.surrogate_diagnostic))
        return 0.5

    def _action_trust_rate(
        self,
        action: AgentAction,
        decision: DispatchDecision,
    ) -> float:
        """按主 Agent 全局规划、瓶颈强度与代理行为预验证分配各专职子 Agent 信任度。"""

        if not getattr(self.controller, "adaptive_coordination", False):
            return self.policy_update_rate

        active_tracks = tuple(getattr(self.controller, "specialist_tracks", ("evolution", "surrogate")))
        if not getattr(self.controller, "budget_equalization", False) and len(set(decision.active_tracks)) < 2:
            return self.policy_update_rate
        if action.track not in {"evolution", "population", "surrogate"}:
            return self.policy_update_rate

        score_adjuster = getattr(self.controller, "adjusted_track_score", None)
        track_scores: dict[str, float] = {}
        for trk in set((*active_tracks, action.track)):
            raw = self._raw_track_diagnostic(trk, decision)
            adj = float(score_adjuster(trk, raw)) if callable(score_adjuster) else raw
            track_scores[trk] = max(0.0, adj)

        preview_score = float(self._preview_scores.get(action.track, 0.0))
        # preview_score < 0 表示行为预验证显示多目标分解损失下降（优于安全基线）
        score = max(0.0, track_scores[action.track] - 0.25 * max(-1.0, min(1.0, preview_score)))
        mean_score = max(1e-8, sum(track_scores.values()) / float(max(1, len(track_scores))))
        normalized_ratio = score / (2.0 * mean_score)

        if getattr(self.controller, "budget_equalization", False):
            rate = max(
                0.12,
                min(1.0, self.policy_update_rate * (0.45 + 1.30 * normalized_ratio)),
            )
        else:
            rate = max(
                0.10,
                min(1.0, self.policy_update_rate * (0.50 + normalized_ratio)),
            )

        if preview_score <= -0.015:
            rate = min(1.0, rate * 1.25 + 0.12)
        if preview_score >= 0.10:
            return min(rate, 0.10)
        if preview_score >= 0.04:
            return max(0.05, min(rate, self.policy_update_rate * 0.25))
        return rate

    @staticmethod
    def _diagnostic_quality(snapshot: ReliabilitySnapshot) -> float:
        hv_improvement = max(0.0, min(1.0, float(snapshot.hv_improvement)))
        return (
            0.25 * float(snapshot.rank_reliability)
            + 0.20 * (1.0 - float(snapshot.calibration_error))
            + 0.18 * (1.0 - float(snapshot.acquisition_error))
            + 0.15 * hv_improvement
            + 0.10 * (1.0 - float(snapshot.stagnation))
            + 0.05 * (1.0 - float(snapshot.diversity_deficit))
            + 0.07 * (1.0 - float(snapshot.coverage_deficit))
        )

    @classmethod
    def _trial_gain(
        cls,
        before: ReliabilitySnapshot,
        after: ReliabilitySnapshot,
    ) -> float:
        return cls._diagnostic_quality(after) - cls._diagnostic_quality(before)

    @staticmethod
    def _objective_gain(before: float, after: float) -> float:
        if not math.isfinite(before) or not math.isfinite(after):
            return 0.0
        scale = max(abs(float(before)), 1.0)
        return max(-1.0, min(1.0, (float(before) - float(after)) / scale))

    def _should_rollback(
        self,
        before: ReliabilitySnapshot,
        after: ReliabilitySnapshot,
        gain: float,
        objective_gain: float,
        hypervolume_gain: float,
        has_formula: bool = False,
        front_quality_gain: float = 0.0,
    ) -> bool:
        if (
            not math.isfinite(gain)
            or not math.isfinite(objective_gain)
            or not math.isfinite(hypervolume_gain)
            or objective_gain < -0.020
            or gain < (
                self.formula_trial_reject_threshold
                if has_formula
                else self.trial_reject_threshold * 0.35
            )
            or (has_formula and front_quality_gain < 0.0)
            or (has_formula and hypervolume_gain < 0.0)
            or hypervolume_gain < -0.008
        ):
            return True
        severe_regression = (
            float(after.rank_reliability) < float(before.rank_reliability) - 0.22
            or float(after.calibration_error) > float(before.calibration_error) + 0.22
            or float(after.acquisition_error) > float(before.acquisition_error) + 0.22
        )
        return severe_regression

    @staticmethod
    def _is_trial_execution_error(error: Exception) -> bool:
        message = str(error).lower()
        markers = (
            "operator expression",
            "acquisition expression",
            "could not be evaluated",
            "broadcastable to the offspring pool",
        )
        return any(marker in message for marker in markers)

    def _close_trial_if_ready(
        self,
        force: bool = False,
        error: str | None = None,
    ) -> bool:
        trial = self._active_trial
        if trial is None:
            return False
        current_count = int(self.algorithm.true_eval_count.item())
        evaluated = max(0, current_count - trial.start_evaluation_count)
        if evaluated == 0 and error is None:
            return False
        if not force and evaluated < trial.required_evaluations:
            return False

        before = trial.snapshot
        after = self.algorithm.diagnostics_snapshot()
        diagnostic_gain = self._trial_gain(before, after)
        scalar_gain = self._objective_gain(
            trial.baseline_objective,
            self.algorithm.observed_multiobjective_quality(trial.objective_bounds),
        )
        after_hypervolume = self.algorithm.observed_hypervolume(trial.quality_reference)
        if trial.baseline_hypervolume > 1e-12:
            hypervolume_gain = max(
                -1.0,
                min(
                    1.0,
                    (after_hypervolume - trial.baseline_hypervolume)
                    / trial.baseline_hypervolume,
                ),
            )
        else:
            hypervolume_gain = 0.0

        objective_gain = 0.60 * hypervolume_gain + 0.40 * scalar_gain
        gain = 0.78 * objective_gain + 0.22 * diagnostic_gain
        has_formula = any(
            action.innovation_type == "operator_synthesis"
            and bool(action.operator_expression)
            for action in trial.actions
        )
        would_rollback = error is not None or self._should_rollback(
            before,
            after,
            gain,
            objective_gain,
            hypervolume_gain,
            has_formula,
            scalar_gain,
        )
        rollback = would_rollback if (self.enable_rollback or error is not None) else False
        track_status = {action.track: "accepted" for action in trial.actions if action.changes_policy}
        track_rewards: dict[str, float] = {}
        track_hv_gains: dict[str, float] = {}
        action_status: dict[str, str] = {}
        action_rewards: dict[str, float] = {}
        action_hv_gains: dict[str, float] = {}
        evidence_trial_id = f"eval-{trial.start_evaluation_count}-{current_count}"
        joint_member_indices = tuple(trial.joint_member_indices)
        partial_preserved_tracks: list[str] = []

        if (
            rollback
            and error is None
            and getattr(self.controller, "adaptive_coordination", False)
            and getattr(self.controller, "budget_equalization", False)
            and len(track_status) >= 2
        ):
            score_adjuster = getattr(self.controller, "adjusted_track_score", None)
            scores = {}
            for trk in track_status:
                raw = self._raw_track_diagnostic(trk, trial.decision)
                scores[trk] = float(score_adjuster(trk, raw)) if callable(score_adjuster) else raw
            mean_diag = sum(scores.values()) / float(max(1, len(scores)))

            # 选择性局部回滚：保留行为预验证显著正向（preview < -0.005）或瓶颈主导且未退化的轨道
            for trk in sorted(track_status, key=lambda item: scores.get(item, 0.0), reverse=True):
                if trk == "evolution" and has_formula and (hypervolume_gain < 0.0 or scalar_gain < 0.0):
                    continue
                prev = float(trial.preview_scores.get(trk, 0.0))
                if prev <= -0.005 or (scores.get(trk, 0.0) >= mean_diag + 0.08 and prev <= 0.0):
                    partial_preserved_tracks.append(trk)

            # 至少需要隔离掉一条拖后腿轨道才构成局部回滚
            if 0 < len(partial_preserved_tracks) < len(track_status):
                keep_set = set(partial_preserved_tracks)
                keep_actions = [
                    action
                    for action in trial.actions
                    if action.changes_policy and action.track in keep_set
                ]
                try:
                    self.algorithm.rollback_policy_preserve_observations(trial.previous_state)
                    for action in keep_actions:
                        self.algorithm.apply_action(
                            action,
                            trust_rate=trial.trust_rates.get(action.track, self.policy_update_rate),
                        )
                    for track in track_status:
                        if track not in keep_set:
                            track_status[track] = "rolled_back"
                    self.partial_rollback_count += 1
                    rollback = True
                except (TypeError, ValueError, RuntimeError):
                    partial_preserved_tracks = []
                    self.algorithm.restore_trial_state(trial.previous_state)
                    for track in track_status:
                        track_status[track] = "rolled_back"
            else:
                partial_preserved_tracks = []

        status = (
            "rolled_back"
            if rollback
            else ("retained_no_rollback" if would_rollback else "accepted")
        )
        if rollback:
            if partial_preserved_tracks:
                pass
            elif error is None and evaluated > 0:
                self.algorithm.rollback_policy_preserve_observations(trial.previous_state)
            else:
                self.algorithm.restore_trial_state(trial.previous_state)
            invalidator = getattr(self.controller, "invalidate_actions", None)
            if invalidator is not None:
                keep_set = set(partial_preserved_tracks)
                invalidated_actions = [
                    action for action in trial.actions if action.track not in keep_set
                ]
                invalidator(invalidated_actions)
            self.rollback_count += 1
        else:
            self.accepted_trial_count += 1
            if hypervolume_gain >= 0.0:
                self.algorithm.promote_accepted_policy(blend=0.45)
        self.algorithm.end_policy_trial()

        outcome: dict[str, object] = {
            "hv_gain_per_eval": float(after.hv_improvement),
            "hv_improvement_delta": float(after.hv_improvement - before.hv_improvement),
            "rank_reliability": float(after.rank_reliability),
            "rank_reliability_delta": float(after.rank_reliability - before.rank_reliability),
            "calibration_error": float(after.calibration_error),
            "acquisition_error": float(after.acquisition_error),
            "trial_gain": float(gain),
            "objective_gain": float(objective_gain),
            "scalar_gain": float(scalar_gain),
            "front_quality_gain": float(scalar_gain),
            "hypervolume_gain": float(hypervolume_gain),
            "trial_hypervolume": float(after_hypervolume),
            "diagnostic_gain": float(diagnostic_gain),
            "trial_evaluations": evaluated,
            "policy_trial_status": status,
            "track_status": track_status,
            "track_rewards": track_rewards,
            "track_hv_gains": track_hv_gains,
            "action_status": action_status,
            "action_rewards": action_rewards,
            "action_hv_gains": action_hv_gains,
            "evidence_trial": False,
            "evidence_trial_id": evidence_trial_id,
            "joint_surplus": None,
            "joint_member_indices": list(joint_member_indices),
            "joint_member_count": len(joint_member_indices),
            "joint_trial_evaluations": 0,
            "joint_trial_status": "accepted" if not rollback else "rejected",
            "partial_preserved_track": "+".join(partial_preserved_tracks),
        }
        if error is not None:
            outcome["trial_error"] = str(error)[:512]
        self.controller.record_actions(before, trial.actions, outcome)

        if self.logs and self.logs[-1].trial_status == "pending":
            self.logs[-1].trial_status = status
            self.logs[-1].trial_gain = float(gain)
            self.logs[-1].objective_gain = float(objective_gain)
            self.logs[-1].hypervolume_gain = float(hypervolume_gain)
            self.logs[-1].diagnostic_gain = float(diagnostic_gain)
            self.logs[-1].trial_evaluations = evaluated
        self._active_trial = None
        return True
