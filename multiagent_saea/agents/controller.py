"""主-从多智能体诊断协同控制器（1 个主 Agent + 多个专职创新子 Agent）。

架构职责：
1. 主 Agent（Main Coordinator）：综合真实留一法/在线可靠性快照、多轨道历史收益和跨子智能体
   协同记忆，生成全局瓶颈归因、子智能体专属焦点指令（Directives）和初始信任权重分配。
2. 专职子 Agent 群（Specialist Sub-Agents）：
    - ``evolution``（演化参数子 Agent）：在 v41 中调节 SBX/PM 的连续参数；
   - ``population``（种群与参考流形子 Agent）：创新活跃流形参考方向重构与 PBI 生态位策略；
   - ``surrogate``（异构代理与采集子 Agent）：合成 GP + 线性趋势 RBF + ARD 异构代理集成模型
     以及多目标分解采集函数表达式。
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from .backend import AgentBackend, AgentRequest
from .rag import StateAwareRAG
from ..runtime.types import (
    AgentAction,
    CoordinatorPlan,
    DispatchDecision,
    LEGACY_DUAL_TRACKS,
    ReliabilitySnapshot,
    SPECIALIST_TRACKS,
    TRACKS,
)


class ReliabilityDispatcher:
    """依据搜索停滞、流形覆盖缺失和代理失真选择需要激活的专职轨道。"""

    def __init__(
        self,
        search_threshold: float = 0.6,
        surrogate_threshold: float = 0.6,
        population_threshold: float = 0.55,
        include_population_track: bool = False,
    ) -> None:
        if search_threshold < 0.0 or surrogate_threshold < 0.0 or population_threshold < 0.0:
            raise ValueError("diagnostic thresholds must be non-negative")
        self.search_threshold = float(search_threshold)
        self.surrogate_threshold = float(surrogate_threshold)
        self.population_threshold = float(population_threshold)
        self.include_population_track = bool(include_population_track)

    def decide(self, snapshot: ReliabilitySnapshot) -> DispatchDecision:
        search_score = snapshot.search_diagnostic()
        surrogate_score = snapshot.surrogate_diagnostic()
        population_score = snapshot.population_diagnostic()
        search_active = search_score >= self.search_threshold
        surrogate_active = surrogate_score >= self.surrogate_threshold
        population_active = self.include_population_track and (
            population_score >= self.population_threshold
        )

        active: list[str] = []
        if search_active:
            active.append("evolution")
        if population_active:
            active.append("population")
        if surrogate_active:
            active.append("surrogate")

        if len(active) >= 2:
            reason = "joint_bottleneck"
        elif active == ["evolution"]:
            reason = "search_bottleneck"
        elif active == ["population"]:
            reason = "manifold_bottleneck"
        elif active == ["surrogate"]:
            reason = "surrogate_bottleneck"
        else:
            reason = "continue_base_policy"

        return DispatchDecision(
            active_tracks=tuple(active),
            reason=reason,
            search_diagnostic=search_score,
            surrogate_diagnostic=surrogate_score,
            population_diagnostic=population_score,
        )


class UnifiedAgentController:
    """把两级质量感知 RAG、主 Agent 协同器与多专职子 Agent 后端连接起来。"""

    SKILLS = {
        "evolution": (
            "InventMutationOperator",
            "InventCrossoverOperator",
            "InventPopulationMechanism",
            "RebalanceArchive",
            "InventAcquisitionPolicy",
            "SynthesizeMutation",
            "SynthesizeCrossover",
        ),
        "population": (
            "InventPopulationMechanism",
            "RestructurePopulation",
            "RebalanceArchive",
        ),
        "surrogate": (
            "InventSurrogateHybrid",
            "SwitchSurrogateFamily",
            "AdjustTrainingWindow",
            "TuneInfillBalance",
            "IsolateAnomalousRegion",
            "InventTrustRegion",
            "SwitchAcquisitionMode",
        ),
    }

    PARAMETER_TUNING_SKILLS = {
        "evolution": (
            "SynthesizeMutation",
            "SynthesizeCrossover",
            "RebalanceArchive",
            "InventAcquisitionPolicy",
        ),
        "population": (
            "RebalanceArchive",
            "RestructurePopulation",
        ),
        "surrogate": (
            "AdjustTrainingWindow",
            "TuneInfillBalance",
            "InventTrustRegion",
            "SwitchAcquisitionMode",
        ),
    }

    def __init__(
        self,
        backend: AgentBackend,
        rag: StateAwareRAG,
        dispatcher: ReliabilityDispatcher | None = None,
        innovation_mode: str = "innovate",
        refresh_period: int = 1,
        arbiter_period: int = 1,
        adaptive_coordination: bool = True,
        budget_equalization: bool = False,
        specialist_tracks: tuple[str, ...] = LEGACY_DUAL_TRACKS,
        use_coordinator_agent: bool = False,
        structure_mode: str = "legacy_formula",
        allow_population_innovation: bool = True,
    ) -> None:
        if innovation_mode not in {"innovate", "parameter_tuning"}:
            raise ValueError("innovation_mode must be 'innovate' or 'parameter_tuning'")
        if refresh_period < 1:
            raise ValueError("refresh_period must be positive")
        if arbiter_period < 1:
            raise ValueError("arbiter_period must be positive")
        if not specialist_tracks or any(track not in TRACKS for track in specialist_tracks):
            raise ValueError(f"specialist_tracks must be a non-empty subset of {TRACKS}")
        if structure_mode not in {"legacy_formula", "reference_population", "dual_synthesis", "parameter_only"}:
            raise ValueError(
                "structure_mode must be 'legacy_formula', 'reference_population', 'dual_synthesis' or 'parameter_only'"
            )
        self.backend = backend
        self.rag = rag
        self.specialist_tracks = tuple(specialist_tracks)
        self.use_coordinator_agent = bool(use_coordinator_agent)
        if dispatcher is None:
            dispatcher = ReliabilityDispatcher(
                include_population_track=("population" in self.specialist_tracks)
            )
        self.dispatcher = dispatcher
        self.innovation_mode = innovation_mode
        self.structure_mode = structure_mode
        self.allow_population_innovation = bool(allow_population_innovation)
        self.refresh_period = int(refresh_period)
        self.arbiter_period = int(arbiter_period)
        self.adaptive_coordination = bool(adaptive_coordination)
        self.budget_equalization = bool(budget_equalization)
        self.last_decision: DispatchDecision | None = None
        self.last_actions: list[AgentAction] = []
        self.last_synergy_cases: list[dict] = []
        self.last_coordinator_plan: CoordinatorPlan | None = None
        self._proposal_count = 0
        self._last_refresh_count = 0
        self._last_refresh_tracks: tuple[str, ...] | None = None
        self._cached_actions: list[AgentAction] = []
        self._last_arbiter_key: tuple[tuple[str, str], ...] | None = None
        self.refresh_count = 0
        self.coordinator_call_count = 0
        self.effective_action_count = 0
        self.validation_action_count = 0
        self.arbiter_count = 0
        self.synergy_retrieval_count = 0
        self.online_memory_retrieval_count = 0
        self.memory_fusion_count = 0
        self.memory_retrieval_opportunity_count = 0
        self.request_slot_count = 0
        self.memory_parameter_change_count = 0
        self.coordinated_memory_retrieval_count = 0
        self.joint_dispatch_count = 0
        self.diagnostic_reallocation_count = 0
        self._track_trials = {track: 0 for track in TRACKS}
        self._track_accepts = {track: 0 for track in TRACKS}
        self._track_rewards = {track: 0.0 for track in TRACKS}
        self._track_memory_fusions = {track: 0 for track in TRACKS}
        self._track_joint_memory = {track: 0 for track in TRACKS}
        self._track_last_joint_quality = {track: 0.0 for track in TRACKS}

    @property
    def calls_per_refresh_slot(self) -> int:
        """返回等预算模式下每次刷新占用的统一 LLM 请求槽位数。"""

        return len(self.specialist_tracks) + (1 if self.use_coordinator_agent else 0)

    def raw_diagnostic_for_track(self, track: str, decision: DispatchDecision) -> float:
        if track == "evolution":
            return float(decision.search_diagnostic)
        if track == "population":
            return float(decision.population_diagnostic)
        if track == "surrogate":
            return float(decision.surrogate_diagnostic)
        return 0.5

    def adjusted_track_score(self, track: str, base_score: float) -> float:
        """把近期真实收益、主 Agent 计划权重与记忆支持融合到轨道优先级分数。"""

        score = max(0.0, min(1.0, float(base_score)))
        if self.last_coordinator_plan is not None and self.adaptive_coordination:
            plan_w = self.last_coordinator_plan.weight_for(track, default=score)
            score = 0.60 * score + 0.40 * plan_w
        if track not in self._track_trials:
            return score
        trials = self._track_trials[track]
        if trials <= 0:
            return score
        acceptance = self._track_accepts[track] / trials
        mean_reward = self._track_rewards[track] / trials
        fusion_rate = min(1.0, self._track_memory_fusions[track] / trials)
        joint_rate = min(1.0, self._track_joint_memory[track] / trials)
        joint_quality = max(0.0, min(1.0, self._track_last_joint_quality[track]))
        memory_bonus = (
            0.12 * max(0.0, mean_reward)
            + 0.04 * fusion_rate
            + 0.06 * joint_rate * joint_quality
            if mean_reward > 0.0
            else 0.0
        )
        adjusted = score * (0.72 + 0.28 * acceptance) + memory_bonus
        return max(0.0, min(1.0, adjusted))

    @staticmethod
    def _recommended_portfolio_quotas(
        snapshot: ReliabilitySnapshot,
        mode: str,
    ) -> tuple[float, float, float]:
        fp = snapshot.landscape_fingerprint or {}
        rugged = float(fp.get("ruggedness", snapshot.calibration_error))
        skew = float(fp.get("axis_skew", 0.0))
        degen = float(fp.get("manifold_degeneracy", 0.0))
        disc = float(fp.get("discontinuity", 0.0))
        progress = max(0.0, min(1.0, 1.0 - float(snapshot.remaining_budget) / 600.0))

        q_exp = 0.62 + 0.12 * progress
        q_man = 0.26 - 0.04 * progress
        q_esc = 0.12 - 0.08 * progress

        if max(skew, degen, disc) >= 0.45 or mode == "manifold_expansion":
            q_man += 0.08
            q_exp -= 0.06
            q_esc -= 0.02
        if rugged >= 0.55 or snapshot.calibration_error >= 0.45 or mode in {"surrogate_first", "convergence_escape"}:
            q_esc += 0.06
            q_exp -= 0.04
            q_man -= 0.02
        s = max(1e-8, q_exp + q_man + q_esc)
        return (round(q_exp / s, 4), round(q_man / s, 4), round(q_esc / s, 4))

    @classmethod
    def _analytic_fallback_plan(
        cls,
        snapshot: ReliabilitySnapshot,
        tracks: tuple[str, ...],
    ) -> CoordinatorPlan:
        raw = {
            "evolution": snapshot.search_diagnostic(),
            "population": snapshot.population_diagnostic(),
            "surrogate": snapshot.surrogate_diagnostic(),
        }
        ranked = tuple(sorted(tracks, key=lambda item: raw.get(item, 0.0), reverse=True))
        if raw["surrogate"] >= 0.48:
            mode = "surrogate_first"
        elif raw["population"] >= 0.45:
            mode = "manifold_expansion"
        elif snapshot.stagnation >= 0.45:
            mode = "convergence_escape"
        else:
            mode = "balanced_synergy"
        weights = {
            track: min(1.0, max(0.20, 0.30 + 0.70 * raw.get(track, 0.5)))
            for track in tracks
        }
        directives = {
            "surrogate": (
                "prioritize GP+Trend-RBF ARD hybrid calibration and decomposition acquisition"
                if raw["surrogate"] >= 0.42
                else "refine Kriging length_scale and PBI/EHVI uncertainty balance"
            ),
            "population": (
                "relocate idle simplex rays onto active Pareto manifold landmarks"
                if snapshot.coverage_deficit >= 0.38
                else "maintain uniform ASF/PBI niche spacing"
            ),
            "evolution": (
                "use conservative pbest manifold-tangent step while surrogate recalibrates"
                if mode == "surrogate_first"
                else "synthesize neighborhood pbest differential step aligned with reference-direction parents"
            ),
        }
        quotas = cls._recommended_portfolio_quotas(snapshot, mode)
        return CoordinatorPlan(
            priority_tracks=ranked,
            track_weights=weights,
            directives={k: v for k, v in directives.items() if k in tracks},
            coupling_mode=mode,
            reason=f"analytic_{mode}",
            portfolio_quotas=quotas,
        )

    @classmethod
    def _parse_coordinator_action(
        cls,
        action: AgentAction,
        snapshot: ReliabilitySnapshot,
        tracks: tuple[str, ...],
    ) -> CoordinatorPlan:
        fallback = cls._analytic_fallback_plan(snapshot, tracks)
        if action.skill_id == "ValidationGate":
            return fallback
        meta = dict(action.validation_plan)
        raw_weights = meta.get("track_weights", {})
        weights = dict(fallback.track_weights)
        if isinstance(raw_weights, dict):
            for track in tracks:
                if track in raw_weights:
                    try:
                        val = float(raw_weights[track])
                        if math.isfinite(val):
                            weights[track] = max(0.10, min(1.0, val))
                    except (TypeError, ValueError):
                        pass
        raw_directives = meta.get("directives", {})
        directives = dict(fallback.directives)
        if isinstance(raw_directives, dict):
            for track in tracks:
                text = str(raw_directives.get(track, "")).strip()
                if text:
                    directives[track] = text[:240]
        raw_priority = meta.get("priority_tracks", ())
        priority: list[str] = []
        if isinstance(raw_priority, (list, tuple)):
            for item in raw_priority:
                t_name = str(item).strip()
                if t_name in tracks and t_name not in priority:
                    priority.append(t_name)
        for track in fallback.priority_tracks:
            if track not in priority:
                priority.append(track)
        mode = str(meta.get("coupling_mode", fallback.coupling_mode)).strip() or fallback.coupling_mode
        quotas = fallback.portfolio_quotas
        raw_quotas = meta.get("portfolio_quotas")
        if isinstance(raw_quotas, (list, tuple)) and len(raw_quotas) == 3:
            try:
                q_vals = [max(0.05, float(q)) for q in raw_quotas]
                if all(math.isfinite(v) for v in q_vals) and sum(q_vals) > 1e-8:
                    s = sum(q_vals)
                    quotas = (round(q_vals[0] / s, 4), round(q_vals[1] / s, 4), round(q_vals[2] / s, 4))
            except (TypeError, ValueError):
                pass
        return CoordinatorPlan(
            priority_tracks=tuple(priority),
            track_weights=weights,
            directives=directives,
            coupling_mode=mode,
            reason=action.expected_effect or f"llm_{mode}",
            portfolio_quotas=quotas,
        )

    def propose(self, snapshot: ReliabilitySnapshot) -> tuple[DispatchDecision, list[AgentAction]]:
        decision = self.dispatcher.decide(snapshot)
        if not self.adaptive_coordination:
            decision = replace(
                decision,
                active_tracks=self.specialist_tracks,
                reason="fixed_dual_tracks" if len(self.specialist_tracks) == 2 else "fixed_flat_subagents",
            )
        self._proposal_count += 1
        request_tracks = (
            self.specialist_tracks
            if self.budget_equalization
            else decision.active_tracks
        )
        can_reuse = (
            (self._proposal_count - 1) % self.refresh_period != 0
            if self.budget_equalization
            else bool(self._cached_actions)
            and request_tracks == self._last_refresh_tracks
            and self._proposal_count - self._last_refresh_count < self.refresh_period
        )
        if can_reuse:
            self.last_decision = decision
            self.last_actions = [] if self.budget_equalization else list(self._cached_actions)
            self.last_synergy_cases = []
            return decision, []

        if not request_tracks:
            self.last_decision = decision
            self.last_actions = []
            self.last_synergy_cases = []
            return decision, []

        skills = (
            self.PARAMETER_TUNING_SKILLS
            if self.innovation_mode == "parameter_tuning"
            else self.SKILLS
        )
        # v41 把结构创新的唯一入口收束到 population 轨道，避免 evolution 轨道继续
        # 生成与参考方向重构竞争的公式。surrogate 仍可创新异构代理结构和采集权重。
        if self.structure_mode == "reference_population":
            skills = dict(skills)
            skills["evolution"] = self.PARAMETER_TUNING_SKILLS["evolution"]
            if not self.allow_population_innovation:
                skills["population"] = self.PARAMETER_TUNING_SKILLS["population"]

        # 步骤 1：跨子智能体二级协同记忆检索与主 Agent 全局协同规划
        coordinated_cases: tuple[dict[str, Any], ...] = ()
        coordinator_plan: CoordinatorPlan | None = None
        quarantined_fn = getattr(self.rag, "quarantined_hints", None)

        if self.use_coordinator_agent and self.adaptive_coordination:
            # 主 Agent 占用 1 个标准请求槽位与 1 次跨轨协同记忆检索机会
            self.memory_retrieval_opportunity_count += 1
            coordinated_cases = tuple(self.rag.retrieve_coordinated(snapshot, top_k=1))
            joint_keys = {
                str(case.get("synergy_key", ""))
                for case in coordinated_cases
                if isinstance(case, dict) and str(case.get("synergy_key", ""))
            }
            self.online_memory_retrieval_count += len(joint_keys)
            self.coordinated_memory_retrieval_count += len(joint_keys)

            coord_request = AgentRequest(
                track=request_tracks[0],
                snapshot=snapshot,
                retrieved_cases=coordinated_cases[:3],
                available_skills=("CoordinateSubAgents",),
                role="coordinator",
                focus="global_bottleneck_diagnosis_and_subagent_dispatch",
                innovation_mode=self.innovation_mode,
                structure_mode=self.structure_mode,
                load_skill_details=False,
            )
            self.request_slot_count += 1
            self.coordinator_call_count += 1
            coord_action = self.backend.generate(coord_request)
            if not coord_action.changes_policy and coord_action.skill_id == "ValidationGate":
                self.validation_action_count += 1
            coordinator_plan = self._parse_coordinator_action(coord_action, snapshot, request_tracks)
            self.last_coordinator_plan = coordinator_plan
            decision = replace(decision, coordinator_plan=coordinator_plan)
        elif (
            self.budget_equalization
            and self.adaptive_coordination
            and len(request_tracks) >= 2
        ):
            coordinated_cases = tuple(self.rag.retrieve_coordinated(snapshot, top_k=1))
            joint_keys = {
                str(case.get("synergy_key", ""))
                for case in coordinated_cases
                if isinstance(case, dict) and str(case.get("synergy_key", ""))
            }
            self.online_memory_retrieval_count += len(joint_keys)
            self.coordinated_memory_retrieval_count += len(joint_keys)
            coordinator_plan = self._analytic_fallback_plan(snapshot, request_tracks)
            self.last_coordinator_plan = coordinator_plan
            decision = replace(decision, coordinator_plan=coordinator_plan)
        else:
            self.last_coordinator_plan = None

        # w/o-Coordinator 在开启 use_coordinator_agent 的等预算协议下不使用主 Agent，
        # 将第 4 个请求槽位分配给无协调独立平铺子 Agent，确保 LLM 调用数和检索机会完全一致。
        subagent_tracks = list(request_tracks)
        if self.use_coordinator_agent and not self.adaptive_coordination and self.budget_equalization:
            extra_track = self.specialist_tracks[(self.refresh_count) % len(self.specialist_tracks)]
            subagent_tracks.append(extra_track)

        # 步骤 2：构建各专职子 Agent 请求并并发调用
        requests: list[AgentRequest] = []
        for track in subagent_tracks:
            self.memory_retrieval_opportunity_count += 1
            top_k = 1 if self.budget_equalization else self._rag_top_k(snapshot, track)
            cases = tuple(self.rag.retrieve(snapshot, track=track, top_k=top_k))
            self.online_memory_retrieval_count += sum(
                case.get("source") == "online"
                for case in cases
                if isinstance(case, dict)
            )
            if coordinated_cases and self.adaptive_coordination:
                own_joint_cases = tuple(
                    case
                    for case in coordinated_cases
                    if isinstance(case, dict)
                    and isinstance(case.get("action", {}), dict)
                    and case.get("action", {}).get("track") == track
                )
                selected_joint_cases = own_joint_cases[:1] or coordinated_cases[:1]
                cases = (*cases, *selected_joint_cases)
                if selected_joint_cases:
                    self._track_joint_memory[track] += 1
                    self._track_last_joint_quality[track] = max(
                        self._track_last_joint_quality[track],
                        max(float(case.get("retrieval_quality", 0.0)) for case in selected_joint_cases),
                    )
            directive = (
                coordinator_plan.directive_for(track)
                if coordinator_plan is not None and self.adaptive_coordination
                else ""
            )
            q_hints = (
                tuple(quarantined_fn(snapshot, track=track, limit=2))
                if callable(quarantined_fn)
                else ()
            )
            requests.append(
                AgentRequest(
                    track=track,
                    snapshot=snapshot,
                    retrieved_cases=cases,
                    available_skills=skills[track],
                    focus=directive,
                    innovation_mode=self.innovation_mode,
                    structure_mode=self.structure_mode,
                    load_skill_details=self._should_load_skill_details(snapshot, track),
                    quarantined_hints=q_hints,
                )
            )

        self.refresh_count += 1
        self.request_slot_count += len(requests)
        proposed_actions = self.backend.generate_batch(requests)
        if self.budget_equalization and [a.track for a in proposed_actions] != subagent_tracks:
            raise ValueError("Expected one response per specialist in request order")
        if self.innovation_mode == "parameter_tuning":
            proposed_actions = [
                self._strip_structural_innovation(action, request.snapshot)
                for action, request in zip(proposed_actions, requests)
            ]
        elif self.structure_mode == "reference_population":
            # 结构创新由 population 轨道负责。evolution 轨道即使收到旧模型或旧 RAG
            # 的公式，也必须在进入执行层前降级为连续参数动作。
            proposed_actions = [
                self._strip_structural_innovation(action, request.snapshot)
                if request.track == "population" and not self.allow_population_innovation
                else (
                    self._strip_formula_innovation(action)
                    if request.track == "evolution"
                    else action
                )
                for action, request in zip(proposed_actions, requests)
            ]

        actions: list[AgentAction] = []
        for action, request in zip(proposed_actions, requests):
            validated = action.validated()
            fused = self._fuse_quality_memory(validated, request) if validated.changes_policy else validated
            self.memory_fusion_count += int(fused != validated)
            self.memory_parameter_change_count += int(
                fused.parameters != validated.parameters
                or fused.acquisition_expression != validated.acquisition_expression
            )
            if fused != validated:
                self._track_memory_fusions[fused.track] += 1
            actions.append(fused)

        if self.adaptive_coordination and len(actions) > 1:
            actions = self._harmonize_coordinated_actions(actions, snapshot, coordinator_plan)

        if self.budget_equalization and self.adaptive_coordination and len(actions) > 1:
            self.joint_dispatch_count += 1
            scores = {
                track: self.adjusted_track_score(
                    track,
                    self.raw_diagnostic_for_track(track, decision),
                )
                for track in set(subagent_tracks)
            }
            actions.sort(key=lambda item: scores.get(item.track, 0.0))
            if max(scores.values()) - min(scores.values()) >= 0.05:
                self.diagnostic_reallocation_count += 1

        self.effective_action_count += sum(action.changes_policy for action in actions)
        self.validation_action_count += sum(not action.changes_policy for action in actions)
        self.last_synergy_cases = []
        if (
            not self.budget_equalization
            and self.adaptive_coordination
            and self.innovation_mode == "innovate"
            and len(actions) >= 2
            and len(set(decision.active_tracks)) >= 2
        ):
            skill_ids = [action.skill_id for action in actions]
            self.last_synergy_cases = self.rag.retrieve_synergy(snapshot, skill_ids, top_k=4)
            self.synergy_retrieval_count += len(self.last_synergy_cases)
            arbiter_key = tuple((action.skill_id, action.innovation_id) for action in actions)
            if (
                self.last_synergy_cases
                and arbiter_key != self._last_arbiter_key
                and (
                    self.arbiter_period == 1
                    or self._proposal_count % self.arbiter_period == 0
                )
            ):
                arbiter_request = AgentRequest(
                    track="evolution",
                    snapshot=snapshot,
                    retrieved_cases=tuple(self.last_synergy_cases),
                    available_skills=("QuerySynergyMemory", "SchedulePairedTrial"),
                    role="arbiter",
                    focus="joint_strategy_validation",
                    structure_mode=self.structure_mode,
                    load_skill_details=(self.innovation_mode == "innovate" and len(self.last_synergy_cases) >= 2),
                )
                arbiter_action = self.backend.generate(arbiter_request)
                if self.innovation_mode == "parameter_tuning":
                    arbiter_action = self._strip_formula_innovation(arbiter_action)
                actions.append(arbiter_action.validated())
                self._last_arbiter_key = arbiter_key
                self.arbiter_count += 1

        self.last_decision = decision
        self.last_actions = actions
        self._cached_actions = list(actions)
        self._last_refresh_count = self._proposal_count
        self._last_refresh_tracks = tuple(subagent_tracks)
        return decision, actions

    def _rag_top_k(self, snapshot: ReliabilitySnapshot, track: str) -> int:
        if self._should_load_skill_details(snapshot, track):
            return 2
        return 1

    def _should_load_skill_details(self, snapshot: ReliabilitySnapshot, track: str) -> bool:
        if self.innovation_mode != "innovate":
            return False
        if track == "evolution":
            threshold = self.dispatcher.search_threshold
            return snapshot.search_diagnostic() >= min(1.0, threshold + 0.15)
        if track == "population":
            threshold = self.dispatcher.population_threshold
            return snapshot.population_diagnostic() >= min(1.0, threshold + 0.15)
        if track == "surrogate":
            threshold = self.dispatcher.surrogate_threshold
            return snapshot.surrogate_diagnostic() >= min(1.0, threshold + 0.15)
        return False

    @staticmethod
    def _strip_formula_innovation(action: AgentAction) -> AgentAction:
        """兼容测试接口：剥离算子与采集公式结构创新。"""

        if (
            action.innovation_type == "parameter_tuning"
            and not action.operator_expression
            and not action.acquisition_expression
        ):
            return action
        return replace(
            action,
            innovation_id="",
            innovation_type="parameter_tuning",
            operator_expression="",
            acquisition_expression="",
            novelty_claim="",
            validation_plan={},
        )

    @classmethod
    def _strip_structural_innovation(
        cls,
        action: AgentAction,
        snapshot: ReliabilitySnapshot | None = None,
    ) -> AgentAction:
        """保证 w/o-Innovation 版本只调整基础模型与算子的连续超参数，不激活新模型族/流形重构/公式。"""

        stripped = cls._strip_formula_innovation(action)
        if not stripped.changes_policy:
            return stripped
        structural_keys = {
            "surrogate_family",
            "gp_weight",
            "trend_weight",
            "local_weight",
            "ard_strength",
            "ridge_noise",
            "selection_strategy",
            "reference_bias",
            "niche_penalty",
            "formula_mix_weight",
        }
        params = {k: v for k, v in stripped.parameters.items() if k not in structural_keys}
        if not params and snapshot is not None:
            if stripped.track == "evolution":
                params["mutation_probability"] = min(0.65, 0.18 + 0.25 * snapshot.stagnation)
            elif stripped.track == "population":
                params["offspring_multiplier"] = min(2.2, 1.2 + 0.6 * snapshot.coverage_deficit)
            else:
                params["uncertainty_weight"] = min(0.85, 0.42 + 0.30 * snapshot.acquisition_error)
        return replace(stripped, parameters=params).validated()

    @staticmethod
    def _harmonize_coordinated_actions(
        actions: list[AgentAction],
        snapshot: ReliabilitySnapshot,
        plan: CoordinatorPlan | None,
    ) -> list[AgentAction]:
        """主 Agent 跨子智能体探索-收敛耦合仲裁：消除多子智能体同时叠加高探索导致的收敛退化。"""

        policy_actions = [a for a in actions if a.changes_policy]
        if len(policy_actions) < 2:
            return actions

        budget_ratio = max(0.0, min(1.0, float(snapshot.remaining_budget) / 600.0))
        # 随剩余预算递减的总探索配额：早中期保留充足探索多样性，后期向 Pareto 前沿精细收敛
        max_joint_explore = min(
            1.55,
            0.88 + 0.55 * budget_ratio + 0.24 * float(snapshot.stagnation),
        )
        evo_exp = 0.35
        sur_unc = 0.45
        sur_nov = 0.35
        for act in policy_actions:
            if act.track == "evolution":
                evo_exp = float(
                    act.parameters.get(
                        "exploration_weight",
                        act.parameters.get("mutation_scale", evo_exp),
                    )
                )
            elif act.track == "surrogate":
                sur_unc = float(act.parameters.get("uncertainty_weight", sur_unc))
                sur_nov = float(act.parameters.get("novelty_weight", sur_nov))

        joint_sum = evo_exp + 0.65 * sur_unc + 0.55 * sur_nov
        scale_factor = min(1.0, max_joint_explore / max(joint_sum, 1e-6))
        coupling_mode = plan.coupling_mode if plan is not None else "balanced_synergy"

        harmonized: list[AgentAction] = []
        for act in actions:
            if not act.changes_policy:
                harmonized.append(act)
                continue
            params = dict(act.parameters)
            if act.track == "surrogate":
                if "uncertainty_weight" in params:
                    # 校准误差高或预算进入后期时，抑制盲目不确定性外推，依靠 GP+Trend 均值与生态位分解推进
                    cal_damp = 1.0 - 0.30 * float(snapshot.calibration_error)
                    params["uncertainty_weight"] = max(
                        0.15,
                        float(params["uncertainty_weight"]) * scale_factor * cal_damp,
                    )
                if "novelty_weight" in params:
                    params["novelty_weight"] = max(
                        0.15,
                        float(params["novelty_weight"]) * scale_factor,
                    )
                if budget_ratio <= 0.30 and "acquisition_mode" in params and snapshot.stagnation < 0.5:
                    if params["acquisition_mode"] in {"novelty", "lcb"}:
                        params["acquisition_mode"] = "pbi_lcb"
            elif act.track == "evolution":
                if "exploration_weight" in params:
                    params["exploration_weight"] = max(
                        0.18,
                        float(params["exploration_weight"]) * scale_factor,
                    )
                if coupling_mode == "surrogate_first" and "mutation_scale" in params:
                    params["mutation_scale"] = min(0.35, float(params["mutation_scale"]))
            elif act.track == "population":
                if "offspring_multiplier" in params:
                    if float(snapshot.calibration_error) >= 0.48:
                        # A1 跨智能体冲突仲裁：代理误差极高时适度钳制预筛倍率，避免过度筛向假局部前沿
                        params["offspring_multiplier"] = min(
                            2.0,
                            float(params["offspring_multiplier"]),
                        )
                    elif budget_ratio <= 0.30:
                        # 后期且代理可靠时适当提高廉价预筛倍率，让高精度异构代理更严格筛选收敛解
                        params["offspring_multiplier"] = min(
                            3.5,
                            max(float(params["offspring_multiplier"]), 2.2),
                        )
            harmonized.append(replace(act, parameters=params).validated())
        return harmonized

    @staticmethod
    def _fuse_quality_memory(action: AgentAction, request: AgentRequest) -> AgentAction:
        """把通过真实试运行验证的在线记忆与高质量匹配先验融合到当前子 Agent 策略。"""

        online_candidates = [
            case
            for case in request.retrieved_cases
            if isinstance(case, dict)
            and case.get("source") == "online"
            and bool(case.get("replay_eligible", False))
            and isinstance(case.get("action"), dict)
            and case.get("action", {}).get("track", action.track) == action.track
        ]
        if online_candidates:
            online_candidates.sort(
                key=lambda case: float(case.get("retrieval_quality", 0.0)),
                reverse=True,
            )
            case = online_candidates[0]
            quality = max(0.0, min(1.0, float(case.get("retrieval_quality", 0.0))))
            outcome = case.get("outcome", {})
            if not isinstance(outcome, dict):
                outcome = {}
            try:
                reward = float(outcome.get("strategy_reward", 0.0))
                hypervolume_gain = float(outcome.get("hypervolume_gain", 0.0))
                trial_gain = float(outcome.get("trial_gain", 0.0))
            except (TypeError, ValueError):
                return action
            if not math.isfinite(reward):
                return action
            reward = max(0.0, min(1.0, reward))
            verified_gain = 0.60 * max(0.0, hypervolume_gain) + 0.40 * max(0.0, trial_gain)
            if (
                quality < 0.58
                or reward < StateAwareRAG.ONLINE_MIN_REWARD
                or verified_gain < max(0.008, StateAwareRAG.ONLINE_MIN_VERIFIED_GAIN)
                or hypervolume_gain < max(0.004, StateAwareRAG.ONLINE_MIN_HYPERVOLUME_GAIN)
                or trial_gain < max(0.003, StateAwareRAG.ONLINE_MIN_TRIAL_GAIN)
            ):
                return action
            memory_action = case.get("action", {})
            if not isinstance(memory_action, dict):
                return action
            memory_parameters = memory_action.get("parameters", {})
            if not isinstance(memory_parameters, dict):
                return action

            maximum_weight = 0.28 if action.track in {"surrogate", "population"} else 0.18
            weight = min(maximum_weight, 0.08 + 0.28 * quality * max(0.25, reward))
            cur_budget = float(request.snapshot.remaining_budget)
            mem_state = case.get("state", {}) if isinstance(case.get("state"), dict) else {}
            mem_budget = max(1.0, float(mem_state.get("remaining_budget", cur_budget)))
            stage_decay = (
                max(0.55, min(1.0, 0.60 + 0.40 * (cur_budget / mem_budget)))
                if cur_budget < mem_budget
                else 1.0
            )
            explore_keys = {"exploration_weight", "uncertainty_weight", "novelty_weight", "mutation_scale", "mutation_probability"}
            parameters = dict(action.parameters)
            categorical_keys = {"acquisition_mode", "surrogate_family", "selection_strategy"}
            for name, memory_value in memory_parameters.items():
                if name in categorical_keys:
                    if request.innovation_mode != "innovate" and name != "acquisition_mode":
                        continue
                    if name not in parameters and weight >= 0.16:
                        parameters[name] = memory_value
                    continue
                if request.innovation_mode != "innovate" and name in {
                    "gp_weight",
                    "trend_weight",
                    "local_weight",
                    "ard_strength",
                    "ridge_noise",
                    "reference_bias",
                    "niche_penalty",
                }:
                    continue
                try:
                    memory_numeric = float(memory_value)
                except (TypeError, ValueError):
                    continue
                if name in explore_keys:
                    memory_numeric *= stage_decay
                if name in parameters:
                    try:
                        requested = float(parameters[name])
                    except (TypeError, ValueError):
                        continue
                    parameters[name] = (1.0 - weight) * requested + weight * memory_numeric
                elif weight >= 0.16:
                    parameters[name] = memory_numeric

            acq_expr = action.acquisition_expression
            if (
                action.track == "surrogate"
                and request.innovation_mode == "innovate"
                and not acq_expr
                and weight >= 0.18
            ):
                mem_acq = str(memory_action.get("acquisition_expression", "")).strip()
                if mem_acq:
                    acq_expr = mem_acq

            evidence_ids = tuple(action.evidence_ids)
            memory_id = str(memory_action.get("innovation_id", "")).strip()
            if memory_id and memory_id not in evidence_ids:
                evidence_ids = (*evidence_ids, memory_id)
            validation_plan = dict(action.validation_plan)
            validation_plan["quality_memory_weight"] = round(weight, 4)
            validation_plan["verified_memory_gain"] = round(verified_gain, 6)
            validation_plan["memory_hypervolume_gain"] = round(hypervolume_gain, 6)
            return replace(
                action,
                parameters=parameters,
                acquisition_expression=acq_expr,
                evidence_ids=evidence_ids,
                validation_plan=validation_plan,
            ).validated()

        # 冷启动景观原型锚定：仅以温和权重融合连续参数，严禁静态先验强行覆盖 LLM 已显式选择的离散模型族/策略
        if request.innovation_mode == "innovate":
            prior_candidates = [
                case
                for case in request.retrieved_cases
                if isinstance(case, dict)
                and case.get("source") == "prior"
                and float(case.get("retrieval_quality", 0.0)) >= 0.56
                and isinstance(case.get("action"), dict)
                and case.get("action", {}).get("track") == action.track
            ]
            if prior_candidates:
                prior_candidates.sort(
                    key=lambda item: float(item.get("retrieval_quality", 0.0)),
                    reverse=True,
                )
                prior_action = prior_candidates[0]["action"]
                prior_params = prior_action.get("parameters", {})
                if isinstance(prior_params, dict):
                    parameters = dict(action.parameters)
                    changed = False
                    prior_w = 0.18
                    for k, p_val in prior_params.items():
                        if k in {"surrogate_family", "selection_strategy", "acquisition_mode"}:
                            # 仅在当前动作未显式指定时补充先验推荐值，绝不覆盖 LLM/规则已选架构
                            if k not in parameters:
                                parameters[k] = p_val
                                changed = True
                            continue
                        try:
                            p_num = float(p_val)
                        except (TypeError, ValueError):
                            continue
                        if k in parameters:
                            cur_num = float(parameters[k])
                            blended = (1.0 - prior_w) * cur_num + prior_w * p_num
                            if abs(blended - cur_num) > 1e-6:
                                parameters[k] = blended
                                changed = True
                        else:
                            parameters[k] = p_num
                            changed = True
                    acq_expr = action.acquisition_expression
                    prior_acq = str(prior_action.get("acquisition_expression", "")).strip()
                    if (
                        action.track == "surrogate"
                        and request.structure_mode != "reference_population"
                        and prior_acq
                        and not acq_expr
                    ):
                        acq_expr = prior_acq
                        changed = True
                    if changed:
                        prior_id = str(prior_action.get("innovation_id", "")).strip()
                        ev_ids = tuple(action.evidence_ids)
                        if prior_id and prior_id not in ev_ids:
                            ev_ids = (*ev_ids, prior_id)
                        return replace(
                            action,
                            parameters=parameters,
                            acquisition_expression=acq_expr,
                            evidence_ids=ev_ids,
                        ).validated()

        return action

    def invalidate_actions(self, actions: list[AgentAction]) -> None:
        invalidator = getattr(self.backend, "invalidate_actions", None)
        if invalidator is not None:
            invalidator(actions)

    def record_actions(
        self,
        snapshot: ReliabilitySnapshot,
        actions: list[AgentAction],
        outcome: dict[str, Any],
    ) -> None:
        """把本轮多智能体联合策略及真实试运行结果写入两级 RAG 经验库。"""

        effective_actions = [action for action in actions if action.changes_policy]
        if not effective_actions:
            return

        def finite(value: Any, default: float) -> float:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return default
            return number if math.isfinite(number) else default

        hv_gain = finite(outcome.get("hv_gain_per_eval", 0.0), 0.0)
        hypervolume_gain = finite(outcome.get("hypervolume_gain", 0.0), 0.0)
        rank_reliability = finite(outcome.get("rank_reliability", 0.0), 0.0)
        calibration_error = finite(outcome.get("calibration_error", 1.0), 1.0)
        acquisition_error = finite(outcome.get("acquisition_error", 1.0), 1.0)
        hv_delta = finite(outcome.get("hv_improvement_delta", 0.0), 0.0)
        rank_delta = finite(outcome.get("rank_reliability_delta", 0.0), 0.0)
        trial_gain = finite(outcome.get("trial_gain", 0.0), 0.0)
        trial_status = str(outcome.get("policy_trial_status", "unverified"))
        reward = finite(
            outcome.get(
                "strategy_reward",
                0.35 * hypervolume_gain
                + 0.20 * hv_gain
                + 0.45 * rank_reliability
                - 0.20 * calibration_error
                - 0.20 * acquisition_error,
            ),
            0.0,
        )
        reward += 0.35 * hv_delta + 0.20 * rank_delta
        if trial_status == "rolled_back":
            reward = min(reward, -0.10)
        elif trial_status == "accepted":
            reward += 0.55 * max(trial_gain, hypervolume_gain)
        if not math.isfinite(reward):
            reward = 0.0

        enriched_outcome = dict(outcome)
        enriched_outcome["strategy_reward"] = reward
        enriched_outcome["hv_improvement_delta"] = hv_delta
        enriched_outcome["rank_reliability_delta"] = rank_delta
        enriched_outcome["trial_gain"] = trial_gain
        enriched_outcome["policy_trial_status"] = trial_status
        track_status = outcome.get("track_status", {})
        if not isinstance(track_status, dict):
            track_status = {}
        synergy_key = "+".join(sorted(item.skill_id for item in effective_actions))
        for action in effective_actions:
            track = action.track
            action_status = str(track_status.get(track, trial_status))
            if action_status not in {"accepted", "rolled_back"}:
                action_status = trial_status
            action_reward = reward
            if action_status == "rolled_back":
                action_reward = min(action_reward, -0.10)
            elif action_status == "accepted" and trial_status == "rolled_back":
                # 局部回滚中幸存的优质专职子 Agent 轨道保留正收益证据
                action_reward = max(0.02, 0.40 * max(0.01, hypervolume_gain + 0.02))
            self._track_trials[track] = self._track_trials.get(track, 0) + 1
            if action_status == "accepted":
                self._track_accepts[track] = self._track_accepts.get(track, 0) + 1
            self._track_rewards[track] = self._track_rewards.get(track, 0.0) + action_reward
            action_outcome = dict(enriched_outcome)
            action_outcome["strategy_reward"] = action_reward
            action_outcome["policy_trial_status"] = action_status
            action_outcome["track_status"] = {track: action_status}
            self.rag.add(
                state=snapshot,
                action=action,
                outcome=action_outcome,
                score=action_reward,
                synergy_key=synergy_key,
            )
