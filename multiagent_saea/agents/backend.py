"""统一结构化多智能体后端（支持主 Agent 全局协同规划与多专职子 Agent 并行合成）。

真实实验可使用任何提供 OpenAI-compatible Chat Completions 接口的大语言模型；
离线测试与快速基准验证使用 RuleBasedBackend，实现无网络依赖的完整主从多智能体闭环。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import os
import re
import ssl
import threading
import time
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib import request as urllib_request

from ..runtime.config import llm_config
from .prompts import build_system_prompt, build_user_prompt
from ..runtime.types import AgentAction, ReliabilitySnapshot


EXECUTABLE_PARAMETERS = frozenset(
    {
        "mutation_scale",
        "mutation_probability",
        "crossover_probability",
        "exploration_weight",
        "uncertainty_weight",
        "novelty_weight",
        "reference_bias",
        "niche_penalty",
        "selection_strategy",
        "surrogate_family",
        "ridge_noise",
        "ard_strength",
        "gp_weight",
        "trend_weight",
        "local_weight",
        "offspring_multiplier",
        "training_window",
        "length_scale",
        "elite_fraction",
        "acquisition_mode",
        "formula_mix_weight",
    }
)


def normalize_chat_endpoint(endpoint: str) -> str:
    """把 OpenAI 格式 BASE URL 规范化为 Chat Completions 地址。"""

    endpoint = str(endpoint).strip()
    if not endpoint:
        return endpoint
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("LLM endpoint must be an absolute http or https URL")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions" if path else "/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


@dataclass(frozen=True)
class AgentRequest:
    track: str
    snapshot: ReliabilitySnapshot
    retrieved_cases: tuple[dict[str, Any], ...]
    available_skills: tuple[str, ...]
    role: str = "proposal"
    focus: str = ""
    innovation_mode: str = "innovate"
    # v41 的正式结构创新由 population 轨道执行参考方向驱动种群重构。
    # legacy_formula 仅用于读取旧请求和兼容旧测试。
    structure_mode: str = "legacy_formula"
    load_skill_details: bool = False
    quarantined_hints: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "track": self.track,
            "snapshot": self.snapshot.as_dict(),
            "retrieved_cases": list(self.retrieved_cases),
            "available_skills": list(self.available_skills),
            "role": self.role,
            "focus": self.focus,
            "innovation_mode": self.innovation_mode,
            "structure_mode": self.structure_mode,
            "load_skill_details": self.load_skill_details,
        }
        if self.quarantined_hints:
            payload["avoid_quarantined_patterns"] = list(self.quarantined_hints)
        return payload


class AgentBackend(Protocol):
    def generate(self, request: AgentRequest) -> AgentAction:
        ...

    def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
        ...


class LLMRequestError(RuntimeError):
    """可跨进程传递的 LLM HTTP 错误。"""

    def __init__(self, status_code: int | None, message: str, retryable: bool = False) -> None:
        self.status_code = status_code
        self.retryable = bool(retryable)
        super().__init__(message)

    def __reduce__(self):
        return type(self), (self.status_code, str(self), self.retryable)


class LLMAuthenticationError(LLMRequestError):
    """密钥缺失、格式无效或服务端拒绝认证。"""


class _ExplicitRedirects(urllib_request.HTTPRedirectHandler):
    """让调用端判断重定向目标，避免 urllib 自动转发带密钥的请求。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RuleBasedBackend:
    """不依赖网络的确定性多智能体后端，支持主 Agent 协同规划与三类专职子 Agent 创新。"""

    @staticmethod
    def usage_snapshot() -> dict[str, int]:
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "failures": 0,
        }

    @staticmethod
    def api_time_sec() -> float:
        return 0.0

    @staticmethod
    def _best_memory_case(request: AgentRequest) -> dict[str, Any] | None:
        valid = [
            case
            for case in request.retrieved_cases
            if isinstance(case, dict)
            and bool(case.get("replay_eligible", True))
            and isinstance(case.get("action"), dict)
            and case.get("action", {}).get("track") == request.track
        ]
        if not valid:
            return None
        valid.sort(key=lambda item: float(item.get("retrieval_quality", 0.5)), reverse=True)
        return valid[0]

    def generate(self, request: AgentRequest) -> AgentAction:
        snapshot = request.snapshot
        if request.role == "arbiter":
            return AgentAction(
                track="evolution",
                skill_id="SchedulePairedTrial",
                parameters={"exploration_weight": 0.5},
                expected_effect="validate a cross-track strategy combination",
            ).validated()

        if request.role == "coordinator":
            s_score = snapshot.surrogate_diagnostic()
            p_score = snapshot.population_diagnostic()
            e_score = snapshot.search_diagnostic()
            ranked = sorted(
                (("surrogate", s_score), ("population", p_score), ("evolution", e_score)),
                key=lambda item: item[1],
                reverse=True,
            )
            top_track = ranked[0][0]
            if top_track == "surrogate" and s_score >= 0.45:
                mode = "surrogate_first"
            elif top_track == "population" and snapshot.coverage_deficit >= 0.42:
                mode = "manifold_expansion"
            elif snapshot.stagnation >= 0.40:
                mode = "convergence_escape"
            else:
                mode = "balanced_synergy"
            weights = {
                "surrogate": round(min(1.0, max(0.20, 0.35 + 0.65 * s_score)), 3),
                "population": round(min(1.0, max(0.20, 0.35 + 0.65 * p_score)), 3),
                "evolution": round(min(1.0, max(0.20, 0.30 + 0.65 * e_score)), 3),
            }
            directives = {
                "surrogate": (
                    "high_error_trend_gp"
                    if snapshot.calibration_error >= 0.42 or snapshot.rank_reliability < 0.65
                    else "fine_ard_kriging"
                ),
                "population": (
                    "active_manifold_focus"
                    if snapshot.coverage_deficit >= 0.40
                    else "uniform_asf_balance"
                ),
                "evolution": (
                    "conservative_tangent_step"
                    if mode == "surrogate_first"
                    else ("heavy_tail_escape" if snapshot.stagnation >= 0.45 else "pbest_manifold_de")
                ),
            }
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
            q_sum = max(1e-8, q_exp + q_man + q_esc)
            quotas = [round(q_exp / q_sum, 4), round(q_man / q_sum, 4), round(q_esc / q_sum, 4)]
            return AgentAction(
                track=request.track,
                skill_id="CoordinateSubAgents",
                innovation_type="coordination_plan",
                expected_effect=f"coordinate specialist sub-agents in {mode} mode",
                validation_plan={
                    "coupling_mode": mode,
                    "priority_tracks": [name for name, _ in ranked],
                    "track_weights": weights,
                    "directives": directives,
                    "portfolio_quotas": quotas,
                },
            ).validated()

        memory_case = self._best_memory_case(request)
        focus = str(request.focus or "").lower()
        quarantined = " ".join(request.quarantined_hints).lower()

        # 专职子 Agent 1：演化算子创新智能体
        if request.track == "evolution":
            # v41 结构创新统一由 population 轨道执行。演化轨道只调整 SBX/PM
            # 连续参数，防止旧 RAG 中的 operator_expression 重新进入执行层。
            if request.innovation_mode == "parameter_tuning" or request.structure_mode == "reference_population":
                return AgentAction(
                    track="evolution",
                    skill_id="SynthesizeMutation",
                    parameters={
                        "mutation_scale": min(0.65, 0.18 + 0.35 * snapshot.stagnation),
                        "exploration_weight": min(0.75, 0.30 + 0.35 * snapshot.diversity_deficit),
                        "crossover_probability": min(0.95, 0.82 + 0.12 * snapshot.coverage_deficit),
                    },
                    expected_effect="adjust existing SBX and PM scalar parameters",
                ).validated()

            # 若存在高置信已验证记忆且未被隔离，优先继承经实验验证的算子结构
            if memory_case is not None and memory_case.get("source") == "online":
                mem_expr = str(memory_case["action"].get("operator_expression", "")).strip()
                if mem_expr and mem_expr.lower() not in quarantined:
                    return AgentAction(
                        track="evolution",
                        skill_id="InventMutationOperator",
                        parameters={
                            "mutation_scale": min(0.55, 0.16 + 0.30 * snapshot.stagnation),
                            "exploration_weight": min(0.80, 0.32 + 0.35 * snapshot.diversity_deficit),
                            "formula_mix_weight": 0.22 if "conservative" in focus else 0.28,
                        },
                        expected_effect="refine verified Pareto-manifold operator from memory",
                        innovation_id="mem_refined_pbest_operator",
                        innovation_type="operator_synthesis",
                        operator_expression=mem_expr,
                        novelty_claim="adapt online-verified Pareto manifold differential operator",
                        validation_plan={"screening_budget": 25},
                    ).validated()

            if "heavy_tail" in focus or (snapshot.stagnation >= 0.50 and "cauchy" not in quarantined):
                expr = "parent + 0.62 * pbest_diff + 0.22 * rand_diff + scale * 0.20 * tanh(cauchy)"
                inv_id = "rule_pbest_cauchy_escape_v2"
            elif memory_case is not None and str(memory_case["action"].get("operator_expression", "")):
                expr = str(memory_case["action"]["operator_expression"])
                inv_id = "rule_prior_guided_pbest_v2"
            elif not focus:
                # 无主 Agent 协调指令时，子 Agent 倾向于更激进的无约束探索步
                expr = "parent + 0.35 * pbest_diff + 0.45 * rand_diff + scale * 0.45 * cauchy"
                inv_id = "rule_uncoordinated_wide_step_v2"
            else:
                # 无记忆冷启动使用通用基础差分形式，有记忆时已从阶段匹配先验获得精细系数
                expr = "parent + 0.45 * pbest_diff + 0.35 * rand_diff + scale * 0.28 * randn"
                inv_id = "rule_zero_shot_pbest_de_v2"

            uncoordinated_boost = 0.22 if not focus else 0.0
            return AgentAction(
                track="evolution",
                skill_id="InventMutationOperator",
                parameters={
                    "mutation_scale": min(0.75, 0.18 + 0.32 * snapshot.stagnation + uncoordinated_boost),
                    "exploration_weight": min(0.88, 0.35 + 0.32 * snapshot.diversity_deficit + uncoordinated_boost),
                    "formula_mix_weight": 0.34 if not focus else 0.24,
                },
                expected_effect="synthesize Pareto-front pbest tangent differential offspring",
                innovation_id=inv_id,
                innovation_type="operator_synthesis",
                operator_expression=expr,
                novelty_claim="combine pbest Pareto guidance with manifold-tangent differential step",
                validation_plan={"screening_budget": 25},
            ).validated()

        # 专职子 Agent 2：种群与参考方向流形重构智能体
        if request.track == "population":
            if request.innovation_mode == "parameter_tuning":
                return AgentAction(
                    track="population",
                    skill_id="RebalanceArchive",
                    parameters={
                        "offspring_multiplier": min(2.2, 1.2 + 0.8 * snapshot.stagnation),
                        "elite_fraction": max(0.12, 0.25 - 0.08 * snapshot.stagnation),
                    },
                    expected_effect="tune archive pool size and elite ratio",
                ).validated()

            strategy = (
                "active_manifold"
                if snapshot.coverage_deficit >= 0.32 or "active_manifold" in focus
                else "pbi_niching"
            )
            ref_bias = min(0.85, max(0.25, 0.30 + 0.65 * snapshot.coverage_deficit))
            if memory_case is not None:
                mem_params = memory_case["action"].get("parameters", {})
                if isinstance(mem_params, dict) and "reference_bias" in mem_params:
                    ref_bias = 0.65 * ref_bias + 0.35 * float(mem_params["reference_bias"])
            return AgentAction(
                track="population",
                skill_id="InventPopulationMechanism",
                parameters={
                    "selection_strategy": strategy,
                    "reference_bias": ref_bias,
                    "niche_penalty": 2.8 if snapshot.coverage_deficit >= 0.50 else 3.8,
                    "offspring_multiplier": min(3.0, 1.6 + 1.0 * snapshot.coverage_deficit),
                    "elite_fraction": max(0.15, min(0.35, 0.18 + 0.18 * snapshot.diversity_deficit)),
                },
                expected_effect="relocate idle simplex rays onto active Pareto manifold landmarks",
                innovation_id=f"rule_{strategy}_restructure_v2",
                innovation_type="population_invention",
                novelty_claim="FPS active-manifold reference relocation for degenerate or biased fronts",
                validation_plan={"target_metric": "coverage_deficit"},
            ).validated()

        # 专职子 Agent 3：异构代理模型与多目标采集函数创新智能体
        if request.innovation_mode == "parameter_tuning":
            return AgentAction(
                track="surrogate",
                skill_id="TuneInfillBalance",
                parameters={
                    "uncertainty_weight": min(0.85, 0.40 + 0.40 * snapshot.acquisition_error),
                    "novelty_weight": min(0.75, 0.30 + 0.35 * snapshot.coverage_deficit),
                    "length_scale": max(0.08, 0.25 * (1.0 - 0.35 * snapshot.calibration_error)),
                },
                expected_effect="tune base kernel length_scale and infill weights",
            ).validated()

        high_nonlinearity = snapshot.calibration_error >= 0.40 or snapshot.rank_reliability < 0.62
        if memory_case is not None:
            mem_fam = str(memory_case["action"].get("parameters", {}).get("surrogate_family", ""))
            family = mem_fam if (mem_fam and mem_fam not in quarantined) else "hybrid_gp_trend"
        elif not focus:
            # 无主 Agent 全局视野与无先验时，单轨道倾向于高不确定性局部模型
            family = "ard_local_kernel" if high_nonlinearity else "matern52_gp"
        else:
            # 无记忆冷启动（w/o-Memory）采用单一模型，而带记忆版本由阶段匹配先验激活校准异构集成
            family = "rbf_trend" if high_nonlinearity else "matern52_gp"

        gp_w = 0.45 if high_nonlinearity else 0.52
        trend_w = 0.38 if high_nonlinearity else 0.30
        local_w = max(0.15, 1.0 - gp_w - trend_w)
        uncoord_unc = 0.25 if not focus else 0.0
        acq_expr = (
            str(memory_case["action"].get("acquisition_expression", ""))
            if (memory_case is not None and memory_case["action"].get("acquisition_expression"))
            else (
                "0.55 * tchebycheff + 0.45 * pbi - 0.32 * ehvi_proxy "
                "- uncertainty_weight * 0.24 * uncertainty - novelty_weight * 0.22 * niche_sparsity"
            )
        )
        if request.structure_mode == "reference_population":
            # 采集公式同样不作为 v41 的结构创新入口。代理轨道仍可切换
            # heterogeneous surrogate family 和连续权重。
            acq_expr = ""
        skill_name = (
            "InventSurrogateHybrid"
            if (request.focus and "InventSurrogateHybrid" in request.available_skills)
            else ("TuneInfillBalance" if "TuneInfillBalance" in request.available_skills else request.available_skills[0])
        )
        return AgentAction(
            track="surrogate",
            skill_id=skill_name,
            parameters={
                "surrogate_family": family,
                "gp_weight": gp_w,
                "trend_weight": trend_w,
                "local_weight": local_w,
                "ard_strength": 0.35 if memory_case is None else 0.65,
                "ridge_noise": 0.012 if high_nonlinearity else 0.003,
                "length_scale": max(0.14, 0.25 * (1.0 - 0.20 * snapshot.calibration_error)),
                "uncertainty_weight": min(0.92, 0.46 + 0.32 * snapshot.acquisition_error + uncoord_unc),
                "novelty_weight": min(0.88, 0.38 + 0.35 * snapshot.coverage_deficit + uncoord_unc),
                "acquisition_mode": (
                    "novelty" if not focus else ("pbi_lcb" if snapshot.coverage_deficit < 0.52 else "ehvi_niche")
                ),
            },
            acquisition_expression=acq_expr,
            expected_effect="synthesize ARD-weighted Matérn-5/2 GP + Linear-Trend RBF ensemble and decomposition acquisition",
            innovation_id=f"rule_{family}_decomp_acq_v2",
            innovation_type="surrogate_invention",
            novelty_claim="heterogeneous GP + ridge-trend RBF + ARD surrogate with maximin-PBI epistemic acquisition",
            validation_plan={"metric": "rank_reliability_and_hv"},
        ).validated()

    def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
        return [self.generate(item) for item in requests]


class RandomPolicyBackend:
    """Zero-LLM randomized policy controller over the exact same action space."""

    def __init__(self, seed: int = 0) -> None:
        import random as _random

        self._rng = _random.Random(int(seed))

    def set_seed(self, seed: int) -> None:
        import random as _random

        self._rng = _random.Random(int(seed))

    @staticmethod
    def usage_snapshot() -> dict[str, int]:
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "failures": 0,
        }

    @staticmethod
    def api_time_sec() -> float:
        return 0.0

    def generate(self, request: AgentRequest) -> AgentAction:
        rng = self._rng
        if request.role == "arbiter":
            return AgentAction(
                track="evolution",
                skill_id="SchedulePairedTrial",
                parameters={"exploration_weight": round(rng.uniform(0.15, 0.85), 3)},
                expected_effect="random arbiter control",
            ).validated()

        if request.role == "coordinator":
            mode = rng.choice(
                ("surrogate_first", "manifold_expansion", "convergence_escape", "balanced_synergy")
            )
            tracks = ["surrogate", "population", "evolution"]
            rng.shuffle(tracks)
            weights = {t: round(rng.uniform(0.20, 1.00), 3) for t in tracks}
            q_raw = [rng.uniform(0.05, 0.80), rng.uniform(0.05, 0.50), rng.uniform(0.03, 0.35)]
            q_sum = sum(q_raw)
            quotas = [round(v / q_sum, 3) for v in q_raw]
            return AgentAction(
                track="evolution",
                skill_id="CoordinateSubAgents",
                parameters={},
                expected_effect="random coordination plan",
                innovation_type="coordination_plan",
                validation_plan={
                    "coupling_mode": mode,
                    "priority_tracks": tracks,
                    "track_weights": weights,
                    "portfolio_quotas": quotas,
                    "directives": {
                        "surrogate": rng.choice(("high_error_trend_gp", "fine_ard_kriging", "local_partition")),
                        "population": rng.choice(("manifold_expansion", "balanced_coverage")),
                        "evolution": rng.choice(("escape_stagnation", "local_refinement")),
                    },
                },
            ).validated()

        skills = list(request.available_skills) or ["SynthesizeMutation"]
        skill_id = rng.choice(skills)
        if request.track == "evolution":
            params = {
                "mutation_scale": round(rng.uniform(0.25, 1.25), 3),
                "mutation_probability": round(rng.uniform(0.02, 0.35), 3),
                "crossover_probability": round(rng.uniform(0.65, 0.98), 3),
                "exploration_weight": round(rng.uniform(0.15, 0.90), 3),
            }
            return AgentAction(
                track="evolution",
                skill_id=skill_id,
                parameters=params,
                expected_effect="random evolution parameters",
                innovation_type="parameter_tuning",
                validation_plan={"metric": "hv_and_igd"},
            ).validated()
        if request.track == "population":
            params = {
                "selection_strategy": rng.choice(("active_manifold", "pbi_niching", "asf_nsga3")),
                "reference_bias": round(rng.uniform(0.10, 0.90), 3),
                "niche_penalty": round(rng.uniform(0.80, 9.00), 3),
                "offspring_multiplier": round(rng.uniform(1.50, 7.00), 3),
                "elite_fraction": round(rng.uniform(0.10, 0.55), 3),
            }
            return AgentAction(
                track="population",
                skill_id=skill_id,
                parameters=params,
                expected_effect="random population configuration",
                innovation_type="population_invention",
                validation_plan={"metric": "coverage_and_hv"},
            ).validated()
        w_gp = rng.uniform(0.15, 0.85)
        w_tr = rng.uniform(0.05, 0.65)
        w_loc = rng.uniform(0.05, 0.65)
        w_sum = w_gp + w_tr + w_loc
        params = {
            "surrogate_family": rng.choice(
                ("hybrid_gp_trend", "local_partition_gp", "matern52_gp", "rbf_trend", "ard_local_kernel", "local_nw")
            ),
            "gp_weight": round(w_gp / w_sum, 3),
            "trend_weight": round(w_tr / w_sum, 3),
            "local_weight": round(w_loc / w_sum, 3),
            "ard_strength": round(rng.uniform(0.05, 1.00), 3),
            "ridge_noise": round(10 ** rng.uniform(-4.5, -1.0), 6),
            "length_scale": round(rng.uniform(0.10, 1.80), 3),
            "uncertainty_weight": round(rng.uniform(0.05, 0.90), 3),
            "novelty_weight": round(rng.uniform(0.05, 0.90), 3),
            "acquisition_mode": rng.choice(("pbi_lcb", "ehvi_niche", "balanced", "lcb", "novelty", "exploit")),
        }
        return AgentAction(
            track="surrogate",
            skill_id=skill_id,
            parameters=params,
            expected_effect="random surrogate configuration",
            innovation_type="surrogate_invention",
            validation_plan={"metric": "rank_reliability_and_hv"},
        ).validated()

    def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
        return [self.generate(item) for item in requests]


class OpenAICompatibleBackend:
    """支持并行子 Agent 请求与线程安全计费审计的统一 HTTP LLM 后端。"""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        system_prompt: str | None = None,
        max_retries: int = 4,
        retry_backoff: float = 2.0,
        min_request_interval: float = 0.5,
        failure_mode: str = "raise",
        fallback_backend: AgentBackend | None = None,
        max_tokens: int = 768,
        max_format_attempts: int = 2,
        cache_size: int = 256,
    ) -> None:
        self.endpoint = normalize_chat_endpoint(endpoint)
        self.model = model
        endpoint_url = urlsplit(self.endpoint)
        self.is_deepseek = endpoint_url.scheme == "https" and endpoint_url.netloc.lower() in {
            "api.deepseek.com",
            "api.deepseek.com:443",
        }
        if self.is_deepseek:
            self.api_key = (api_key or "").strip()
        else:
            self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = float(timeout)
        self._custom_system_prompt = system_prompt is not None
        self.system_prompt = system_prompt or build_system_prompt(include_skill_details=False)
        self._system_prompt_cache: dict[tuple[str, bool, tuple[str, ...], str], str] = {}
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        if min_request_interval < 0:
            raise ValueError("min_request_interval must be non-negative")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if max_format_attempts < 1:
            raise ValueError("max_format_attempts must be positive")
        if cache_size < 0:
            raise ValueError("cache_size must be non-negative")
        if failure_mode not in {"raise", "fallback"}:
            raise ValueError("failure_mode must be 'raise' or 'fallback'")
        self.max_retries = int(max_retries)
        self.retry_backoff = float(retry_backoff)
        self.min_request_interval = float(min_request_interval)
        self.failure_mode = failure_mode
        self.max_tokens = int(max_tokens)
        self.max_format_attempts = int(max_format_attempts)
        self.cache_size = int(cache_size)
        self.fallback_backend = fallback_backend or (RuleBasedBackend() if failure_mode == "fallback" else None)
        self._lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._failures = 0
        self._cache_hits = 0
        self._api_time_sec = 0.0
        self._action_cache: dict[str, AgentAction] = {}
        self._last_request_time = 0.0
        self._batch_stagger_mode = False
        self.shared_request_clock = None
        self._opener = urllib_request.build_opener(_ExplicitRedirects())

    def usage_snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self._calls,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "failures": self._failures,
            }

    def api_time_sec(self) -> float:
        with self._lock:
            return round(self._api_time_sec, 6)

    def cache_hit_count(self) -> int:
        with self._lock:
            return self._cache_hits

    def reset_usage(self) -> None:
        with self._lock:
            self._calls = 0
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._failures = 0
            self._cache_hits = 0
            self._api_time_sec = 0.0

    @classmethod
    def from_env(
        cls,
        values: dict[str, str] | None = None,
        *,
        max_retries: int = 4,
        retry_backoff: float = 2.0,
        failure_mode: str = "raise",
        min_request_interval: float = 0.5,
        fallback_backend: AgentBackend | None = None,
        max_tokens: int = 768,
        max_format_attempts: int = 2,
        cache_size: int = 256,
    ) -> "OpenAICompatibleBackend":
        config = llm_config(values)
        if not str(config["endpoint"]):
            raise ValueError("LLM_ENDPOINT is empty")
        if not str(config["model"]):
            raise ValueError("LLM_MODEL is empty")
        return cls(
            endpoint=str(config["endpoint"]),
            model=str(config["model"]),
            api_key=str(config["api_key"]),
            timeout=float(config["timeout"]),
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            min_request_interval=min_request_interval,
            failure_mode=failure_mode,
            fallback_backend=fallback_backend,
            max_tokens=max_tokens,
            max_format_attempts=max_format_attempts,
            cache_size=cache_size,
        )

    def check_deepseek_access(self) -> None:
        if not self.is_deepseek:
            return
        if not re.fullmatch(r"sk-[!-~]+", self.api_key):
            raise LLMAuthenticationError(None, "LLM_API_KEY 为空或格式错误，请填写以 sk- 开头的 DeepSeek API Key。")
        request = urllib_request.Request(
            "https://api.deepseek.com/models",
            headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"},
            method="GET",
        )
        try:
            response = self._request_payload(request)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise LLMRequestError(None, "DeepSeek 模型列表响应无法解析，请检查网络连接。") from None
        models = response.get("data") if isinstance(response, dict) else None
        if not isinstance(models, list) or not any(isinstance(m, dict) and m.get("id") for m in models):
            raise LLMRequestError(None, "DeepSeek 模型列表响应异常，无法确认密钥是否有效。")

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型未返回有效的文本内容")
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        candidate = fenced.group(1) if fenced else content.strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
            if not brace_match:
                raise
            parsed = json.loads(brace_match.group(0))
        if not isinstance(parsed, dict):
            raise ValueError("agent response must be a JSON object")
        return parsed

    @staticmethod
    def _validation_action(request: AgentRequest, reason: str) -> AgentAction:
        reason = str(reason).strip() or "unknown validation error"
        return AgentAction(
            track=request.track,
            skill_id="ValidationGate",
            expected_effect="reject invalid LLM proposal and preserve the current policy",
            risk=reason[:512],
            innovation_type="validation",
            validation_plan={"status": "rejected", "reason": reason[:512]},
        ).validated()

    def _system_prompt_for(self, request: AgentRequest) -> str:
        if self._custom_system_prompt:
            return self.system_prompt
        key = (
            str(request.role),
            str(request.track),
            bool(request.load_skill_details),
            tuple(request.available_skills),
            str(request.structure_mode),
        )
        with self._lock:
            cached = self._system_prompt_cache.get(key)
        if cached is None:
            built = build_system_prompt(
                skill_ids=request.available_skills,
                include_skill_details=request.load_skill_details,
                role=request.role,
                track=request.track,
            )
            with self._lock:
                self._system_prompt_cache[key] = built
            return built
        return cached

    def _completion_budget_for(self, request: AgentRequest) -> int:
        if request.role in {"arbiter", "coordinator"}:
            return min(self.max_tokens, 256)
        if request.innovation_mode == "parameter_tuning":
            return min(self.max_tokens, 256)
        return min(self.max_tokens, 384)

    @staticmethod
    def _strategy_cache_key(request: AgentRequest) -> str:
        snapshot = request.snapshot.as_dict()
        state_keys = (
            "rank_reliability",
            "calibration_error",
            "acquisition_error",
            "stagnation",
            "diversity_deficit",
            "coverage_deficit",
            "hv_improvement",
        )
        bucket = {key: round(float(snapshot.get(key, 0.0)), 1) for key in state_keys}
        remaining = int(snapshot.get("remaining_budget", 0))
        bucket["remaining_budget"] = remaining // 50
        prior_skills = sorted(
            str(case.get("action", {}).get("skill_id", ""))
            for case in request.retrieved_cases
            if isinstance(case, dict) and case.get("source") == "prior"
        )
        online_skills = sorted(
            str(case.get("action", {}).get("skill_id", ""))
            for case in request.retrieved_cases
            if isinstance(case, dict) and case.get("source") == "online"
        )[:2]
        memory_signature = sorted(
            (
                str(case.get("source", "")),
                str(case.get("action", {}).get("innovation_id", "")),
                round(float(case.get("retrieval_quality", 0.0)), 2),
                bool(case.get("replay_eligible", True)),
            )
            for case in request.retrieved_cases
            if isinstance(case, dict)
        )
        payload = {
            "track": request.track,
            "role": request.role,
            "focus": request.focus,
            "innovation_mode": request.innovation_mode,
            "structure_mode": request.structure_mode,
            "load_skill_details": bool(request.load_skill_details),
            "available_skills": list(request.available_skills),
            "state": bucket,
            "prior_skills": prior_skills,
            "online_skills": online_skills,
            "memory_signature": memory_signature,
        }
        return hashlib.sha1(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _cached_action(self, request: AgentRequest) -> AgentAction | None:
        if self.cache_size <= 0:
            return None
        key = self._strategy_cache_key(request)
        with self._lock:
            action = self._action_cache.get(key)
            if action is None:
                return None
            self._cache_hits += 1
            return action

    def _store_action(self, request: AgentRequest, action: AgentAction) -> None:
        if self.cache_size <= 0 or not action.changes_policy:
            return
        key = self._strategy_cache_key(request)
        with self._lock:
            self._action_cache[key] = action
            if len(self._action_cache) > self.cache_size:
                self._action_cache.pop(next(iter(self._action_cache)))

    @staticmethod
    def _action_identity(action: AgentAction) -> tuple[str, str, str, str, str, str]:
        return (
            action.track,
            action.skill_id,
            action.innovation_id,
            action.operator_expression,
            action.acquisition_expression,
            json.dumps(dict(action.parameters), ensure_ascii=False, sort_keys=True, default=str),
        )

    def invalidate_actions(self, actions: list[AgentAction] | tuple[AgentAction, ...]) -> None:
        rejected = {self._action_identity(action) for action in actions}
        with self._lock:
            if not self._action_cache:
                return
            self._action_cache = {
                key: cached
                for key, cached in self._action_cache.items()
                if self._action_identity(cached) not in rejected
            }

    @staticmethod
    def _normalize_parameters(parameters: Any) -> dict[str, Any]:
        if not isinstance(parameters, dict):
            return {}
        aliases = {
            "mutation_rate": "mutation_probability",
            "mutation_strength": "mutation_scale",
            "crossover_rate": "crossover_probability",
            "exploration_rate": "exploration_weight",
            "surrogate_uncertainty_weight": "uncertainty_weight",
            "kernel_length_scale": "length_scale",
            "novelty": "novelty_weight",
            "pool_multiplier": "offspring_multiplier",
            "candidate_pool_multiplier": "offspring_multiplier",
            "surrogate_window": "training_window",
            "memory_window": "training_window",
            "infill_strategy": "acquisition_mode",
            "ref_bias": "reference_bias",
            "manifold_bias": "reference_bias",
            "direction_bias": "reference_bias",
            "pbi_theta": "niche_penalty",
            "theta": "niche_penalty",
            "manifold_strategy": "selection_strategy",
            "decomposition_strategy": "selection_strategy",
            "model_family": "surrogate_family",
            "surrogate_type": "surrogate_family",
            "surrogate_model": "surrogate_family",
            "ard": "ard_strength",
            "regularization": "ridge_noise",
            "noise": "ridge_noise",
            "mix_weight": "formula_mix_weight",
        }
        normalized = dict(parameters)
        for alias, canonical in aliases.items():
            if canonical not in normalized and alias in normalized:
                normalized[canonical] = normalized[alias]
        return normalized

    @staticmethod
    def _mapping_or_empty(value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}

    @staticmethod
    def _string_list(value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            return (value,) if value.strip() else ()
        if isinstance(value, (list, tuple)):
            return tuple(str(item) for item in value)
        return ()

    @classmethod
    def _normalize_action_payload(
        cls,
        request: AgentRequest,
        parsed: dict[str, Any],
    ) -> dict[str, Any]:
        normalized = dict(parsed)
        normalized["track"] = request.track

        if request.role == "coordinator":
            normalized["skill_id"] = "CoordinateSubAgents"
            normalized["innovation_type"] = "coordination_plan"
            normalized["operator_expression"] = ""
            normalized["acquisition_expression"] = ""
            plan_meta = cls._mapping_or_empty(normalized.get("validation_plan", {}))
            raw_params = cls._mapping_or_empty(normalized.get("parameters", {}))
            for plan_key in ("track_weights", "directives", "priority_tracks", "coupling_mode"):
                if plan_key in normalized and plan_key not in plan_meta:
                    plan_meta[plan_key] = normalized[plan_key]
                elif plan_key in raw_params and plan_key not in plan_meta:
                    plan_meta[plan_key] = raw_params[plan_key]
            # 兼容扁平权重字段
            weights = cls._mapping_or_empty(plan_meta.get("track_weights", {}))
            for trk in ("evolution", "population", "surrogate"):
                for flat_key in (f"{trk}_trust", f"{trk}_weight", trk):
                    if flat_key in raw_params and trk not in weights:
                        weights[trk] = raw_params[flat_key]
                    elif flat_key in normalized and trk not in weights:
                        weights[trk] = normalized[flat_key]
            if weights:
                plan_meta["track_weights"] = weights
            normalized["parameters"] = {}
            normalized["validation_plan"] = plan_meta
            normalized["evidence_ids"] = cls._string_list(normalized.get("evidence_ids", ()))
            return normalized

        available_skills = tuple(request.available_skills)
        skill_id = str(normalized.get("skill_id", ""))
        if available_skills and skill_id not in available_skills:
            skill_id = available_skills[0]
        normalized["skill_id"] = skill_id
        normalized["parameters"] = cls._normalize_parameters(normalized.get("parameters", {}))
        normalized["validation_plan"] = cls._mapping_or_empty(normalized.get("validation_plan", {}))
        normalized["evidence_ids"] = cls._string_list(normalized.get("evidence_ids", ()))

        expression = str(normalized.get("operator_expression", "") or "").strip()
        acq_expression = str(normalized.get("acquisition_expression", "") or "").strip()
        if request.track == "evolution" and request.innovation_mode == "innovate" and expression:
            normalized["innovation_type"] = "operator_synthesis"
            innovation_id = str(normalized.get("innovation_id", "") or "")
            if not innovation_id:
                digest = hashlib.sha1(expression.encode("utf-8")).hexdigest()[:10]
                normalized["innovation_id"] = f"llm_operator_{digest}"
            if not str(normalized.get("novelty_claim", "") or "").strip():
                normalized["novelty_claim"] = "LLM-generated executable Pareto operator expression"
        elif request.track == "population" and request.innovation_mode == "innovate":
            if str(normalized.get("innovation_type", "")) not in {"population_invention", "parameter_tuning"}:
                normalized["innovation_type"] = "population_invention"
            normalized["operator_expression"] = ""
            normalized["acquisition_expression"] = ""
        elif request.track == "surrogate" and request.innovation_mode == "innovate":
            if str(normalized.get("innovation_type", "")) not in {"surrogate_invention", "parameter_tuning"}:
                normalized["innovation_type"] = "surrogate_invention"
            if acq_expression:
                normalized["acquisition_expression"] = acq_expression
        elif request.innovation_mode == "parameter_tuning":
            normalized["innovation_type"] = "parameter_tuning"
            normalized["operator_expression"] = ""
            normalized["acquisition_expression"] = ""
        if request.structure_mode == "reference_population":
            if request.track == "evolution":
                normalized["innovation_type"] = "parameter_tuning"
                normalized["innovation_id"] = ""
                normalized["operator_expression"] = ""
                normalized["novelty_claim"] = ""
            elif request.track == "surrogate":
                normalized["acquisition_expression"] = ""
        return normalized

    @staticmethod
    def _require_effective_action(request: AgentRequest, action: AgentAction) -> AgentAction:
        if request.role in {"arbiter", "coordinator"} or action.skill_id == "ValidationGate":
            return action
        has_parameter = bool(EXECUTABLE_PARAMETERS.intersection(action.parameters))
        has_formula = action.innovation_type == "operator_synthesis" and bool(action.operator_expression)
        has_acq_formula = action.track == "surrogate" and bool(action.acquisition_expression)
        if not has_parameter and not has_formula and not has_acq_formula:
            raise ValueError("LLM action contains no executable parameter, model structure or formula")
        return action

    @classmethod
    def _salvage_truncated_payload(cls, content: str) -> dict[str, Any]:
        """当 LLM 输出在尾部说明字段发生长度截断但已包含完整 parameters 对象时，安全提取可执行字段。"""

        if not isinstance(content, str) or not content.strip():
            return {}
        param_match = re.search(r'"parameters"\s*:\s*(\{[^{}]*\})', content, re.DOTALL)
        if not param_match:
            return {}
        try:
            raw_params = json.loads(param_match.group(1))
        except json.JSONDecodeError:
            return {}
        if not isinstance(raw_params, dict):
            return {}
        norm_params = cls._normalize_parameters(raw_params)
        if not EXECUTABLE_PARAMETERS.intersection(norm_params):
            return {}
        salvaged: dict[str, Any] = {"parameters": norm_params}
        skill_match = re.search(r'"skill_id"\s*:\s*"([^"]+)"', content)
        if skill_match:
            salvaged["skill_id"] = skill_match.group(1).strip()
        inv_match = re.search(r'"innovation_id"\s*:\s*"([^"]+)"', content)
        if inv_match:
            salvaged["innovation_id"] = inv_match.group(1).strip()
        return salvaged

    @classmethod
    def _repair_action_without_formula(
        cls,
        request: AgentRequest,
        parsed: dict[str, Any],
        reason: str,
    ) -> AgentAction | None:
        raw_parameters = cls._normalize_parameters(parsed.get("parameters", {}))
        parameters: dict[str, Any] = {}
        enum_keys = frozenset({"surrogate_family", "selection_strategy", "acquisition_mode"})
        for key, value in raw_parameters.items():
            if key not in EXECUTABLE_PARAMETERS:
                continue
            if key in enum_keys:
                parameters[key] = value
                continue
            try:
                num_val = float(value)
                if num_val == num_val and abs(num_val) < float("inf"):
                    parameters[key] = num_val
            except (TypeError, ValueError):
                continue
        snapshot = request.snapshot
        if not EXECUTABLE_PARAMETERS.intersection(parameters):
            if request.track == "evolution":
                parameters = {
                    "mutation_probability": min(1.0, max(0.05, 0.18 + 0.25 * snapshot.stagnation)),
                    "exploration_weight": min(1.0, max(0.05, 0.35 + 0.25 * snapshot.diversity_deficit)),
                }
            elif request.track == "population":
                parameters = {
                    "reference_bias": min(0.90, max(0.15, 0.30 + 0.50 * snapshot.coverage_deficit)),
                    "offspring_multiplier": min(2.8, max(1.4, 1.4 + 0.8 * snapshot.coverage_deficit)),
                }
            else:
                parameters = {
                    "uncertainty_weight": min(0.65, max(0.12, 0.36 + 0.25 * snapshot.acquisition_error)),
                    "length_scale": max(0.08, 0.24 * (1.0 - 0.35 * snapshot.calibration_error)),
                }
                if request.innovation_mode == "innovate":
                    parameters["surrogate_family"] = "hybrid_gp_trend"
        skill_id = str(parsed.get("skill_id", ""))
        if skill_id not in request.available_skills:
            skill_id = request.available_skills[0] if request.available_skills else "ValidationGate"
        validation_plan = cls._mapping_or_empty(parsed.get("validation_plan", {}))
        validation_plan.update(
            {
                "status": "formula_quarantined",
                "reason": str(reason)[:256],
                "formula_executed": False,
            }
        )
        for attempt_drop_enums in (False, True):
            trial_params = (
                {k: v for k, v in parameters.items() if k not in enum_keys}
                if attempt_drop_enums
                else parameters
            )
            if not trial_params:
                if request.track == "surrogate":
                    trial_params = {
                        "uncertainty_weight": min(0.65, max(0.12, 0.36 + 0.25 * snapshot.acquisition_error)),
                        "length_scale": max(0.08, 0.24 * (1.0 - 0.35 * snapshot.calibration_error)),
                    }
                elif request.track == "population":
                    trial_params = {
                        "reference_bias": min(0.90, max(0.15, 0.30 + 0.50 * snapshot.coverage_deficit)),
                        "offspring_multiplier": min(2.8, max(1.4, 1.4 + 0.8 * snapshot.coverage_deficit)),
                    }
                else:
                    trial_params = {
                        "mutation_probability": min(1.0, max(0.05, 0.18 + 0.25 * snapshot.stagnation)),
                        "exploration_weight": min(1.0, max(0.05, 0.35 + 0.25 * snapshot.diversity_deficit)),
                    }
            try:
                action = AgentAction(
                    track=request.track,
                    skill_id=skill_id,
                    parameters=trial_params,
                    expected_effect=str(parsed.get("expected_effect", ""))[:160],
                    evidence_ids=cls._string_list(parsed.get("evidence_ids", ())),
                    risk=str(parsed.get("risk", "")),
                    innovation_id=str(parsed.get("innovation_id", ""))[:80],
                    innovation_type=(
                        "surrogate_invention"
                        if request.track == "surrogate" and request.innovation_mode == "innovate"
                        else (
                            "population_invention"
                            if request.track == "population" and request.innovation_mode == "innovate"
                            else "parameter_tuning"
                        )
                    ),
                    operator_expression="",
                    acquisition_expression="",
                    novelty_claim=str(parsed.get("novelty_claim", "")),
                    validation_plan=validation_plan,
                ).validated()
                return cls._require_effective_action(request, action)
            except (TypeError, ValueError, KeyError):
                continue
        return None

    def generate(self, request: AgentRequest) -> AgentAction:
        cached = self._cached_action(request)
        if cached is not None:
            return cached
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        user_content = build_user_prompt(request)
        for format_attempt in range(self.max_format_attempts):
            if format_attempt:
                user_content += (
                    "\n上一次响应没有通过本地结构校验。请只输出紧凑的单行 JSON，"
                    "不要输出解释、Markdown 或长文本。公式表达式保持在 512 个字符内。"
                )
            payload = {
                "model": self.model,
                "temperature": 0.2 if format_attempt == 0 else 0.0,
                "max_tokens": self._completion_budget_for(request),
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "stream": False,
                "messages": [
                    {"role": "system", "content": self._system_prompt_for(request)},
                    {"role": "user", "content": user_content},
                ],
            }
            http_request = urllib_request.Request(
                self.endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            parsed: dict[str, Any] = {}
            try:
                response_payload = self._request_payload(http_request)
            except Exception:
                if self.failure_mode == "fallback" and self.fallback_backend is not None:
                    print("LLM request failed after retries. Falling back to the rule action for this dispatch.")
                    return self.fallback_backend.generate(request)
                raise
            usage = response_payload.get("usage", {}) or {}
            p_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            c_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
            with self._lock:
                self._calls += 1
                self._prompt_tokens += p_tok
                self._completion_tokens += c_tok
            raw_content = ""
            try:
                choice = response_payload["choices"][0]
                raw_content = str(choice.get("message", {}).get("content", "") or "")
                if choice.get("finish_reason") == "length":
                    salvaged = self._salvage_truncated_payload(raw_content)
                    if salvaged:
                        parsed = salvaged
                    raise ValueError("LLM response was truncated")
                parsed = self._extract_json(raw_content)
                parsed = self._normalize_action_payload(request, parsed)
                raw_expression = parsed.get("operator_expression", "")
                raw_acq_expression = parsed.get("acquisition_expression", "")
                action = AgentAction(
                    track=str(parsed["track"]),
                    skill_id=str(parsed["skill_id"]),
                    parameters=parsed.get("parameters", {}),
                    expected_effect=str(parsed.get("expected_effect", "")),
                    evidence_ids=tuple(parsed.get("evidence_ids", [])),
                    risk=str(parsed.get("risk", "")),
                    innovation_id=str(parsed.get("innovation_id", "")),
                    innovation_type=str(parsed.get("innovation_type", "parameter_tuning")),
                    operator_expression=str(raw_expression or ""),
                    acquisition_expression=str(raw_acq_expression or ""),
                    novelty_claim=str(parsed.get("novelty_claim", "")),
                    validation_plan=self._mapping_or_empty(parsed.get("validation_plan", {})),
                ).validated()
                action = self._require_effective_action(request, action)
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                if format_attempt + 1 < self.max_format_attempts:
                    user_content += f"\n本地校验反馈：{str(exc)[:256]}。请修正后重新输出。"
                    continue
                if not parsed and raw_content:
                    parsed = self._salvage_truncated_payload(raw_content)
                has_usable_payload = bool(
                    isinstance(parsed, dict)
                    and request.role not in {"arbiter", "coordinator"}
                    and (
                        bool(parsed.get("parameters"))
                        or bool(str(parsed.get("operator_expression", "")).strip())
                        or bool(str(parsed.get("acquisition_expression", "")).strip())
                    )
                )
                if has_usable_payload:
                    repaired = self._repair_action_without_formula(request, parsed, str(exc))
                    if repaired is not None:
                        self._store_action(request, repaired)
                        return repaired
                return self._validation_action(request, str(exc))
            self._store_action(request, action)
            return action
        return self._validation_action(request, "LLM did not return a valid structured Agent action")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """通用 JSON 对话接口，供 LLM-SAEA 等对比基线复用统一后端与计费审计。"""

        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": float(temperature),
            "max_tokens": int(self.max_tokens if max_tokens is None else max_tokens),
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "stream": False,
            "messages": [
                {"role": "system", "content": str(system_prompt)},
                {"role": "user", "content": str(user_prompt)},
            ],
        }
        http_request = urllib_request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        response_payload = self._request_payload(http_request)
        usage = response_payload.get("usage", {}) or {}
        p_tok = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        c_tok = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        with self._lock:
            self._calls += 1
            self._prompt_tokens += p_tok
            self._completion_tokens += c_tok
        choice = response_payload["choices"][0]
        raw_content = str(choice.get("message", {}).get("content", "") or "")
        return self._extract_json(raw_content)

    def _request_payload(self, http_request: urllib_request.Request) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                with self._open_with_redirects(http_request) as response:
                    data = json.loads(response.read().decode("utf-8"))
                with self._lock:
                    self._api_time_sec += time.monotonic() - t0
                return data
            except LLMRequestError as exc:
                with self._lock:
                    self._api_time_sec += time.monotonic() - t0
                last_error = exc
                if not exc.retryable:
                    break
            except (
                urllib_error.URLError,
                TimeoutError,
                ssl.SSLError,
                http.client.RemoteDisconnected,
                http.client.HTTPException,
                ConnectionError,
            ) as exc:
                with self._lock:
                    self._api_time_sec += time.monotonic() - t0
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(self.retry_backoff * (2**attempt))

        with self._lock:
            self._failures += 1
        if last_error is None:
            raise RuntimeError("LLM request failed without an exception")
        raise last_error

    def _open_with_redirects(self, http_request: urllib_request.Request):
        opener = urllib_request.build_opener(_ExplicitRedirects())
        current_request = http_request
        for _ in range(4):
            if self.shared_request_clock is None:
                with self._lock:
                    interval = (
                        min(0.20, self.min_request_interval * 0.25)
                        if self._batch_stagger_mode
                        else self.min_request_interval
                    )
                    now = time.monotonic()
                    target_time = max(now, self._last_request_time + interval)
                    delay = target_time - now
                    self._last_request_time = target_time
                if delay > 0:
                    time.sleep(delay)
            else:
                clock = self.shared_request_clock
                with clock.get_lock():
                    delay = self.min_request_interval - (time.monotonic() - clock.value)
                    if delay > 0:
                        time.sleep(delay)
                    clock.value = time.monotonic()
            try:
                return opener.open(current_request, timeout=self.timeout)
            except urllib_error.HTTPError as exc:
                if exc.code not in {307, 308}:
                    code = int(exc.code)
                    exc.close()
                    if code == 401:
                        raise LLMAuthenticationError(
                            code, "LLM HTTP 401 认证失败，请检查项目 .env 或环境变量中的 LLM_API_KEY。"
                        ) from None
                    retryable = code in {408, 425, 429} or 500 <= code <= 599
                    message = f"LLM HTTP {code} {exc.reason}"
                    if code == 402:
                        message += ". Check the API account balance or API key quota."
                    raise LLMRequestError(code, message, retryable=retryable) from None
                location = exc.headers.get("Location") if exc.headers is not None else None
                if not location:
                    exc.close()
                    raise LLMRequestError(exc.code, "LLM redirect response has no Location header") from None
                target = urljoin(current_request.full_url, location)
                old, new = urlsplit(current_request.full_url), urlsplit(target)
                if (old.scheme, old.netloc.lower()) != (new.scheme, new.netloc.lower()):
                    exc.close()
                    raise ValueError("LLM redirect changed origin; check LLM_ENDPOINT") from None
                current_request = urllib_request.Request(
                    target,
                    data=current_request.data,
                    headers=dict(current_request.header_items()),
                    method=current_request.get_method(),
                )
                exc.close()
        raise urllib_error.URLError("too many HTTP redirects while calling the LLM endpoint")

    def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
        """并发调用多个互相独立的专职子 Agent，保持返回顺序严格对齐请求顺序。"""

        if len(requests) <= 1:
            return [self.generate(item) for item in requests]
        prev_stagger = self._batch_stagger_mode
        self._batch_stagger_mode = True
        try:
            with ThreadPoolExecutor(max_workers=min(4, len(requests))) as pool:
                futures = [pool.submit(self.generate, item) for item in requests]
                return [future.result() for future in futures]
        finally:
            self._batch_stagger_mode = prev_stagger
