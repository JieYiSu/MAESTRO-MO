"""实验运行器和 checkpoint 管理（支持主-从多智能体等预算公平审计）。"""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import getpass
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
from typing import Any
import warnings

import numpy as np
import pandas as pd
import torch
from evox.workflows import StdWorkflow

from ..agents.backend import (
    AgentBackend,
    LLMAuthenticationError,
    LLMRequestError,
    OpenAICompatibleBackend,
    RandomPolicyBackend,
    RuleBasedBackend,
)
from ..agents.controller import ReliabilityDispatcher, UnifiedAgentController
from ..agents.rag import StateAwareRAG
from ..optimization.nsga2 import BudgetedNSGA2, BudgetedNSGA3
from ..runtime import config as runtime_config
from ..runtime.types import SPECIALIST_TRACKS
from ..runtime.workflow import AdaptiveEvoXRunner
from .metrics import _metrics
from .reporting import (
    _append_wilcoxon_total_row,
    _write_numeric_summary,
    _write_formula_activation_summary,
    _write_population_restructure_summary,
    _write_summary,
    _write_trial_summary,
    _write_usage_summary,
    _write_wilcoxon_tables,
    _wilcoxon_aggregate,
    _wilcoxon_matrix,
    export_ablation_excel,
)
from .protocol import (
    ABLATION_VERSION,
    AblationConfig,
    BudgetPlan,
    CORE_ABLATION_VARIANTS,
    CORE_INNOVATIONS,
    DTLZ_PROBLEMS,
    VARIANTS,
    agent_schedule,
    calls_per_trial_slot,
    variant_spec,
)


_worker_backend = None


def _init_worker(config: AblationConfig, shared_request_clock) -> None:
    global _worker_backend
    _worker_backend = _configured_backend(config)
    if isinstance(_worker_backend, OpenAICompatibleBackend):
        _worker_backend.shared_request_clock = shared_request_clock


def _configured_backend(config: AblationConfig) -> AgentBackend:
    return _build_backend(
        config.backend_mode,
        config.llm_max_retries,
        config.llm_retry_backoff,
        config.llm_min_request_interval,
        config.llm_failure_mode,
        config.llm_max_tokens,
        config.llm_max_format_attempts,
        config.llm_cache_size,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_problem(name: str, n_var: int, n_objs: int):
    try:
        return DTLZ_PROBLEMS[name](d=n_var, m=n_objs)
    except TypeError as exc:
        raise ValueError(f"{name} does not support d={n_var}, m={n_objs}") from exc


def _build_backend(
    mode: str,
    max_retries: int = 4,
    retry_backoff: float = 2.0,
    min_request_interval: float = 0.5,
    failure_mode: str = "raise",
    max_tokens: int = 768,
    max_format_attempts: int = 2,
    cache_size: int = 256,
) -> AgentBackend:
    if mode == "rule":
        return RuleBasedBackend()
    if mode == "random":
        return RandomPolicyBackend()
    if mode == "llm":
        return OpenAICompatibleBackend.from_env(
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            min_request_interval=min_request_interval,
            failure_mode=failure_mode,
            max_tokens=max_tokens,
            max_format_attempts=max_format_attempts,
            cache_size=cache_size,
        )
    raise ValueError("backend_mode must be 'rule', 'random', or 'llm'")


def _usage_snapshot(backend: AgentBackend) -> dict[str, int | float]:
    snapshot = getattr(backend, "usage_snapshot", None)
    if snapshot is None:
        result: dict[str, int | float] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "failures": 0,
        }
    else:
        result = {key: int(value) for key, value in snapshot().items()}
    cache_counter = getattr(backend, "cache_hit_count", None)
    result["cache_hits"] = int(cache_counter()) if cache_counter is not None else 0
    api_timer = getattr(backend, "api_time_sec", None)
    result["api_time_sec"] = float(api_timer()) if callable(api_timer) else 0.0
    return result


def _checkpoint_key(record: dict[str, Any]) -> tuple[int, str, str, int]:
    return (
        int(record["n_var"]),
        str(record["problem"]),
        str(record["variant"]),
        int(record["seed"]),
    )


def _audit_budget(record: dict[str, Any], config: AblationConfig) -> None:
    """严格校验所有版本在真实评估预算、LLM 调用槽位和记忆检索机会上的公平性。"""

    if not config.budget_equalization:
        return
    dispatches, slots = agent_schedule(config)
    spec = variant_spec(record["variant"])
    if not spec.use_agents:
        dispatches, slots = [], []
    calls = calls_per_trial_slot(config) * len(slots)
    expected: dict[str, Any] = {
        "budget_equalization": True,
        "n_objs": config.n_objs,
        "iterations": config.iterations,
        "true_evaluations": config.total_evaluations,
        "number_of_results": config.number_of_results,
        "dispatches": len(dispatches),
        "trial_slots": len(slots),
        "trial_slot_evaluations": json.dumps(slots),
        "agent_refreshes": len(slots),
        "agent_request_slots": calls,
        "memory_retrieval_opportunities": calls,
        "llm_calls": calls if config.backend_mode == "llm" else 0,
        "llm_cache_hits": 0,
        "policy_trial_evaluations": config.policy_trial_evaluations,
    }
    partial_rollbacks = record.get("partial_rollbacks", 0)
    if not isinstance(partial_rollbacks, (int, float)) or partial_rollbacks < 0:
        raise ValueError(f"Invalid partial rollback count: {_checkpoint_key(record)}")
    if not spec.use_online_rag:
        expected.update(online_memory_retrievals=0, memory_fusions=0, synergy_records=0)
    if not spec.allow_formula_innovation:
        expected["operator_formula_active"] = False
        expected["acquisition_formula_active"] = False
    # 只有 w/o-Innovation 的 parameter_only 版本固定基础局部代理。
    # Full、w/o-Coordinator 和 w/o-Memory 仍然允许异构代理模型创新。
    if spec.innovation_mode == "parameter_tuning":
        expected["final_surrogate_family"] = "local_nw"
    for key, target in expected.items():
        if record.get(key) != target:
            raise ValueError(f"{_checkpoint_key(record)} {key}: expected {target}, got {record.get(key)}")
    if not (record["accepted_trials"] + record["rollback_trials"] == record["policy_trials"] <= len(slots)):
        raise ValueError(f"Invalid trial counts: {_checkpoint_key(record)}")


def _load_checkpoint(path: Path, config: AblationConfig) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            record.get("backend_mode") == config.backend_mode
            and record.get("ablation_version") == ABLATION_VERSION
            and int(record.get("n_var", -1)) == config.n_var
            and int(record.get("number_of_results", -1)) == config.number_of_results
        ):
            if 0 <= record["seed"] < config.independent_runs and record["problem"] in config.problems:
                _audit_budget(record, config)
                records[_checkpoint_key(record)] = record
    return list(records.values())


def _controller_for_variant(
    variant: str,
    backend: AgentBackend | None = None,
    rag: StateAwareRAG | None = None,
    refresh_period: int = 1,
    arbiter_period: int = 1,
    budget_equalization: bool = False,
    specialist_tracks: tuple[str, ...] = SPECIALIST_TRACKS,
    use_coordinator_agent: bool = True,
) -> UnifiedAgentController:
    spec = variant_spec(variant)
    dispatcher = ReliabilityDispatcher(
        search_threshold=spec.search_threshold,
        surrogate_threshold=spec.surrogate_threshold,
        population_threshold=spec.population_threshold,
        include_population_track=("population" in specialist_tracks),
    )
    return UnifiedAgentController(
        backend=backend or RuleBasedBackend(),
        rag=rag or StateAwareRAG(),
        dispatcher=dispatcher,
        innovation_mode=spec.innovation_mode,
        refresh_period=refresh_period,
        arbiter_period=arbiter_period,
        adaptive_coordination=spec.adaptive_coordination,
        budget_equalization=budget_equalization,
        specialist_tracks=specialist_tracks,
        use_coordinator_agent=use_coordinator_agent,
        structure_mode=spec.structure_mode,
        allow_population_innovation=spec.allow_population_innovation,
    )


def run_one(
    problem_name: str,
    variant: str,
    seed: int,
    config: AblationConfig,
    backend: AgentBackend | None = None,
) -> dict[str, Any]:
    """运行一个问题、一个消融版本和一个独立随机种子。"""

    _set_seed(seed)
    spec = variant_spec(variant)
    active_backend = backend or _configured_backend(config)
    if hasattr(active_backend, "set_seed"):
        active_backend.set_seed(seed)
    usage_before = _usage_snapshot(active_backend)
    device = torch.device(config.device if config.device == "cpu" or torch.cuda.is_available() else "cpu")
    torch.set_default_device(device)
    plan = BudgetPlan.for_dimension(config.n_var, config.total_evaluations, config.iterations)
    problem = _make_problem(problem_name, config.n_var, config.n_objs)
    rag = StateAwareRAG(
        include_priors=spec.use_prior_rag,
        enable_online=spec.use_online_rag,
    )
    lower = torch.zeros(config.n_var, device=device)
    upper = torch.ones(config.n_var, device=device)
    offspring_pool_size = max(config.population_size * 2, plan.exact_batch_size)
    if offspring_pool_size % 2:
        offspring_pool_size += 1
    algorithm_class = BudgetedNSGA3 if spec.selection_mode in {"nsga3", "adaptive_nsga3"} else BudgetedNSGA2
    algorithm = algorithm_class(
        pop_size=config.population_size,
        n_objs=config.n_objs,
        lb=lower,
        ub=upper,
        offspring_pool_size=offspring_pool_size,
        exact_batch_size=plan.exact_batch_size,
        initial_evaluation_size=plan.initial_evaluations,
        max_true_evaluations=plan.total_evaluations,
        use_surrogate=spec.use_surrogate,
        selection_mode=spec.selection_mode,
        allow_formula_innovation=spec.allow_formula_innovation,
        use_coordinated_portfolio=bool(spec.use_agents and spec.adaptive_coordination),
        use_episodic_memory=bool(spec.use_agents and spec.use_online_rag),
        adaptive_batch_size=bool(spec.use_agents and spec.adaptive_coordination),
        initial_sampling="lhs",
        initial_seed=seed,
    )

    if spec.use_agents:
        use_coord = (
            spec.use_coordinator_agent
            if spec.use_coordinator_agent is not None
            else config.use_coordinator_agent
        )
        controller = _controller_for_variant(
            variant,
            active_backend,
            rag,
            refresh_period=config.llm_refresh_period,
            arbiter_period=config.llm_arbiter_period,
            budget_equalization=config.budget_equalization,
            specialist_tracks=config.specialist_tracks,
            use_coordinator_agent=use_coord,
        )
        runner = AdaptiveEvoXRunner(
            algorithm=algorithm,
            problem=problem,
            controller=controller,
            dispatch_interval=config.dispatch_interval,
            device=device,
            trial_evaluations=config.policy_trial_evaluations,
            trial_reject_threshold=config.policy_trial_reject_threshold,
            formula_trial_reject_threshold=config.formula_trial_reject_threshold,
            policy_update_rate=config.policy_update_rate,
            enable_rollback=spec.enable_rollback,
        )
        logs = runner.run(plan.iterations)
        dispatches = len(logs)
        agent_refreshes = controller.refresh_count
        coordinator_calls = controller.coordinator_call_count
        effective_actions = controller.effective_action_count
        validation_actions = controller.validation_action_count
        synergy_records = controller.synergy_retrieval_count
        coordinated_memory_records = controller.coordinated_memory_retrieval_count
        joint_dispatches = controller.joint_dispatch_count
        diagnostic_reallocations = controller.diagnostic_reallocation_count
        partial_rollbacks = runner.partial_rollback_count
        online_memory_records = sum(
            record.get("source") == "online"
            for record in controller.rag.records
            if isinstance(record, dict)
        )
        online_memory_retrievals = controller.online_memory_retrieval_count
        memory_fusions = controller.memory_fusion_count
        memory_retrieval_opportunities = controller.memory_retrieval_opportunity_count
        agent_request_slots = controller.request_slot_count
        policy_trials = runner.trial_count
        trial_slots = len(runner.trial_slot_evaluations)
        accepted_trials = runner.accepted_trial_count
        rollback_trials = runner.rollback_count
        completed_trials = [log for log in logs if log.trial_status in {"accepted", "rolled_back"}]
        trial_gain_mean = (
            float(np.mean([log.trial_gain for log in completed_trials]))
            if completed_trials
            else 0.0
        )
        objective_gain_mean = (
            float(np.mean([log.objective_gain for log in completed_trials]))
            if completed_trials
            else 0.0
        )
        hypervolume_gain_mean = (
            float(np.mean([log.hypervolume_gain for log in completed_trials]))
            if completed_trials
            else 0.0
        )
        diagnostic_gain_mean = (
            float(np.mean([log.diagnostic_gain for log in completed_trials]))
            if completed_trials
            else 0.0
        )
    else:
        workflow = StdWorkflow(algorithm, problem, device=device)
        workflow.init_step()
        for _ in range(plan.iterations):
            workflow.step()
        # 同步 StdWorkflow 执行副本的最终解集回外层 algorithm
        exec_alg = workflow.algorithm
        for field_name in ("pop", "fit", "rank", "dis", "true_eval_count", "last_rank_reliability", "last_calibration_error"):
            setattr(algorithm, field_name, getattr(exec_alg, field_name).detach().clone())
        dispatches = 0
        agent_refreshes = 0
        coordinator_calls = 0
        effective_actions = 0
        validation_actions = 0
        synergy_records = 0
        coordinated_memory_records = 0
        joint_dispatches = 0
        diagnostic_reallocations = 0
        partial_rollbacks = 0
        online_memory_records = 0
        policy_trials = 0
        trial_slots = 0
        accepted_trials = 0
        rollback_trials = 0
        trial_gain_mean = 0.0
        objective_gain_mean = 0.0
        hypervolume_gain_mean = 0.0
        diagnostic_gain_mean = 0.0
        online_memory_retrievals = 0
        memory_fusions = 0
        memory_retrieval_opportunities = 0
        agent_request_slots = 0

    result = {
        "problem": problem_name,
        "variant": variant,
        "seed": seed,
        "n_var": config.n_var,
        "n_objs": config.n_objs,
        "initial_evaluations": plan.initial_evaluations,
        "initial_sampling": "lhs",
        "exact_batch_size": plan.exact_batch_size,
        "iterations": plan.iterations,
        "dispatches": dispatches,
        "agent_refreshes": agent_refreshes,
        "coordinator_calls": coordinator_calls,
        "effective_actions": effective_actions,
        "validation_actions": validation_actions,
        "synergy_records": synergy_records,
        "coordinated_memory_records": coordinated_memory_records,
        "joint_dispatches": joint_dispatches,
        "diagnostic_reallocations": diagnostic_reallocations,
        "partial_rollbacks": partial_rollbacks,
        "online_memory_records": online_memory_records,
        "policy_trials": policy_trials,
        "trial_slots": trial_slots,
        "trial_slot_evaluations": json.dumps(runner.trial_slot_evaluations if spec.use_agents else []),
        "unused_trial_slots": trial_slots - policy_trials,
        "memory_parameter_changes": controller.memory_parameter_change_count if spec.use_agents else 0,
        "accepted_trials": accepted_trials,
        "rollback_trials": rollback_trials,
        "trial_gain_mean": trial_gain_mean,
        "objective_gain_mean": objective_gain_mean,
        "hypervolume_gain_mean": hypervolume_gain_mean,
        "diagnostic_gain_mean": diagnostic_gain_mean,
        "online_memory_retrievals": online_memory_retrievals,
        "memory_fusions": memory_fusions,
        "memory_retrieval_opportunities": memory_retrieval_opportunities,
        "agent_request_slots": agent_request_slots,
        "backend_mode": config.backend_mode,
        "ablation_version": ABLATION_VERSION,
        "innovation_mode": spec.innovation_mode,
        "selection_mode": spec.selection_mode,
        "algorithm_name": "BudgetedNSGA3" if spec.selection_mode in {"nsga3", "adaptive_nsga3"} else "BudgetedNSGA2",
        "structure_mode": spec.structure_mode,
        "allow_formula_innovation": spec.allow_formula_innovation,
        "allow_population_innovation": spec.allow_population_innovation,
        "use_prior_rag": spec.use_prior_rag,
        "use_online_rag": spec.use_online_rag,
        "adaptive_coordination": spec.adaptive_coordination,
        "budget_equalization": config.budget_equalization,
        "policy_trial_evaluations": config.policy_trial_evaluations,
        "policy_trial_reject_threshold": config.policy_trial_reject_threshold,
        "formula_trial_reject_threshold": config.formula_trial_reject_threshold,
        "policy_update_rate": config.policy_update_rate,
        "llm_refresh_period": config.llm_refresh_period,
        "llm_arbiter_period": config.llm_arbiter_period,
        "final_mutation_probability": float(algorithm.policy_state.mutation_probability),
        "final_crossover_probability": float(algorithm.policy_state.crossover_probability),
        "final_rank_reliability": float(algorithm.last_rank_reliability.item()),
        "final_calibration_error": float(algorithm.last_calibration_error.item()),
        "final_control_sampling_fraction": float(algorithm._control_fallback_fraction())
        if spec.use_surrogate
        else 0.0,
        "final_exploration_weight": float(algorithm.policy_state.exploration_weight),
        "final_uncertainty_weight": float(algorithm.policy_state.uncertainty_weight),
        "final_novelty_weight": float(algorithm.policy_state.novelty_weight),
        "final_surrogate_length_scale": float(algorithm.policy_state.surrogate_length_scale),
        "final_surrogate_family": str(algorithm.policy_state.surrogate_family),
        "final_selection_strategy": str(algorithm.policy_state.selection_strategy),
        "final_reference_bias": float(algorithm.policy_state.reference_bias),
        "final_training_window": int(algorithm.policy_state.training_window),
        "final_offspring_multiplier": float(algorithm.policy_state.offspring_multiplier),
        "final_elite_fraction": float(algorithm.policy_state.elite_fraction),
        "final_acquisition_mode": str(algorithm.policy_state.acquisition_mode),
        "operator_formula_active": bool(algorithm.policy_state.operator_expression),
        "acquisition_formula_active": bool(algorithm.policy_state.acquisition_expression),
        "formula_activation_attempts": int(algorithm.formula_activation_attempts),
        "formula_effective_activations": int(algorithm.formula_effective_activations),
        "formula_real_trial_evaluations": int(algorithm.formula_real_trial_evaluations),
        "formula_effective_activation_rate": (
            float(algorithm.formula_effective_activations)
            / float(algorithm.formula_activation_attempts)
            if algorithm.formula_activation_attempts
            else 0.0
        ),
        "population_restructure_attempts": int(algorithm.population_restructure_attempts),
        "population_restructure_effective": int(algorithm.population_restructure_effective),
        "reference_direction_parent_calls": int(algorithm.reference_direction_parent_calls),
        "guided_offspring_evaluated": int(algorithm.guided_offspring_evaluated),
        "population_restructure_activation_rate": (
            float(algorithm.population_restructure_effective)
            / float(algorithm.population_restructure_attempts)
            if algorithm.population_restructure_attempts
            else 0.0
        ),
        "loo_arbitration_calls": int(algorithm.loo_arbitration_calls),
        "loo_model_rejections": int(algorithm.loo_model_rejections),
        "portfolio_regime_steps": int(algorithm.portfolio_regime_steps),
        "episodic_residual_rectifications": int(algorithm.episodic_residual_rectifications),
        "episodic_transition_offspring": int(algorithm.episodic_transition_offspring),
        "adaptive_subbatch_updates": int(
            runner.algorithm.adaptive_subbatch_updates if spec.use_agents else algorithm.adaptive_subbatch_updates
        ),
        "mean_effective_batch_size": (
            float(np.mean(runner.algorithm.effective_batch_sizes))
            if (spec.use_agents and runner.algorithm.effective_batch_sizes)
            else (
                float(np.mean(algorithm.effective_batch_sizes))
                if algorithm.effective_batch_sizes
                else float(plan.exact_batch_size)
            )
        ),
    }
    result.update(_metrics(problem, algorithm, config.number_of_results))
    usage_after = _usage_snapshot(active_backend)
    result.update(
        {
            "llm_calls": int(usage_after["calls"]) - int(usage_before["calls"]),
            "llm_prompt_tokens": int(usage_after["prompt_tokens"]) - int(usage_before["prompt_tokens"]),
            "llm_completion_tokens": int(usage_after["completion_tokens"]) - int(usage_before["completion_tokens"]),
            "llm_failures": int(usage_after["failures"]) - int(usage_before["failures"]),
            "llm_cache_hits": int(usage_after["cache_hits"]) - int(usage_before["cache_hits"]),
            "llm_api_time_sec": round(
                max(0.0, float(usage_after.get("api_time_sec", 0.0)) - float(usage_before.get("api_time_sec", 0.0))),
                6,
            ),
        }
    )
    _audit_budget(result, config)
    return result


def _run_one_process(problem_name, variant, seed, config):
    return run_one(problem_name, variant, seed, config, backend=_worker_backend)


def _is_retryable_worker_exception(exc: Exception) -> bool:
    if isinstance(exc, LLMRequestError):
        return exc.retryable
    return exc.__class__.__name__ in {
        "RemoteDisconnected",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "TimeoutError",
        "URLError",
        "SSLError",
    }


def _effective_parallel_workers(config: AblationConfig) -> int:
    workers = int(config.parallel_workers)
    device_name = str(config.device).lower()
    if workers > 1 and device_name.startswith("cuda") and torch.cuda.is_available():
        print(
            "CUDA device detected; using one worker to avoid concurrent EvoX CUDA kernels."
            " Sub-agent LLM calls execute concurrently in parallel within each worker.",
            flush=True,
        )
        return 1
    return workers


def _independent_runs(jobs, config):
    workers = _effective_parallel_workers(config)
    if workers == 1:
        backend = _configured_backend(config)
        for job in jobs:
            retry_count = 0
            while True:
                print("running problem=%s variant=%s seed=%s" % job, flush=True)
                try:
                    yield run_one(*job, config, backend=backend)
                    break
                except Exception as exc:
                    if (
                        config.backend_mode != "llm"
                        or not _is_retryable_worker_exception(exc)
                        or retry_count >= config.llm_job_retries
                    ):
                        raise
                    retry_count += 1
                    print(
                        "transient LLM failure, retrying job %s/%s for problem=%s variant=%s seed=%s"
                        % (retry_count, config.llm_job_retries, *job),
                        flush=True,
                    )
                    backend = _configured_backend(config)
        return

    ctx = multiprocessing.get_context("spawn")
    clock = ctx.Value("d", 0.0) if config.backend_mode == "llm" else None
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(config, clock),
    ) as executor:
        pending = {}
        failure = None
        retry_counts = {}
        while True:
            while failure is None and len(pending) < workers:
                job = next(jobs, None)
                if job is None:
                    break
                print("running problem=%s variant=%s seed=%s" % job, flush=True)
                pending[executor.submit(_run_one_process, *job, config)] = job
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    record = future.result()
                except Exception as exc:
                    retry_count = retry_counts.get(job, 0)
                    if (
                        config.backend_mode == "llm"
                        and _is_retryable_worker_exception(exc)
                        and retry_count < config.llm_job_retries
                    ):
                        retry_counts[job] = retry_count + 1
                        print(
                            "transient LLM failure, retrying job %s/%s for problem=%s variant=%s seed=%s"
                            % (retry_count + 1, config.llm_job_retries, *job),
                            flush=True,
                        )
                        pending[executor.submit(_run_one_process, *job, config)] = job
                    elif failure is None:
                        failure = (job, exc)
                else:
                    yield record
        if failure is not None:
            job, exc = failure
            raise RuntimeError("failed problem=%s variant=%s seed=%s" % job) from exc


def _prepare_deepseek_access(config: AblationConfig) -> None:
    backend = _configured_backend(config)
    if not isinstance(backend, OpenAICompatibleBackend) or not backend.is_deepseek:
        return
    try:
        backend.check_deepseek_access()
        return
    except LLMAuthenticationError as exc:
        if not sys.stdin or not sys.stdin.isatty():
            raise
        print(exc, flush=True)

    session_only = any(
        name in os.environ
        for name in ("LLM_API_KEY", "LLM_ENDPOINT", "LLM_BASE_URL", "OPENAI_BASE_URL")
    )
    original = None if session_only else runtime_config.PROJECT_ENV.read_bytes()
    scope = "仅本次运行有效" if session_only else "验证通过后写入项目 .env"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            replacement = getpass.getpass(f"请输入 DeepSeek API Key（输入隐藏，{scope}，回车取消）").strip()
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        replacement = ""
    if not replacement:
        raise LLMRequestError(None, "已取消输入，请在项目 .env 中设置 LLM_API_KEY。")
    backend.api_key = replacement
    backend.check_deepseek_access()
    if original is None:
        os.environ["LLM_API_KEY"] = replacement
    else:
        try:
            runtime_config.save_project_api_key(replacement, original)
        except OSError:
            raise LLMRequestError(None, "项目 .env 已变化或无法写入，请核对 LLM_API_KEY 后重启。") from None
    print("DeepSeek 密钥验证通过，继续执行待完成的实验。", flush=True)


def run_experiment(config: AblationConfig) -> pd.DataFrame:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.jsonl"
    records = _load_checkpoint(checkpoint_path, config)
    completed = {_checkpoint_key(record) for record in records}
    if records:
        print(f"resuming {len(records)} completed runs from {checkpoint_path}")
    jobs = [
        (problem, variant, seed)
        for problem in config.problems
        for variant in config.variants
        for seed in range(config.independent_runs)
        if (config.n_var, problem, variant, seed) not in completed
    ]
    if config.backend_mode == "llm" and any(variant_spec(variant).use_agents for _, variant, _ in jobs):
        _prepare_deepseek_access(config)
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        for record in _independent_runs(iter(jobs), config):
            checkpoint.write(json.dumps(record, ensure_ascii=False) + "\n")
            checkpoint.flush()
            records.append(record)
            print(
                "completed problem={problem} variant={variant} seed={seed} calls={llm_calls}".format(**record),
                flush=True,
            )
    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "raw_results.csv", index=False, encoding="utf-8-sig")
    frame.to_json(output_dir / "raw_results.json", orient="records", force_ascii=False, indent=2)
    _write_summary(frame, output_dir)
    _write_numeric_summary(frame, output_dir)
    _write_formula_activation_summary(frame, output_dir)
    _write_population_restructure_summary(frame, output_dir)
    _write_usage_summary(frame, output_dir)
    _write_trial_summary(frame, output_dir)
    _write_wilcoxon_tables(frame, output_dir)
    return frame


def _read_cached_frame(
    path: Path,
    n_var: int,
    n_objs: int,
    expected_rows: int,
    number_of_results: int,
    backend_mode: str,
) -> pd.DataFrame | None:
    raw_path = path / "raw_results.csv"
    if not raw_path.exists():
        return None
    frame = pd.read_csv(raw_path)
    required_columns = {"n_var", "n_objs", "number_of_results", "backend_mode", "ablation_version"}
    if len(frame) != expected_rows or not required_columns.issubset(frame.columns):
        return None
    if set(frame["n_var"].astype(int).unique()) != {n_var}:
        return None
    if set(frame["n_objs"].astype(int).unique()) != {n_objs}:
        return None
    if set(frame["number_of_results"].astype(int).unique()) != {number_of_results}:
        return None
    if set(frame["backend_mode"].astype(str).unique()) != {backend_mode}:
        return None
    if set(frame["ablation_version"].astype(str).unique()) != {ABLATION_VERSION}:
        return None
    return frame


def _suite_wilcoxon_markdown(frame: pd.DataFrame, dimensions: list[int]) -> str:
    run_count = int(frame["seed"].nunique())
    sections = [
        "# Wilcoxon 消融统计表",
        "",
        f"采用 PlatEMO / IEEE TEVC 统一符号约定（对应消融变体相对完整方法 Full）：`+` 表示消融变体显著更优（即 Full 显著更差），`-` 表示消融变体显著更差（即 Full 显著更优），`=` 表示无显著差异。显著性水平为 0.05，配对样本为 {run_count} 次独立运行。每个维度的表格最后一行为跨消融版本的 `+/-/=` 汇总。",
        "",
    ]
    for dimension in dimensions:
        subset = frame[frame.n_var == dimension]
        problem_names = sorted(subset["problem"].astype(str).unique().tolist())
        hv_table = _append_wilcoxon_total_row(
            _wilcoxon_matrix(subset, "hv", higher_is_better=True), problem_names
        )
        igd_table = _append_wilcoxon_total_row(
            _wilcoxon_matrix(subset, "igd_plus", higher_is_better=False), problem_names
        )
        sections.extend(
            [
                f"## 决策维度 n_var={dimension}",
                "",
                "### HV",
                "",
                hv_table.to_markdown(index=False),
                "",
                "### IGD+",
                "",
                igd_table.to_markdown(index=False),
                "",
            ]
        )
    hv_aggregate = _wilcoxon_aggregate(frame, "hv", higher_is_better=True)
    igd_aggregate = _wilcoxon_aggregate(frame, "igd_plus", higher_is_better=False)
    sections.extend(
        [
            "## 所有维度汇总",
            "",
            "### HV",
            "",
            hv_aggregate.to_markdown(index=False),
            "",
            "### IGD+",
            "",
            igd_aggregate.to_markdown(index=False),
            "",
        ]
    )
    return "\n".join(sections)


def run_suite(
    dimensions: list[int],
    config: AblationConfig,
    output_dir: str | Path,
    problem_names_by_dimension: dict[int, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    problem_names_by_dimension = problem_names_by_dimension or {
        dimension: tuple(config.problems) for dimension in dimensions
    }
    for dimension in dimensions:
        selected_problems = problem_names_by_dimension.get(dimension, tuple(config.problems))
        if not selected_problems or any(problem not in DTLZ_PROBLEMS for problem in selected_problems):
            raise ValueError(f"invalid problem list for n_var={dimension}")
    manifest: dict[str, Any] = {
        "dimensions": dimensions,
        "problems": sorted({problem for names in problem_names_by_dimension.values() for problem in names}),
        "problems_by_dimension": {
            str(dimension): list(problem_names_by_dimension[dimension])
            for dimension in dimensions
        },
        "variants": list(config.variants),
        "selection_modes": {
            variant: variant_spec(variant).selection_mode for variant in config.variants
        },
        "specialist_tracks": list(config.specialist_tracks),
        "use_coordinator_agent": config.use_coordinator_agent,
        "core_innovations": list(CORE_INNOVATIONS),
        "core_ablation_variants": list(CORE_ABLATION_VARIANTS),
        "independent_runs": config.independent_runs,
        "number_of_results": config.number_of_results,
        "total_evaluations": config.total_evaluations,
        "iterations": config.iterations,
        "population_size": config.population_size,
        "n_objectives": config.n_objs,
        "backend_mode": config.backend_mode,
        "ablation_version": ABLATION_VERSION,
        "llm_max_retries": config.llm_max_retries,
        "llm_retry_backoff": config.llm_retry_backoff,
        "llm_min_request_interval": config.llm_min_request_interval,
        "llm_failure_mode": config.llm_failure_mode,
        "llm_refresh_period": config.llm_refresh_period,
        "llm_arbiter_period": config.llm_arbiter_period,
        "llm_max_tokens": config.llm_max_tokens,
        "llm_max_format_attempts": config.llm_max_format_attempts,
        "llm_cache_size": config.llm_cache_size,
        "llm_job_retries": config.llm_job_retries,
        "budget_equalization": config.budget_equalization,
        "policy_trial_evaluations": config.policy_trial_evaluations,
        "policy_trial_reject_threshold": config.policy_trial_reject_threshold,
        "formula_trial_reject_threshold": config.formula_trial_reject_threshold,
        "policy_update_rate": config.policy_update_rate,
        "dispatch_interval": config.dispatch_interval,
        "parallel_workers": config.parallel_workers,
    }
    if config.budget_equalization:
        manifest["agent_schedule"] = {}
        slot_calls = calls_per_trial_slot(config)
        for dim in dimensions:
            diagnostic, slots = agent_schedule(replace(config, n_var=dim))
            manifest["agent_schedule"][dim] = {
                "dispatch_at": diagnostic,
                "trial_at": slots,
                "main_coordinator": config.use_coordinator_agent,
                "specialist_tracks": list(config.specialist_tracks),
                "calls_per_slot": slot_calls,
                "calls_per_run": slot_calls * len(slots),
                "retrievals_per_run": slot_calls * len(slots),
                "top_k": 1,
                "empty_memory_variant": "w/o-Memory",
                "additional_arbiter_calls": 0,
            }
        protocol_path = root / "protocol.json"
        if protocol_path.exists():
            previous_manifest = json.loads(protocol_path.read_text(encoding="utf-8"))
            transport_fields = {"llm_job_retries", "llm_retry_backoff", "llm_min_request_interval"}
            comparable_previous = {
                key: value for key, value in previous_manifest.items() if key not in transport_fields
            }
            comparable_current = {
                key: value for key, value in manifest.items() if key not in transport_fields
            }
            comparable_current = json.loads(json.dumps(comparable_current, ensure_ascii=False))
            if comparable_previous != comparable_current:
                raise ValueError("Output directory already contains a different experiment protocol")
    (root / "protocol.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    frames: list[pd.DataFrame] = []
    for dimension in dimensions:
        dimension_dir = root / f"nvar_{dimension}"
        selected_problems = tuple(problem_names_by_dimension[dimension])
        dimension_config = replace(
            config,
            n_var=dimension,
            problems=selected_problems,
            output_dir=str(dimension_dir),
        )
        expected_rows = len(selected_problems) * len(config.variants) * config.independent_runs
        frame = _read_cached_frame(
            dimension_dir,
            dimension,
            config.n_objs,
            expected_rows,
            config.number_of_results,
            config.backend_mode,
        )
        if frame is None:
            print(f"starting dimension n_var={dimension}")
            frame = run_experiment(dimension_config)
        else:
            dimension_dir.mkdir(parents=True, exist_ok=True)
            _write_summary(frame, dimension_dir)
            _write_numeric_summary(frame, dimension_dir)
            _write_formula_activation_summary(frame, dimension_dir)
            _write_population_restructure_summary(frame, dimension_dir)
            _write_usage_summary(frame, dimension_dir)
            _write_trial_summary(frame, dimension_dir)
            _write_wilcoxon_tables(frame, dimension_dir)
        if config.budget_equalization:
            keys = set()
            for record in frame.to_dict("records"):
                _audit_budget(record, dimension_config)
                keys.add(_checkpoint_key(record))
            if len(keys) != expected_rows or len(frame) != expected_rows:
                raise ValueError("Incomplete or duplicate paired runs")
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(root / "raw_results.csv", index=False, encoding="utf-8-sig")
    combined.to_json(root / "raw_results.json", orient="records", force_ascii=False, indent=2)
    _write_summary(combined, root)
    _write_numeric_summary(combined, root)
    _write_formula_activation_summary(combined, root)
    _write_population_restructure_summary(combined, root)
    _write_usage_summary(combined, root)
    _write_trial_summary(combined, root)
    _wilcoxon_aggregate(combined, "hv", higher_is_better=True).to_csv(
        root / "wilcoxon_aggregate_hv.csv", index=False, encoding="utf-8-sig"
    )
    _wilcoxon_aggregate(combined, "igd_plus", higher_is_better=False).to_csv(
        root / "wilcoxon_aggregate_igd_plus.csv", index=False, encoding="utf-8-sig"
    )
    (root / "wilcoxon_tables.md").write_text(
        _suite_wilcoxon_markdown(combined, dimensions), encoding="utf-8"
    )
    export_ablation_excel(combined, root)
    return combined
