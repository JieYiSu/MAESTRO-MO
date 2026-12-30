"""直接运行三个决策维度的 Multi-Agent SAEA-NSGA-III 消融实验。

架构包含 1 个主 Agent（Main Coordinator）与 3 个专职创新子 Agent：
- 演化参数子 Agent（evolution）：根据诊断调节 SBX/PM 连续参数；
- 种群与参考流形子 Agent（population）：执行参考方向驱动的种群重构（Active-Manifold NSGA-III）；
- 异构代理模型子 Agent（surrogate）：合成 GP + 线性趋势 RBF + ARD 异构代理架构并调节参考方向采集权重。

默认使用 `.env` 中配置的 LLM 后端，且三个专职子 Agent 在每轮刷新中并发执行。
将 ``BACKEND_MODE`` 改为 ``"rule"`` 可运行不调用外部网络的离线确定性复现实验。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from multiagent_saea.agents.backend import LLMRequestError
from multiagent_saea.experiments.protocol import AblationConfig
from multiagent_saea.experiments.runner import run_suite
from multiagent_saea.runtime.types import SPECIALIST_TRACKS


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ABLATION_DIMENSIONS = (10, 30, 50)

BACKEND_MODE = "llm"
TOTAL_EVALUATIONS = 600
ITERATIONS = 20
POPULATION_SIZE = 50
INDEPENDENT_RUNS = 25
NUMBER_OF_RESULTS = 25
N_OBJECTIVES = 4
DEVICE = "cuda"
LLM_MAX_RETRIES = 4
LLM_RETRY_BACKOFF = 2.0
LLM_MIN_REQUEST_INTERVAL = 1.0
LLM_FAILURE_MODE = "raise"
PARALLEL_WORKERS = 2

# 每 50 个真实评估分诊一次；每隔 4 次分诊（eval = 100, 300, 500）触发一轮主从多智能体刷新，
# 均匀覆盖早期 LOO 校准阶段、中期流形/模型重构阶段与后期在线记忆回放精细收敛阶段（共 3 轮 × 4 请求 = 12 次调用）。
DISPATCH_INTERVAL = 50
LLM_REFRESH_PERIOD = 4
LLM_ARBITER_PERIOD = 1
LLM_MAX_TOKENS = 1280
LLM_MAX_FORMAT_ATTEMPTS = 1
LLM_CACHE_SIZE = 0
LLM_JOB_RETRIES = 2

# 1 个主 Agent 协同器 + 3 个专职创新子 Agent（evolution, population, surrogate）
USE_COORDINATOR_AGENT = True
SPECIALIST_SUBAGENTS = SPECIALIST_TRACKS

# 新策略先经过 1 个真实批次（25 次评估）短周期试运行，HV 负向退化立即回滚或局部回滚。
# v41 的结构策略由参考方向父代重构直接执行，公式激活计数保持为兼容诊断字段。
POLICY_TRIAL_EVALUATIONS = 25
POLICY_TRIAL_REJECT_THRESHOLD = 0.0
FORMULA_TRIAL_REJECT_THRESHOLD = 0.0
POLICY_UPDATE_RATE = 0.65

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "ablation_suite_llm_v45_lhs100_m4_r25"
)
BUDGET_EQUALIZATION = True


def build_ablation_config() -> AblationConfig:
    """构造正式主-从多智能体等预算消融实验配置。"""

    return AblationConfig(
        total_evaluations=TOTAL_EVALUATIONS,
        iterations=ITERATIONS,
        population_size=POPULATION_SIZE,
        independent_runs=INDEPENDENT_RUNS,
        number_of_results=NUMBER_OF_RESULTS,
        n_var=DEFAULT_ABLATION_DIMENSIONS[0],
        n_objs=N_OBJECTIVES,
        device=DEVICE,
        backend_mode=BACKEND_MODE,
        specialist_tracks=SPECIALIST_SUBAGENTS,
        use_coordinator_agent=USE_COORDINATOR_AGENT,
        llm_max_retries=LLM_MAX_RETRIES,
        llm_retry_backoff=LLM_RETRY_BACKOFF,
        llm_min_request_interval=LLM_MIN_REQUEST_INTERVAL,
        llm_failure_mode=LLM_FAILURE_MODE,
        parallel_workers=PARALLEL_WORKERS,
        dispatch_interval=DISPATCH_INTERVAL,
        llm_refresh_period=LLM_REFRESH_PERIOD,
        llm_arbiter_period=LLM_ARBITER_PERIOD,
        llm_max_tokens=LLM_MAX_TOKENS,
        llm_max_format_attempts=LLM_MAX_FORMAT_ATTEMPTS,
        llm_cache_size=LLM_CACHE_SIZE,
        llm_job_retries=LLM_JOB_RETRIES,
        budget_equalization=BUDGET_EQUALIZATION,
        policy_trial_evaluations=POLICY_TRIAL_EVALUATIONS,
        policy_trial_reject_threshold=POLICY_TRIAL_REJECT_THRESHOLD,
        formula_trial_reject_threshold=FORMULA_TRIAL_REJECT_THRESHOLD,
        policy_update_rate=POLICY_UPDATE_RATE,
        output_dir=str(OUTPUT_DIR),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Agent SAEA-NSGA-III ablation suite.")
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. cpu, cuda)")
    parser.add_argument("--workers", type=int, default=None, help="Override parallel worker count")
    parser.add_argument("--min-interval", type=float, default=None, help="Override LLM minimum request interval")
    parser.add_argument("--variants", type=str, default=None, help="Comma-separated variants subset")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    args = parser.parse_args(argv if argv is not None else [])

    config = build_ablation_config()
    overrides = {}
    if args.device is not None:
        overrides["device"] = args.device
    if args.workers is not None:
        overrides["parallel_workers"] = args.workers
    if args.min_interval is not None:
        overrides["llm_min_request_interval"] = args.min_interval
    if args.variants is not None:
        parsed_variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
        if parsed_variants:
            overrides["variants"] = parsed_variants
    target_output_dir = OUTPUT_DIR
    if args.output_dir is not None:
        target_output_dir = Path(args.output_dir)
        overrides["output_dir"] = str(target_output_dir)
    if overrides:
        config = replace(config, **overrides)

    print(f"backend_mode={config.backend_mode}")
    print(f"device={config.device} workers={config.parallel_workers} min_interval={config.llm_min_request_interval}")
    print(f"variants={config.variants}")
    print(f"output_dir={config.output_dir}")
    print(
        f"multi_agent_hierarchy=1_main_coordinator+{len(config.specialist_tracks)}_subagents({','.join(config.specialist_tracks)})"
    )
    try:
        run_suite(list(DEFAULT_ABLATION_DIMENSIONS), config, target_output_dir)
    except LLMRequestError as exc:
        raise SystemExit(f"实验已暂停。{exc}\n再次运行时将从已完成的断点继续。") from None
    print("ablation experiment completed")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
