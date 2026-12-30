"""消融实验命令行入口。

具体协议、指标和运行循环分别位于 ``protocol.py``、``metrics.py`` 和
``runner.py``，本文件只保留命令行参数解析。
"""

from __future__ import annotations

import argparse

from .protocol import AblationConfig, DEFAULT_DIMENSIONS, parse_dimension_list
from .runner import run_experiment, run_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the seven-DTLZ ablation experiment")
    parser.add_argument("--n-vars", type=int, default=None)
    parser.add_argument("--n-vars-list", default=None)
    parser.add_argument("--n-objs", type=int, default=3)
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--number-of-results", type=int, default=25)
    parser.add_argument("--backend-mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--llm-max-retries", type=int, default=4)
    parser.add_argument("--llm-retry-backoff", type=float, default=2.0)
    parser.add_argument("--llm-min-request-interval", type=float, default=0.5)
    parser.add_argument("--llm-failure-mode", choices=["raise", "fallback"], default="raise")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output-dir", default="outputs/ablation")
    args = parser.parse_args()
    config = AblationConfig(
        n_var=args.n_vars or DEFAULT_DIMENSIONS[0],
        n_objs=args.n_objs,
        independent_runs=args.runs,
        number_of_results=args.number_of_results,
        backend_mode=args.backend_mode,
        llm_max_retries=args.llm_max_retries,
        llm_retry_backoff=args.llm_retry_backoff,
        llm_min_request_interval=args.llm_min_request_interval,
        llm_failure_mode=args.llm_failure_mode,
        iterations=args.iterations,
        device=args.device,
        output_dir=args.output_dir,
    )
    if args.n_vars_list:
        run_suite(parse_dimension_list(args.n_vars_list), config, args.output_dir)
    else:
        run_experiment(config)


if __name__ == "__main__":
    main()

