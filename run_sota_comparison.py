"""顶层一键运行脚本：5 个近三年 SOTA 代理辅助多目标算法 vs v45 Full 对比实验。

示例：
    # 1. 正式 25-seed 全维度对比实验（复用 v45 Full 已有 DeepSeek LLM 结果）
    python run_sota_comparison.py

    # 2. 快速单种子冒烟验证（零 API 费用）
    python run_sota_comparison.py --dimensions 10,50 --problems DTLZ1,DTLZ2,DTLZ7 --runs 1 --llm-mode rule --output-dir outputs/sota_smoke_check

    # 3. 仅基于已有 checkpoint 重新导出 Excel 论文表格
    python run_sota_comparison.py --export-only
"""

from __future__ import annotations

import argparse
from pathlib import Path

from multiagent_saea.baselines import SOTA_ALGORITHMS
from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS, parse_dimension_list
from multiagent_saea.experiments.sota_comparison import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_V45_RAW_CSV,
    SOTAComparisonConfig,
    run_sota_suite,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 5 recent SOTA SAEA baselines vs v45 Full.")
    parser.add_argument("--dimensions", type=str, default="10,30,50", help="Comma-separated dimensions, e.g. 10,30,50")
    parser.add_argument(
        "--problems",
        type=str,
        default=",".join(DTLZ_PROBLEMS),
        help="Comma-separated DTLZ problems",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default=",".join(SOTA_ALGORITHMS),
        help=f"Comma-separated algorithms from {(*SOTA_ALGORITHMS, 'Full')}",
    )
    parser.add_argument("--runs", type=int, default=25, help="Independent runs per setting")
    parser.add_argument("--n-objs", type=int, default=4, help="Number of objectives")
    parser.add_argument("--total-evals", type=int, default=600, help="Total true evaluations")
    parser.add_argument("--init-evals", type=int, default=100, help="Initial LHS evaluations")
    parser.add_argument("--pop-size", type=int, default=50, help="Internal evolutionary population size")
    parser.add_argument("--results", type=int, default=25, help="Final representative solution count")
    parser.add_argument("--infill-size", type=int, default=5, help="Native infill batch size for SOTA baselines")
    parser.add_argument("--w-max", type=int, default=20, help="Internal surrogate evolution generations")
    parser.add_argument("--llm-mode", type=str, choices=("llm", "rule"), default="llm", help="Backend mode for LLM-SAEA / Full")
    parser.add_argument("--min-interval", type=float, default=1.0, help="Minimum request interval for DeepSeek LLM")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for EvoX problem evaluation")
    parser.add_argument("--full-csv", type=str, default=str(DEFAULT_V45_RAW_CSV), help="Read-only v45 Full raw_results.csv")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--export-only", action="store_true", help="Only export tables from existing checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dimensions = tuple(parse_dimension_list(args.dimensions))
    problems = tuple(p.strip() for p in args.problems.split(",") if p.strip())
    algorithms = tuple(a.strip() for a in args.algorithms.split(",") if a.strip())

    config = SOTAComparisonConfig(
        dimensions=dimensions,
        problems=problems,
        algorithms=algorithms,
        independent_runs=args.runs,
        n_objs=args.n_objs,
        total_evaluations=args.total_evals,
        initial_evaluations=args.init_evals,
        population_size=args.pop_size,
        number_of_results=args.results,
        infill_size=args.infill_size,
        w_max=args.w_max,
        llm_backend_mode=args.llm_mode,
        llm_min_request_interval=args.min_interval,
        parallel_workers=args.workers,
        device=args.device,
        full_reference_csv=args.full_csv,
        output_dir=args.output_dir,
    )
    print(f"algorithms={config.algorithms}", flush=True)
    print(f"dimensions={config.dimensions} problems={config.problems} runs={config.independent_runs}", flush=True)
    print(f"budget={config.total_evaluations} (init={config.initial_evaluations}, infill={config.infill_size})", flush=True)
    print(f"full_reference_csv={Path(config.full_reference_csv)}", flush=True)
    print(f"output_dir={Path(config.output_dir)}", flush=True)
    run_sota_suite(config, export_only=args.export_only)


if __name__ == "__main__":
    main()
