"""顶层一键运行脚本：水下机器人（AUV）四目标昂贵工程优化问题对比实验与顶刊配图/动图生成。

示例：
    # 1. 快速单种子冒烟验证 + 生成全套 6 组论文配图与 3D 动图
    python run_auv_engineering.py --runs 1 --llm-mode rule --workers 1 --output-dir outputs/auv_smoke_check

    # 2. 正式 25-Seed 工程对比实验（分批运行防 API 限流，共用同一断点目录）
    python run_auv_engineering.py --algorithms RVMM,DirHV-EGO,EM-SAEA,SAMOEA-TL2M --workers 8
    python run_auv_engineering.py --algorithms Full,LLM-SAEA --llm-mode llm --workers 2

    # 3. 仅基于已有断点重新导出 Excel 和所有图片/动图
    python run_auv_engineering.py --export-only
"""

from __future__ import annotations

import argparse

from multiagent_saea.experiments.engineering_benchmark import (
    DEFAULT_ENGINEERING_OUTPUT,
    ENGINEERING_ALGORITHMS,
    EngineeringConfig,
    run_engineering_suite,
)
from multiagent_saea.problems import ENGINEERING_PROBLEMS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AUV multi-objective engineering benchmarks & generate IEEE figures.")
    parser.add_argument("--problems", type=str, default=",".join(ENGINEERING_PROBLEMS))
    parser.add_argument("--algorithms", type=str, default=",".join(ENGINEERING_ALGORITHMS))
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--total-evals", type=int, default=600)
    parser.add_argument("--init-evals", type=int, default=100)
    parser.add_argument("--pop-size", type=int, default=50)
    parser.add_argument("--results", type=int, default=25)
    parser.add_argument("--infill-size", type=int, default=5)
    parser.add_argument("--llm-mode", type=str, choices=("llm", "rule"), default="llm")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_ENGINEERING_OUTPUT))
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    problems = tuple(p.strip() for p in args.problems.split(",") if p.strip())
    algorithms = tuple(a.strip() for a in args.algorithms.split(",") if a.strip())
    config = EngineeringConfig(
        problems=problems,
        algorithms=algorithms,
        independent_runs=args.runs,
        total_evaluations=args.total_evals,
        initial_evaluations=args.init_evals,
        population_size=args.pop_size,
        number_of_results=args.results,
        infill_size=args.infill_size,
        llm_backend_mode=args.llm_mode,
        parallel_workers=args.workers,
        device=args.device,
        output_dir=args.output_dir,
    )
    print(f"problems={config.problems}", flush=True)
    print(f"algorithms={config.algorithms}", flush=True)
    print(f"runs={config.independent_runs} budget={config.total_evaluations} llm_mode={config.llm_backend_mode}", flush=True)
    print(f"output_dir={config.output_dir}", flush=True)
    run_engineering_suite(
        config,
        export_only=args.export_only,
        plot_only=args.plot_only,
        include_gif=not args.no_gif,
    )


if __name__ == "__main__":
    main()
