"""5 个近三年 SOTA 代理辅助多目标算法 vs v45 Full 对比实验运行器与论文表格导出器。

核心特性：
1. 严格保持各 SOTA 基线论文原生 infill 批大小（默认 ``mu=5``，末轮截断到精确 ``600`` FEs）。
2. 统一调用 ``multiagent_saea.experiments.metrics._metrics``（``moocore`` 精确 HV 与 IGD+）。
3. 只读复用 v45 正式 25-seed DeepSeek LLM ``raw_results.csv`` 中的 ``Full`` 结果（零额外 API 费用）。
4. 严格遵循 PlatEMO / IEEE TEVC Wilcoxon 符号约定：
   - ``+``：对应对比算法显著优于 ``Full``（``Full`` 显著更差）
   - ``-``：对应对比算法显著劣于 ``Full``（``Full`` 显著更优）
   - ``=``：无显著差异（双侧配对 Wilcoxon signed-rank test，alpha=0.05）
5. 支持 ``checkpoint.jsonl`` 断点续跑、多进程并行与共享 DeepSeek 节流时钟。
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import json
import multiprocessing
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import torch

from evox.core import Problem

from ..agents.backend import OpenAICompatibleBackend, RuleBasedBackend
from ..agents.controller import ReliabilityDispatcher, UnifiedAgentController
from ..agents.rag import StateAwareRAG
from ..baselines import SOTA_ALGORITHMS, create_sota_algorithm
from ..optimization.nsga2 import BudgetedNSGA3
from ..runtime.types import SPECIALIST_TRACKS
from ..runtime.workflow import AdaptiveEvoXRunner
from .engineering_plots import ALG_COLORS, ALG_LABELS
from .metrics import _benchmark_reference, _igd_plus, _metrics, _normalized_hv, _select_result_set
from .protocol import DTLZ_PROBLEMS
from .reporting import PROPOSED_ALGORITHM_NAME, display_variant_name, wilcoxon_relation

ALL_COMPARISON_ALGORITHMS = (*SOTA_ALGORITHMS, "Full")


DEFAULT_V45_LHS_RAW_CSV = Path("outputs") / "ablation_suite_llm_v45_lhs100_m4_r25" / "raw_results.csv"
DEFAULT_V45_LEGACY_RAW_CSV = (
    Path("outputs")
    / "ablation_suite_llm_v45_loo_portfolio_directional_coevolution_episodic_memory_m4_r25"
    / "raw_results.csv"
)
DEFAULT_V45_RAW_CSV = DEFAULT_V45_LHS_RAW_CSV if DEFAULT_V45_LHS_RAW_CSV.exists() else DEFAULT_V45_LEGACY_RAW_CSV
DEFAULT_OUTPUT_DIR = Path("outputs") / "sota_comparison_v45_lhs100_m4_r25"

# 论文三线表样式（与 v45 paper_ablation_tables_v45.xlsx 完全统一）
_FONT_NAME = "Times New Roman"
_FONT_HEADER = Font(name=_FONT_NAME, size=10, bold=True, color="1A1A1A")
_FONT_BODY = Font(name=_FONT_NAME, size=10, bold=False, color="1A1A1A")
_FONT_BEST = Font(name=_FONT_NAME, size=10, bold=True, color="0B3D6B")
_FONT_SUBTOTAL = Font(name=_FONT_NAME, size=10, bold=True, italic=True, color="1A1A1A")
_FONT_TOTAL = Font(name=_FONT_NAME, size=10, bold=True, color="0B3D6B")
_FONT_NOTE = Font(name=_FONT_NAME, size=9, italic=True, color="555555")
_FONT_SECTION = Font(name=_FONT_NAME, size=11, bold=True, color="0B3D6B")

_FILL_HEADER = PatternFill(start_color="F2F4F8", end_color="F2F4F8", fill_type="solid")
_FILL_BEST = PatternFill(start_color="EAF2FA", end_color="EAF2FA", fill_type="solid")
_FILL_SUBTOTAL = PatternFill(start_color="F8F9FB", end_color="F8F9FB", fill_type="solid")
_FILL_TOTAL = PatternFill(start_color="E2ECF6", end_color="E2ECF6", fill_type="solid")

_THICK = Side(border_style="medium", color="1A1A1A")
_THIN = Side(border_style="thin", color="1A1A1A")
_LIGHT = Side(border_style="thin", color="B8C2CC")
_NONE = Side(border_style=None)

_ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


@dataclass(frozen=True)
class SOTAComparisonConfig:
    dimensions: tuple[int, ...] = (10, 30, 50)
    problems: tuple[str, ...] = tuple(DTLZ_PROBLEMS)
    algorithms: tuple[str, ...] = SOTA_ALGORITHMS
    independent_runs: int = 25
    n_objs: int = 4
    total_evaluations: int = 600
    initial_evaluations: int = 100
    population_size: int = 50
    number_of_results: int = 25
    infill_size: int = 5
    w_max: int = 20
    llm_backend_mode: str = "llm"
    llm_decision_slots: int = 6
    llm_max_retries: int = 4
    llm_retry_backoff: float = 2.0
    llm_min_request_interval: float = 1.0
    llm_failure_mode: str = "raise"
    parallel_workers: int = 4
    device: str = "cpu"
    full_reference_csv: str = str(DEFAULT_V45_RAW_CSV)
    output_dir: str = str(DEFAULT_OUTPUT_DIR)

    def __post_init__(self) -> None:
        if not self.dimensions or any(int(d) < 1 for d in self.dimensions):
            raise ValueError("dimensions must contain positive integers")
        if not self.problems or any(p not in DTLZ_PROBLEMS for p in self.problems):
            raise ValueError("problems must contain valid DTLZ names")
        if not self.algorithms or any(a not in ALL_COMPARISON_ALGORITHMS for a in self.algorithms):
            raise ValueError(f"algorithms must be chosen from {ALL_COMPARISON_ALGORITHMS}")
        if self.independent_runs < 1 or self.parallel_workers < 1:
            raise ValueError("independent_runs and parallel_workers must be positive")
        if self.llm_backend_mode not in {"llm", "rule"}:
            raise ValueError("llm_backend_mode must be 'llm' or 'rule'")
        if self.initial_evaluations < 1 or self.total_evaluations <= self.initial_evaluations:
            raise ValueError("total_evaluations must exceed initial_evaluations")


_worker_llm_saea_backend: OpenAICompatibleBackend | None = None
_worker_full_backend: OpenAICompatibleBackend | None = None


def _init_worker(config: SOTAComparisonConfig, shared_request_clock) -> None:
    global _worker_llm_saea_backend, _worker_full_backend
    if config.llm_backend_mode == "llm" and "LLM-SAEA" in config.algorithms:
        _worker_llm_saea_backend = OpenAICompatibleBackend.from_env(
            max_retries=config.llm_max_retries,
            retry_backoff=config.llm_retry_backoff,
            min_request_interval=config.llm_min_request_interval,
            failure_mode=config.llm_failure_mode,
            max_tokens=384,
            max_format_attempts=1,
            cache_size=0,
        )
        _worker_llm_saea_backend.shared_request_clock = shared_request_clock
    else:
        _worker_llm_saea_backend = None
    if config.llm_backend_mode == "llm" and "Full" in config.algorithms:
        _worker_full_backend = OpenAICompatibleBackend.from_env(
            max_retries=config.llm_max_retries,
            retry_backoff=config.llm_retry_backoff,
            min_request_interval=config.llm_min_request_interval,
            failure_mode=config.llm_failure_mode,
            max_tokens=1280,
            max_format_attempts=1,
            cache_size=0,
        )
        _worker_full_backend.shared_request_clock = shared_request_clock
    else:
        _worker_full_backend = None


class _DTLZRecordingProblem(Problem):
    """零侵入 DTLZ 真实评估记录代理：记录每次真实 (x, y) 以精确计算 100->600 FEs HV / IGD+ 收敛轨迹。"""

    def __init__(self, inner: Any) -> None:
        super().__init__()
        self._inner = inner
        self.d = int(inner.d)
        self.m = int(inner.m)
        self.lb = getattr(inner, "lb", torch.zeros(self.d))
        self.ub = getattr(inner, "ub", torch.ones(self.d))
        self.history_x: list[torch.Tensor] = []
        self.history_y: list[torch.Tensor] = []

    def pf(self) -> torch.Tensor:
        return self._inner.pf()

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        y = self._inner.evaluate(pop)
        x_t = pop.detach().cpu().float()
        y_t = y.detach().cpu().float()
        if x_t.ndim == 1:
            x_t = x_t.unsqueeze(0)
        if y_t.ndim == 1:
            y_t = y_t.unsqueeze(0)
        self.history_x.append(x_t)
        self.history_y.append(y_t)
        return y

    def stacked_history(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.history_x:
            return torch.empty((0, self.d)), torch.empty((0, self.m))
        return torch.cat(self.history_x, dim=0), torch.cat(self.history_y, dim=0)


def _compute_dtlz_convergence_history(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    inner_problem: Any,
    initial: int,
    total: int,
    number_of_results: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """使用与 metrics._metrics 完全相同的参考点与 PF* 精确计算 100->600 FEs 每 50 FEs 的 HV / IGD+。"""

    n = int(y_all.shape[0])
    if n == 0:
        return {}, {}
    checkpoints = list(range(int(initial), int(total) + 1, 50))
    if int(total) not in checkpoints:
        checkpoints.append(int(total))
    pareto_front = inner_problem.pf().detach().cpu().to(dtype=y_all.dtype)
    reference = _benchmark_reference(type(inner_problem), int(inner_problem.d), int(inner_problem.m))
    hv_hist: dict[str, float] = {}
    igd_hist: dict[str, float] = {}
    for fe in checkpoints:
        if fe > n:
            continue
        k = min(int(number_of_results), fe)
        res_y = _select_result_set(x_all[:fe], y_all[:fe], k)
        hv_hist[str(fe)] = round(float(_normalized_hv(res_y.numpy(), reference)), 6)
        igd_hist[str(fe)] = round(float(_igd_plus(res_y, pareto_front)), 6)
    return hv_hist, igd_hist


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _checkpoint_key(record: dict[str, Any]) -> tuple[int, str, str, int]:
    return (
        int(record["n_var"]),
        str(record["problem"]),
        str(record["variant"]),
        int(record["seed"]),
    )


def _audit_record(record: dict[str, Any], config: SOTAComparisonConfig) -> None:
    if int(round(float(record["true_evaluations"]))) != config.total_evaluations:
        raise ValueError(
            f"{_checkpoint_key(record)} true_evaluations mismatch: "
            f"expected {config.total_evaluations}, got {record['true_evaluations']}"
        )
    if int(round(float(record["number_of_results"]))) != config.number_of_results:
        raise ValueError(
            f"{_checkpoint_key(record)} number_of_results mismatch: "
            f"expected {config.number_of_results}, got {record['number_of_results']}"
        )
    if record["variant"] in {"LLM-SAEA", "Full"} and record.get("backend_mode") == "llm":
        expected_calls = 2 * config.llm_decision_slots if record["variant"] == "LLM-SAEA" else 12
        if int(record.get("llm_calls", -1)) != expected_calls:
            raise ValueError(
                f"{_checkpoint_key(record)} llm_calls mismatch: "
                f"expected {expected_calls}, got {record.get('llm_calls')}"
            )


def run_one_sota(
    algorithm_name: str,
    problem_name: str,
    n_var: int,
    seed: int,
    config: SOTAComparisonConfig,
    llm_backend: Any | None = None,
) -> dict[str, Any]:
    """执行单个 SOTA 算法或 Full (MAESTRO-MO) 的单次独立运行并返回含收敛轨迹的统一指标记录。"""

    _set_seed(seed)
    inner_problem = DTLZ_PROBLEMS[problem_name](d=int(n_var), m=int(config.n_objs))
    rec_problem = _DTLZRecordingProblem(inner_problem)
    lb = getattr(inner_problem, "lb", torch.zeros(n_var))
    ub = getattr(inner_problem, "ub", torch.ones(n_var))
    usage_before = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
    backend_mode = "surrogate"
    active_backend = llm_backend

    t0 = time.perf_counter()
    if algorithm_name == "Full":
        backend_mode = config.llm_backend_mode
        if active_backend is None:
            if config.llm_backend_mode == "rule":
                active_backend = RuleBasedBackend()
            else:
                active_backend = OpenAICompatibleBackend.from_env(
                    max_retries=config.llm_max_retries,
                    retry_backoff=config.llm_retry_backoff,
                    min_request_interval=config.llm_min_request_interval,
                    failure_mode=config.llm_failure_mode,
                    max_tokens=1280,
                    max_format_attempts=1,
                    cache_size=0,
                )
        if hasattr(active_backend, "usage_snapshot"):
            usage_before = dict(active_backend.usage_snapshot())
        device = torch.device(config.device if config.device == "cpu" or torch.cuda.is_available() else "cpu")
        remaining = config.total_evaluations - config.initial_evaluations
        if remaining % 25 == 0 and remaining >= 25:
            iterations = remaining // 25
            exact_batch = 25
        else:
            iterations = 1
            exact_batch = remaining
        pool_size = max(config.population_size * 2, exact_batch)
        if pool_size % 2:
            pool_size += 1
        algorithm = BudgetedNSGA3(
            pop_size=config.population_size,
            n_objs=int(config.n_objs),
            lb=lb.to(device=device),
            ub=ub.to(device=device),
            offspring_pool_size=pool_size,
            exact_batch_size=exact_batch,
            initial_evaluation_size=config.initial_evaluations,
            max_true_evaluations=config.total_evaluations,
            use_surrogate=True,
            selection_mode="adaptive_nsga3",
            allow_formula_innovation=True,
            use_coordinated_portfolio=True,
            use_episodic_memory=True,
            adaptive_batch_size=True,
            initial_sampling="lhs",
            initial_seed=seed,
        )
        dispatcher = ReliabilityDispatcher(
            search_threshold=0.55,
            surrogate_threshold=0.55,
            population_threshold=0.50,
            include_population_track=True,
        )
        controller = UnifiedAgentController(
            backend=active_backend,
            rag=StateAwareRAG(include_priors=True, enable_online=True),
            dispatcher=dispatcher,
            innovation_mode="innovate",
            refresh_period=4,
            arbiter_period=1,
            adaptive_coordination=True,
            budget_equalization=True,
            specialist_tracks=SPECIALIST_TRACKS,
            use_coordinator_agent=True,
            structure_mode="dual_synthesis",
            allow_population_innovation=True,
        )
        runner = AdaptiveEvoXRunner(
            algorithm=algorithm,
            problem=rec_problem,
            controller=controller,
            dispatch_interval=50,
            device=device,
            trial_evaluations=exact_batch,
            trial_reject_threshold=0.0,
            formula_trial_reject_threshold=0.0,
            policy_update_rate=0.65,
        )
        runner.run(iterations)
        infill_used = exact_batch
        extra_stats_obj: dict[str, Any] = {
            "surrogate_family": str(algorithm.surrogate.surrogate_family),
            "adaptive_subbatch_updates": int(getattr(algorithm, "adaptive_subbatch_updates", 0)),
        }
    else:
        extra_kwargs: dict[str, Any] = {}
        if algorithm_name == "LLM-SAEA":
            backend_mode = config.llm_backend_mode
            extra_kwargs = {
                "backend_mode": config.llm_backend_mode,
                "llm_backend": active_backend,
                "n_decision_slots": config.llm_decision_slots,
                "llm_failure_mode": config.llm_failure_mode,
            }
            if active_backend is not None and hasattr(active_backend, "usage_snapshot"):
                usage_before = dict(active_backend.usage_snapshot())
        algorithm = create_sota_algorithm(
            algorithm_name,
            pop_size=config.population_size,
            lb=lb,
            ub=ub,
            n_objs=config.n_objs,
            initial_evaluations=config.initial_evaluations,
            max_true_evaluations=config.total_evaluations,
            infill_size=config.infill_size,
            w_max=config.w_max,
            seed=seed,
            device=config.device,
            **extra_kwargs,
        )
        algorithm.run(rec_problem)
        infill_used = int(config.infill_size)
        extra_stats_obj = dict(algorithm.extra_stats)

    elapsed = time.perf_counter() - t0
    metrics = _metrics(inner_problem, algorithm, config.number_of_results)
    x_all, y_all = rec_problem.stacked_history()
    if x_all.shape[0] > config.total_evaluations:
        x_all = x_all[: config.total_evaluations]
        y_all = y_all[: config.total_evaluations]
    hv_history, igd_history = _compute_dtlz_convergence_history(
        x_all,
        y_all,
        inner_problem,
        config.initial_evaluations,
        config.total_evaluations,
        config.number_of_results,
    )

    usage_delta = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
    if algorithm_name in {"LLM-SAEA", "Full"} and active_backend is not None and hasattr(active_backend, "usage_snapshot"):
        after = active_backend.usage_snapshot()
        usage_delta = {k: int(after.get(k, 0)) - int(usage_before.get(k, 0)) for k in usage_delta}

    record: dict[str, Any] = {
        "n_var": int(n_var),
        "n_objs": int(config.n_objs),
        "problem": problem_name,
        "variant": algorithm_name,
        "seed": int(seed),
        "hv": float(metrics["hv"]),
        "igd_plus": float(metrics["igd_plus"]),
        "true_evaluations": float(metrics["true_evaluations"]),
        "number_of_results": float(metrics["number_of_results"]),
        "infill_size": infill_used,
        "backend_mode": backend_mode,
        "llm_calls": int(usage_delta["calls"]),
        "llm_prompt_tokens": int(usage_delta["prompt_tokens"]),
        "llm_completion_tokens": int(usage_delta["completion_tokens"]),
        "llm_failures": int(usage_delta["failures"]),
        "runtime_sec": round(float(elapsed), 4),
        "extra_stats": json.dumps(extra_stats_obj, ensure_ascii=False),
        "hv_history": hv_history,
        "igd_plus_history": igd_history,
    }
    _audit_record(record, config)
    return record


def _worker_task(args: tuple[str, str, int, int, SOTAComparisonConfig]) -> dict[str, Any]:
    alg, prob, dim, seed, cfg = args
    backend = None
    if alg == "LLM-SAEA":
        backend = _worker_llm_saea_backend
    elif alg == "Full":
        backend = _worker_full_backend
    return run_one_sota(
        alg,
        prob,
        dim,
        seed,
        cfg,
        llm_backend=backend,
    )


def _load_checkpoint(
    path: Path,
    config: SOTAComparisonConfig,
    *,
    include_all_algorithms: bool = False,
) -> dict[tuple[int, str, str, int], dict[str, Any]]:
    records: dict[tuple[int, str, str, int], dict[str, Any]] = {}
    if not path.exists():
        return records
    allowed_dims = {int(d) for d in config.dimensions}
    allowed_probs = set(config.problems)
    allowed_algs = set(ALL_COMPARISON_ALGORITHMS) if include_all_algorithms else set(config.algorithms)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            int(rec.get("n_var", -1)) in allowed_dims
            and str(rec.get("problem")) in allowed_probs
            and str(rec.get("variant")) in allowed_algs
            and 0 <= int(rec.get("seed", -1)) < config.independent_runs
            and int(round(float(rec.get("true_evaluations", -1)))) == config.total_evaluations
            and int(round(float(rec.get("number_of_results", -1)))) == config.number_of_results
        ):
            if rec.get("variant") in {"LLM-SAEA", "Full"} and rec.get("backend_mode") != config.llm_backend_mode:
                continue
            records[_checkpoint_key(rec)] = rec
    return records


def load_v45_full_rows(config: SOTAComparisonConfig) -> pd.DataFrame:
    """只读读取 v45 正式 25-seed DeepSeek LLM raw_results.csv 中的 Full 行。"""

    csv_path = Path(config.full_reference_csv)
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    sub = df[
        (df["variant"] == "Full")
        & (df["n_var"].isin(list(config.dimensions)))
        & (df["problem"].isin(list(config.problems)))
        & (df["seed"] < config.independent_runs)
    ].copy()
    if sub.empty:
        return sub
    keep_cols = [
        "n_var", "n_objs", "problem", "variant", "seed",
        "hv", "igd_plus", "true_evaluations", "number_of_results",
        "backend_mode", "llm_calls", "llm_prompt_tokens", "llm_completion_tokens", "llm_failures",
    ]
    for col in keep_cols:
        if col not in sub.columns:
            sub[col] = 0
    sub = sub[keep_cols].copy()
    sub["infill_size"] = 25
    sub["runtime_sec"] = np.nan
    sub["extra_stats"] = "{}"
    return sub


def _ordered_algorithms(df: pd.DataFrame, config: SOTAComparisonConfig) -> list[str]:
    present = set(df["variant"].astype(str).unique())
    ordered = [a for a in SOTA_ALGORITHMS if a in present]
    if "Full" in present:
        ordered.append("Full")
    return ordered


def _platemo_sign(baseline_vals: np.ndarray, full_vals: np.ndarray, higher_is_better: bool) -> str:
    """PlatEMO / IEEE TEVC 约定：+ 表示对比算法更优，- 表示 Full 更优，= 表示无显著差异。"""

    return wilcoxon_relation(baseline_vals, full_vals, higher_is_better=higher_is_better, alpha=0.05)


def _fmt_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _build_metric_sheet(
    wb: openpyxl.Workbook,
    df: pd.DataFrame,
    title: str,
    metric: str,
    higher_is_better: bool,
    caption: str,
    algorithms: list[str],
    dimensions: list[int],
    problems: list[str],
) -> dict[str, str]:
    ws = wb.create_sheet(title=title)
    ws.views.sheetView[0].showGridLines = True
    baselines = [a for a in algorithms if a != "Full"]
    has_full = "Full" in algorithms

    n_cols = 2 + len(algorithms)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    cap_cell = ws.cell(row=1, column=1, value=caption)
    cap_cell.font = _FONT_SECTION
    cap_cell.alignment = _ALIGN_LEFT
    ws.row_dimensions[1].height = 24

    headers = ["Dim", "Problem", *(display_variant_name(a) for a in algorithms)]
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=2, column=c_idx, value=h)
        cell.font = _FONT_HEADER
        cell.fill = _FILL_HEADER
        cell.alignment = _ALIGN_CENTER
        cell.border = Border(top=_THICK, bottom=_THIN)
    ws.row_dimensions[2].height = 24

    total_counts = {b: [0, 0, 0] for b in baselines}  # [+, -, =]
    row_cursor = 3

    for dim in dimensions:
        dim_counts = {b: [0, 0, 0] for b in baselines}
        dim_start = row_cursor

        for prob in problems:
            sub = df[(df["n_var"] == dim) & (df["problem"] == prob)]
            if sub.empty:
                continue
            means: dict[str, float] = {}
            stds: dict[str, float] = {}
            vals_map: dict[str, tuple[np.ndarray, list[int]]] = {}

            for alg in algorithms:
                g = sub[sub["variant"] == alg].sort_values("seed")
                if g.empty:
                    continue
                arr = g[metric].to_numpy(dtype=float)
                vals_map[alg] = (arr, g["seed"].astype(int).tolist())
                means[alg] = float(np.mean(arr))
                stds[alg] = float(np.std(arr, ddof=1 if arr.size > 1 else 0))

            if not means:
                continue
            best_val = max(means.values()) if higher_is_better else min(means.values())

            ws.cell(row=row_cursor, column=1, value=f"{dim}D").alignment = _ALIGN_CENTER
            ws.cell(row=row_cursor, column=1).font = _FONT_BODY
            ws.cell(row=row_cursor, column=2, value=prob).alignment = _ALIGN_CENTER
            ws.cell(row=row_cursor, column=2).font = _FONT_BODY

            for c_idx, alg in enumerate(algorithms, start=3):
                if alg not in means:
                    cell = ws.cell(row=row_cursor, column=c_idx, value="—")
                    cell.font = _FONT_BODY
                    cell.alignment = _ALIGN_CENTER
                    continue
                text = _fmt_mean_std(means[alg], stds[alg])
                if alg != "Full" and has_full and "Full" in vals_map:
                    b_arr, b_seeds = vals_map[alg]
                    f_arr, f_seeds = vals_map["Full"]
                    if b_seeds == f_seeds and b_arr.size >= 5:
                        sign = _platemo_sign(b_arr, f_arr, higher_is_better=higher_is_better)
                    elif b_arr.size > 0 and f_arr.size > 0:
                        common = sorted(set(b_seeds).intersection(f_seeds))
                        if len(common) >= 5:
                            b_idx = [b_seeds.index(s) for s in common]
                            f_idx = [f_seeds.index(s) for s in common]
                            sign = _platemo_sign(b_arr[b_idx], f_arr[f_idx], higher_is_better=higher_is_better)
                        else:
                            sign = "="
                    else:
                        sign = "="
                    text = f"{text} ({sign})"
                    if sign == "+":
                        dim_counts[alg][0] += 1
                        total_counts[alg][0] += 1
                    elif sign == "-":
                        dim_counts[alg][1] += 1
                        total_counts[alg][1] += 1
                    else:
                        dim_counts[alg][2] += 1
                        total_counts[alg][2] += 1

                cell = ws.cell(row=row_cursor, column=c_idx, value=text)
                is_best = abs(means[alg] - best_val) <= 1e-12
                cell.font = _FONT_BEST if is_best else _FONT_BODY
                if is_best:
                    cell.fill = _FILL_BEST
                cell.alignment = _ALIGN_CENTER
                cell.border = Border(bottom=_LIGHT)
            ws.cell(row=row_cursor, column=1).border = Border(bottom=_LIGHT)
            ws.cell(row=row_cursor, column=2).border = Border(bottom=_LIGHT)
            ws.row_dimensions[row_cursor].height = 20
            row_cursor += 1

        if row_cursor > dim_start:
            ws.merge_cells(start_row=row_cursor, start_column=1, end_row=row_cursor, end_column=2)
            sub_lbl = ws.cell(row=row_cursor, column=1, value=f"Subtotal {dim}D (+/-/=)")
            sub_lbl.font = _FONT_SUBTOTAL
            sub_lbl.fill = _FILL_SUBTOTAL
            sub_lbl.alignment = _ALIGN_CENTER
            sub_lbl.border = Border(top=_THIN, bottom=_THIN)
            ws.cell(row=row_cursor, column=2).border = Border(top=_THIN, bottom=_THIN)
            for c_idx, alg in enumerate(algorithms, start=3):
                val = "—" if alg == "Full" else f"{dim_counts[alg][0]}/{dim_counts[alg][1]}/{dim_counts[alg][2]}"
                cell = ws.cell(row=row_cursor, column=c_idx, value=val)
                cell.font = _FONT_SUBTOTAL
                cell.fill = _FILL_SUBTOTAL
                cell.alignment = _ALIGN_CENTER
                cell.border = Border(top=_THIN, bottom=_THIN)
            ws.row_dimensions[row_cursor].height = 21
            row_cursor += 1

    # Total 行
    ws.merge_cells(start_row=row_cursor, start_column=1, end_row=row_cursor, end_column=2)
    tot_lbl = ws.cell(row=row_cursor, column=1, value="Total (+/-/=)")
    tot_lbl.font = _FONT_TOTAL
    tot_lbl.fill = _FILL_TOTAL
    tot_lbl.alignment = _ALIGN_CENTER
    tot_lbl.border = Border(top=_THIN, bottom=_THICK)
    ws.cell(row=row_cursor, column=2).border = Border(top=_THIN, bottom=_THICK)
    total_summary: dict[str, str] = {}
    for c_idx, alg in enumerate(algorithms, start=3):
        if alg == "Full":
            val = "Baseline (Ref)"
        else:
            p, m, e = total_counts[alg]
            val = f"{p}/{m}/{e}"
            total_summary[alg] = val
        cell = ws.cell(row=row_cursor, column=c_idx, value=val)
        cell.font = _FONT_TOTAL
        cell.fill = _FILL_TOTAL
        cell.alignment = _ALIGN_CENTER
        cell.border = Border(top=_THIN, bottom=_THICK)
    ws.row_dimensions[row_cursor].height = 23
    row_cursor += 2

    ws.merge_cells(start_row=row_cursor, start_column=1, end_row=row_cursor, end_column=n_cols)
    note = ws.cell(
        row=row_cursor,
        column=1,
        value=(
            "注：PlatEMO / IEEE TEVC Wilcoxon 双侧配对检验约定（α = 0.05）："
            f"+ 表示对应对比算法显著优于 {PROPOSED_ALGORITHM_NAME}（{PROPOSED_ALGORITHM_NAME} 显著更差）；"
            f"- 表示对应对比算法显著劣于 {PROPOSED_ALGORITHM_NAME}（{PROPOSED_ALGORITHM_NAME} 显著更优）；"
            "= 表示无显著差异。加粗浅蓝单元格表示该行最优均值。"
        ),
    )
    note.font = _FONT_NOTE
    note.alignment = _ALIGN_LEFT

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 11
    for c_idx in range(3, n_cols + 1):
        ws.column_dimensions[get_column_letter(c_idx)].width = 21
    return total_summary


def export_sota_reports(
    df: pd.DataFrame,
    config: SOTAComparisonConfig,
    output_dir: Path,
) -> Path:
    """导出 raw_results.csv、summary.csv、Wilcoxon CSV/MD 与论文 Excel 工作簿。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    df = df.drop(columns=["hv_history", "igd_plus_history"], errors="ignore")
    df = df.sort_values(["n_var", "problem", "variant", "seed"]).reset_index(drop=True)
    df.to_csv(output_dir / "raw_results.csv", index=False, encoding="utf-8-sig")

    algorithms = _ordered_algorithms(df, config)
    dimensions = sorted(df["n_var"].astype(int).unique().tolist())
    problems = [p for p in DTLZ_PROBLEMS if p in set(df["problem"].astype(str).unique())]
    baselines = [a for a in algorithms if a != "Full"]

    # summary.csv
    summary = (
        df.groupby(["n_var", "problem", "variant"], as_index=False)
        .agg(
            hv_mean=("hv", "mean"),
            hv_std=("hv", "std"),
            igd_plus_mean=("igd_plus", "mean"),
            igd_plus_std=("igd_plus", "std"),
            evals_mean=("true_evaluations", "mean"),
            runtime_mean=("runtime_sec", "mean"),
            llm_calls_mean=("llm_calls", "mean"),
        )
    )
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")

    # Wilcoxon 矩阵（PlatEMO 约定：+ = 对比算法优于 Full，- = Full 更优，= = 无显著差异）
    def make_wilcoxon_df(metric: str, higher_is_better: bool) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for dim in dimensions:
            for alg in baselines:
                row: dict[str, Any] = {"Dim": f"{dim}D", "Algorithm": alg}
                p_cnt = m_cnt = e_cnt = 0
                for prob in problems:
                    sub = df[(df["n_var"] == dim) & (df["problem"] == prob)]
                    gb = sub[sub["variant"] == alg].sort_values("seed")
                    gf = sub[sub["variant"] == "Full"].sort_values("seed")
                    common = sorted(set(gb["seed"].astype(int)).intersection(gf["seed"].astype(int)))
                    if len(common) >= 5:
                        bv = gb[gb["seed"].isin(common)][metric].to_numpy(dtype=float)
                        fv = gf[gf["seed"].isin(common)][metric].to_numpy(dtype=float)
                        rel = _platemo_sign(bv, fv, higher_is_better=higher_is_better)
                    else:
                        rel = "="
                    row[prob] = rel
                    if rel == "+":
                        p_cnt += 1
                    elif rel == "-":
                        m_cnt += 1
                    else:
                        e_cnt += 1
                row["+/-/="] = f"{p_cnt}/{m_cnt}/{e_cnt}"
                rows.append(row)
        return pd.DataFrame(rows)

    w_hv = make_wilcoxon_df("hv", True)
    w_igd = make_wilcoxon_df("igd_plus", False)
    w_hv.to_csv(output_dir / "wilcoxon_hv.csv", index=False, encoding="utf-8-sig")
    w_igd.to_csv(output_dir / "wilcoxon_igd_plus.csv", index=False, encoding="utf-8-sig")

    md_lines = [
        "# SOTA 对比实验汇总（PlatEMO `+/-/=` 约定）",
        "",
        f"`+` 表示对应对比算法显著优于 `{PROPOSED_ALGORITHM_NAME}`（`{PROPOSED_ALGORITHM_NAME}` 显著更差）；`-` 表示 `{PROPOSED_ALGORITHM_NAME}` 显著更优；`=` 表示无显著差异（α=0.05）。",
        "",
        "## HV Wilcoxon 对比表",
        "",
        w_hv.to_markdown(index=False) if not w_hv.empty else "(empty)",
        "",
        "## IGD+ Wilcoxon 对比表",
        "",
        w_igd.to_markdown(index=False) if not w_igd.empty else "(empty)",
        "",
    ]
    (output_dir / "wilcoxon_tables.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 论文级 Excel 工作簿
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    hv_totals = _build_metric_sheet(
        wb,
        df,
        title="HV_Table",
        metric="hv",
        higher_is_better=True,
        caption=f"Table I. Normalized Hypervolume (HV ↑) — SOTA Comparison (M={config.n_objs}, FEs={config.total_evaluations})",
        algorithms=algorithms,
        dimensions=dimensions,
        problems=problems,
    )
    igd_totals = _build_metric_sheet(
        wb,
        df,
        title="IGD_Plus_Table",
        metric="igd_plus",
        higher_is_better=False,
        caption=f"Table II. Inverted Generational Distance Plus (IGD+ ↓) — SOTA Comparison (M={config.n_objs}, FEs={config.total_evaluations})",
        algorithms=algorithms,
        dimensions=dimensions,
        problems=problems,
    )

    # Sheet 3: Wilcoxon_Summary
    ws_w = wb.create_sheet(title="Wilcoxon_Summary")
    ws_w.cell(
        row=1,
        column=1,
        value=f"Table III. Overall Wilcoxon Rank-Sum Summary vs. {PROPOSED_ALGORITHM_NAME} (+ = Competitor Better, - = {PROPOSED_ALGORITHM_NAME} Better, = = Tie)",
    ).font = _FONT_SECTION
    ws_w.merge_cells("A1:D1")
    for idx, h in enumerate(["Algorithm", "HV (+/-/=)", "IGD+ (+/-/=)", "Runs/Setting"], start=1):
        c = ws_w.cell(row=2, column=idx, value=h)
        c.font = _FONT_HEADER
        c.fill = _FILL_HEADER
        c.alignment = _ALIGN_CENTER
        c.border = Border(top=_THICK, bottom=_THIN)
    for r_idx, alg in enumerate(baselines, start=3):
        n_runs = int(df[df["variant"] == alg].groupby(["n_var", "problem"]).size().median()) if not df[df["variant"] == alg].empty else 0
        vals = [alg, hv_totals.get(alg, "—"), igd_totals.get(alg, "—"), n_runs]
        for c_idx, v in enumerate(vals, start=1):
            c = ws_w.cell(row=r_idx, column=c_idx, value=v)
            c.font = _FONT_BODY
            c.alignment = _ALIGN_CENTER
            c.border = Border(bottom=_THICK if r_idx == 2 + len(baselines) else _LIGHT)
    for col, width in zip("ABCD", (18, 16, 16, 14)):
        ws_w.column_dimensions[col].width = width

    # Sheet 4: Budget_Runtime_Audit
    ws_a = wb.create_sheet(title="Budget_Runtime_Audit")
    audit_headers = ["Algorithm", "Total Runs", "Mean FEs", "Mean Results", "Mean LLM Calls", "Mean Runtime (s)", "Infill Batch"]
    ws_a.cell(row=1, column=1, value="Table IV. Fairness, Budget, and Runtime Audit").font = _FONT_SECTION
    ws_a.merge_cells("A1:G1")
    for idx, h in enumerate(audit_headers, start=1):
        c = ws_a.cell(row=2, column=idx, value=h)
        c.font = _FONT_HEADER
        c.fill = _FILL_HEADER
        c.alignment = _ALIGN_CENTER
        c.border = Border(top=_THICK, bottom=_THIN)
    for r_idx, alg in enumerate(algorithms, start=3):
        sub = df[df["variant"] == alg]
        rt = float(sub["runtime_sec"].dropna().mean()) if sub["runtime_sec"].notna().any() else float("nan")
        vals = [
            display_variant_name(alg),
            int(len(sub)),
            round(float(sub["true_evaluations"].mean()), 2),
            round(float(sub["number_of_results"].mean()), 2),
            round(float(sub["llm_calls"].mean()), 2),
            "—" if not np.isfinite(rt) else round(rt, 2),
            int(sub["infill_size"].mode().iloc[0]) if not sub["infill_size"].empty else "—",
        ]
        for c_idx, v in enumerate(vals, start=1):
            c = ws_a.cell(row=r_idx, column=c_idx, value=v)
            c.font = _FONT_BODY
            c.alignment = _ALIGN_CENTER
            c.border = Border(bottom=_THICK if r_idx == 2 + len(algorithms) else _LIGHT)
    for col, width in zip("ABCDEFG", (16, 12, 12, 13, 15, 16, 12)):
        ws_a.column_dimensions[col].width = width

    xlsx_path = output_dir / "paper_sota_comparison_v45.xlsx"
    wb.save(xlsx_path)

    # numeric_summary.md 简化版
    num_lines = [
        "# SOTA 对比数值汇总",
        "",
        f"参考算法：`{PROPOSED_ALGORITHM_NAME}`（来自 `{config.full_reference_csv}`），统一 `M={config.n_objs}`、`FEs={config.total_evaluations}`。",
        "",
    ]
    for dim in dimensions:
        num_lines.append(f"## {dim}D")
        num_lines.append("")
        for metric, label in (("hv", "HV ↑"), ("igd_plus", "IGD+ ↓")):
            num_lines.append(f"### {label}")
            rows = []
            for prob in problems:
                row = {"Problem": prob}
                sub = df[(df["n_var"] == dim) & (df["problem"] == prob)]
                for alg in algorithms:
                    col_name = display_variant_name(alg)
                    g = sub[sub["variant"] == alg]
                    if g.empty:
                        row[col_name] = "—"
                    else:
                        arr = g[metric].to_numpy(dtype=float)
                        row[col_name] = _fmt_mean_std(float(np.mean(arr)), float(np.std(arr, ddof=1 if arr.size > 1 else 0)))
                rows.append(row)
            num_lines.append(pd.DataFrame(rows).to_markdown(index=False))
            num_lines.append("")
    (output_dir / "numeric_summary.md").write_text("\n".join(num_lines), encoding="utf-8")
    return xlsx_path


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def export_dtlz_origin_convergence(
    records: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path, Path] | None:
    """导出 OriginPro 可直接导入的 DTLZ1–7 HV & IGD+ 收敛曲线 Excel（含配色表）与纯净 CSV。"""

    with_hist = [r for r in records if r.get("hv_history") or r.get("igd_plus_history")]
    if not with_hist:
        return None
    output_dir = Path(output_dir)
    csv_dir = output_dir / "origin_dtlz_convergence_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    dims = sorted({int(r["n_var"]) for r in with_hist})
    probs = [p for p in DTLZ_PROBLEMS if p in {str(r["problem"]) for r in with_hist}]
    present_algs = {str(r["variant"]) for r in with_hist}
    algs = [a for a in ALL_COMPARISON_ALGORITHMS if a in present_algs]

    def build_workbook(metric_key: str, filename: str, csv_suffix: str) -> Path:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for dim in dims:
            for prob in probs:
                sub_all = [
                    r for r in with_hist
                    if int(r["n_var"]) == dim and str(r["problem"]) == prob and r.get(metric_key)
                ]
                if not sub_all:
                    continue
                fes = sorted({int(k) for r in sub_all for k in r[metric_key].keys()})
                rows: list[dict[str, Any]] = []
                for fe in fes:
                    row: dict[str, Any] = {"FEs": fe}
                    for alg in algs:
                        disp = display_variant_name(alg)
                        vals = np.array(
                            [
                                float(r[metric_key].get(str(fe), r[metric_key].get(fe, np.nan)))
                                for r in sub_all
                                if str(r["variant"]) == alg
                            ],
                            dtype=float,
                        )
                        vals = vals[np.isfinite(vals)]
                        row[f"{disp}_Mean"] = round(float(np.mean(vals)), 6) if vals.size else np.nan
                        row[f"{disp}_SD"] = (
                            round(float(np.std(vals, ddof=1 if vals.size > 1 else 0)), 6)
                            if vals.size
                            else np.nan
                        )
                    rows.append(row)
                df_c = pd.DataFrame(rows)
                df_c.to_csv(csv_dir / f"{dim}D_{prob}_{csv_suffix}.csv", index=False, encoding="utf-8-sig")

                ws = wb.create_sheet(title=f"{dim}D_{prob}")
                roles = ["X"] + [t for _ in algs for t in ("Y", "yEr±")]
                for ci, col in enumerate(df_c.columns, start=1):
                    c = ws.cell(row=1, column=ci, value=col)
                    c.font = _FONT_HEADER
                    c.fill = _FILL_HEADER
                    c.alignment = _ALIGN_CENTER
                    c.border = Border(top=_THICK, bottom=_THIN)
                    r2 = ws.cell(row=2, column=ci, value=roles[ci - 1])
                    r2.font = _FONT_NOTE
                    r2.fill = _FILL_SUBTOTAL
                    r2.alignment = _ALIGN_CENTER
                    r2.border = Border(bottom=_THIN)
                    ws.column_dimensions[get_column_letter(ci)].width = max(13, len(col) + 2)
                for ri, tup in enumerate(df_c.itertuples(index=False), start=3):
                    is_last = ri == 2 + len(df_c)
                    for ci, val in enumerate(tup, start=1):
                        v = None if (isinstance(val, float) and np.isnan(val)) else val
                        c = ws.cell(row=ri, column=ci, value=v)
                        c.font = _FONT_BODY
                        c.alignment = _ALIGN_CENTER
                        c.border = Border(bottom=_THICK if is_last else _LIGHT)
                        if ci > 1 and v is not None:
                            c.number_format = "0.000000"
                ws.freeze_panes = "B3"

        # 统一 Color_Palette 页签
        ws_p = wb.create_sheet(title="Color_Palette")
        p_headers = ["Algorithm", "Legend_Label", "HEX", "R", "G", "B", "RGB_String", "Line_Style", "Line_Width_pt", "Marker", "Band_Alpha"]
        for ci, h in enumerate(p_headers, start=1):
            c = ws_p.cell(row=1, column=ci, value=h)
            c.font = _FONT_HEADER
            c.fill = _FILL_HEADER
            c.alignment = _ALIGN_CENTER
            c.border = Border(top=_THICK, bottom=_THIN)
        for ri, alg in enumerate(ALL_COMPARISON_ALGORITHMS, start=2):
            hex_c = ALG_COLORS[alg]
            r_v, g_v, b_v = _hex_to_rgb(hex_c)
            is_prop = alg == "Full"
            vals = [
                display_variant_name(alg),
                ALG_LABELS[alg],
                hex_c,
                r_v,
                g_v,
                b_v,
                f"rgb({r_v}, {g_v}, {b_v})",
                "Solid (-)" if is_prop else "Dashed (--)",
                2.6 if is_prop else 1.5,
                "Circle (o, size 4)" if is_prop else "None",
                0.14 if is_prop else 0.08,
            ]
            for ci, v in enumerate(vals, start=1):
                c = ws_p.cell(row=ri, column=ci, value=v)
                c.font = _FONT_BODY
                c.alignment = _ALIGN_CENTER
                c.border = Border(bottom=_THICK if ri == 1 + len(ALL_COMPARISON_ALGORITHMS) else _LIGHT)
                if ci == 3:
                    c.fill = PatternFill(start_color=hex_c.lstrip("#"), end_color=hex_c.lstrip("#"), fill_type="solid")
                    c.font = Font(name=_FONT_NAME, size=10, bold=True, color="FFFFFF")
        for ci, w in enumerate((15, 20, 12, 6, 6, 6, 17, 14, 14, 18, 12), start=1):
            ws_p.column_dimensions[get_column_letter(ci)].width = w

        out_path = output_dir / filename
        wb.save(out_path)
        return out_path

    hv_xlsx = build_workbook("hv_history", "origin_dtlz_convergence_hv.xlsx", "hv")
    igd_xlsx = build_workbook("igd_plus_history", "origin_dtlz_convergence_igd_plus.xlsx", "igd_plus")
    return hv_xlsx, igd_xlsx, csv_dir


def run_sota_suite(config: SOTAComparisonConfig, *, export_only: bool = False) -> Path:
    """运行完整的 5 个 SOTA 算法对比实验并导出论文级 Excel 工作簿。"""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoint.jsonl"
    completed = _load_checkpoint(ckpt_path, config)

    if not export_only:
        tasks: list[tuple[str, str, int, int, SOTAComparisonConfig]] = []
        for dim in config.dimensions:
            for prob in config.problems:
                for alg in config.algorithms:
                    for seed in range(config.independent_runs):
                        key = (int(dim), prob, alg, int(seed))
                        if key not in completed:
                            tasks.append((alg, prob, int(dim), int(seed), config))

        print(
            f"[SOTA] total_tasks={len(tasks)} already_done={len(completed)} "
            f"workers={config.parallel_workers} llm_mode={config.llm_backend_mode}",
            flush=True,
        )

        if tasks:
            # 预先校验 DeepSeek 密钥（仅当确实有 LLM-SAEA 或 Full LLM 任务待跑）
            needs_llm_saea = config.llm_backend_mode == "llm" and any(t[0] == "LLM-SAEA" for t in tasks)
            needs_llm_full = config.llm_backend_mode == "llm" and any(t[0] == "Full" for t in tasks)
            needs_llm = needs_llm_saea or needs_llm_full
            if needs_llm:
                probe = OpenAICompatibleBackend.from_env(
                    max_retries=config.llm_max_retries,
                    retry_backoff=config.llm_retry_backoff,
                    min_request_interval=config.llm_min_request_interval,
                    failure_mode=config.llm_failure_mode,
                )
                probe.check_deepseek_access()

            with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
                if config.parallel_workers == 1:
                    single_llm_saea = (
                        OpenAICompatibleBackend.from_env(
                            max_retries=config.llm_max_retries,
                            retry_backoff=config.llm_retry_backoff,
                            min_request_interval=config.llm_min_request_interval,
                            failure_mode=config.llm_failure_mode,
                            max_tokens=384,
                            max_format_attempts=1,
                            cache_size=0,
                        )
                        if needs_llm_saea
                        else None
                    )
                    single_full = (
                        OpenAICompatibleBackend.from_env(
                            max_retries=config.llm_max_retries,
                            retry_backoff=config.llm_retry_backoff,
                            min_request_interval=config.llm_min_request_interval,
                            failure_mode=config.llm_failure_mode,
                            max_tokens=1280,
                            max_format_attempts=1,
                            cache_size=0,
                        )
                        if needs_llm_full
                        else None
                    )
                    for idx, (alg, prob, dim, seed, cfg) in enumerate(tasks, start=1):
                        be = single_llm_saea if alg == "LLM-SAEA" else (single_full if alg == "Full" else None)
                        rec = run_one_sota(
                            alg, prob, dim, seed, cfg,
                            llm_backend=be,
                        )
                        completed[_checkpoint_key(rec)] = rec
                        ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        ckpt_file.flush()
                        print(
                            f"[{idx}/{len(tasks)}] {dim}D {prob} {alg} seed={seed} "
                            f"HV={rec['hv']:.4f} IGD+={rec['igd_plus']:.4f} "
                            f"time={rec['runtime_sec']:.2f}s",
                            flush=True,
                        )
                else:
                    ctx = multiprocessing.get_context("spawn")
                    # 使用 multiprocessing Value 确保跨进程共享限流时钟
                    mp_clock = ctx.Value("d", 0.0)
                    with ProcessPoolExecutor(
                        max_workers=config.parallel_workers,
                        mp_context=ctx,
                        initializer=_init_worker,
                        initargs=(config, mp_clock),
                    ) as executor:
                        pending = set()
                        task_iter = iter(tasks)
                        max_inflight = config.parallel_workers * 2
                        done_cnt = 0
                        while True:
                            while len(pending) < max_inflight:
                                try:
                                    item = next(task_iter)
                                except StopIteration:
                                    break
                                pending.add(executor.submit(_worker_task, item))
                            if not pending:
                                break
                            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for fut in finished:
                                rec = fut.result()
                                done_cnt += 1
                                completed[_checkpoint_key(rec)] = rec
                                ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                ckpt_file.flush()
                                print(
                                    f"[{done_cnt}/{len(tasks)}] {rec['n_var']}D {rec['problem']} "
                                    f"{rec['variant']} seed={rec['seed']} "
                                    f"HV={rec['hv']:.4f} IGD+={rec['igd_plus']:.4f} "
                                    f"time={rec['runtime_sec']:.2f}s",
                                    flush=True,
                                )

    # 导出阶段加载全部已完成算法记录（若 checkpoint 已包含 Full 则优先使用，否则回退只读参考 CSV）
    all_completed = _load_checkpoint(ckpt_path, config, include_all_algorithms=True)
    all_records = list(all_completed.values())
    sota_df = pd.DataFrame(all_records)
    has_ckpt_full = (not sota_df.empty) and bool((sota_df["variant"] == "Full").any())
    full_df = pd.DataFrame() if has_ckpt_full else load_v45_full_rows(config)
    if sota_df.empty and full_df.empty:
        raise RuntimeError("No SOTA or Full results available to export.")
    if not sota_df.empty and not full_df.empty:
        # 对齐列后合并
        all_cols = list(dict.fromkeys([*sota_df.columns, *full_df.columns]))
        combined = pd.concat(
            [sota_df.reindex(columns=all_cols), full_df.reindex(columns=all_cols)],
            ignore_index=True,
        )
    elif not sota_df.empty:
        combined = sota_df
    else:
        combined = full_df

    xlsx_path = export_sota_reports(combined, config, output_dir)
    print(f"[SOTA] exported paper table -> {xlsx_path}", flush=True)
    conv_out = export_dtlz_origin_convergence(all_records, output_dir)
    if conv_out is not None:
        hv_x, igd_x, csv_d = conv_out
        print(f"[SOTA] exported Origin convergence -> {hv_x}, {igd_x}, {csv_d}", flush=True)
    return xlsx_path

