"""水下机器人（AUV）工程对比实验运行器、经验前沿计算与论文 Excel 导出器。

特点：
1. 零侵入 ``_RecordingProblem`` 代理：精确记录全部 6 个算法（``RVMM``, ``DirHV-EGO``,
   ``EM-SAEA``, ``SAMOEA-TL2M``, ``LLM-SAEA``, ``Full``）每一次真实评估 ``(x, y)``，
   从而公平计算 ``100 -> 600 FEs`` HV 收敛曲线、精确最终 25 解与运行时间。
2. ``Full`` 严格沿用 v45 正式协议（``BudgetedNSGA3`` + ``UnifiedAgentController`` +
   ``AdaptiveEvoXRunner``，12 次 LLM 调用，600 FEs）；5 个 SOTA 保持原生 ``infill_size=5``。
3. 支持分批断点续跑（导出时始终读取 ``checkpoint.jsonl`` 内全部已完成算法）。
4. 合并全部已完成运行的代表解集构建经验参考前沿 PF*，统一计算精确 IGD+。
5. 严格使用 PlatEMO / IEEE TEVC Wilcoxon ``+/-/=`` 约定导出 ``paper_auv_engineering_v45.xlsx``
   并自动产出 6 组顶刊论文配图与 3D 路径规划 GIF 动图。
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
from ..baselines import create_sota_algorithm
from ..optimization.nsga2 import BudgetedNSGA3, _pareto_fronts
from ..problems import ENGINEERING_PROBLEMS, engineering_reference_point, make_engineering_problem
from ..runtime.types import SPECIALIST_TRACKS
from ..runtime.workflow import AdaptiveEvoXRunner
from .engineering_plots import generate_engineering_figures
from .metrics import _igd_plus, _normalized_hv
from .reporting import PROPOSED_ALGORITHM_NAME, display_variant_name, wilcoxon_relation

ENGINEERING_ALGORITHMS = (
    "RVMM",
    "DirHV-EGO",
    "EM-SAEA",
    "SAMOEA-TL2M",
    "LLM-SAEA",
    "Full",
)
DEFAULT_ENGINEERING_OUTPUT = Path("outputs") / "auv_engineering_v45_r25"

_FONT_NAME = "Times New Roman"
_FONT_HEADER = Font(name=_FONT_NAME, size=10, bold=True, color="1A1A1A")
_FONT_BODY = Font(name=_FONT_NAME, size=10, bold=False, color="1A1A1A")
_FONT_BEST = Font(name=_FONT_NAME, size=10, bold=True, color="0B3D6B")
_FONT_TOTAL = Font(name=_FONT_NAME, size=10, bold=True, color="0B3D6B")
_FONT_SECTION = Font(name=_FONT_NAME, size=11, bold=True, color="0B3D6B")
_FONT_NOTE = Font(name=_FONT_NAME, size=9, italic=True, color="555555")
_FILL_HEADER = PatternFill(start_color="F2F4F8", end_color="F2F4F8", fill_type="solid")
_FILL_BEST = PatternFill(start_color="EAF2FA", end_color="EAF2FA", fill_type="solid")
_FILL_TOTAL = PatternFill(start_color="E2ECF6", end_color="E2ECF6", fill_type="solid")
_THICK = Side(border_style="medium", color="1A1A1A")
_THIN = Side(border_style="thin", color="1A1A1A")
_LIGHT = Side(border_style="thin", color="B8C2CC")
_ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


@dataclass(frozen=True)
class EngineeringConfig:
    problems: tuple[str, ...] = tuple(ENGINEERING_PROBLEMS)
    algorithms: tuple[str, ...] = ENGINEERING_ALGORITHMS
    independent_runs: int = 25
    total_evaluations: int = 600
    initial_evaluations: int = 100
    population_size: int = 50
    number_of_results: int = 25
    infill_size: int = 5
    w_max: int = 20
    iterations: int = 20
    dispatch_interval: int = 50
    llm_refresh_period: int = 4
    llm_decision_slots: int = 6
    llm_backend_mode: str = "llm"
    llm_max_retries: int = 4
    llm_retry_backoff: float = 2.0
    llm_min_request_interval: float = 1.0
    llm_failure_mode: str = "raise"
    parallel_workers: int = 4
    device: str = "cpu"
    output_dir: str = str(DEFAULT_ENGINEERING_OUTPUT)

    def __post_init__(self) -> None:
        if not self.problems or any(p not in ENGINEERING_PROBLEMS for p in self.problems):
            raise ValueError(f"problems must be in {tuple(ENGINEERING_PROBLEMS)}")
        if not self.algorithms or any(a not in ENGINEERING_ALGORITHMS for a in self.algorithms):
            raise ValueError(f"algorithms must be in {ENGINEERING_ALGORITHMS}")
        if self.independent_runs < 1 or self.parallel_workers < 1:
            raise ValueError("independent_runs and parallel_workers must be positive")
        if self.llm_backend_mode not in {"llm", "rule"}:
            raise ValueError("llm_backend_mode must be 'llm' or 'rule'")


class _RecordingProblem(Problem):
    """零侵入真实评估记录代理：记录每次真实 (x, y) 供 HV 收敛曲线与前沿审计。"""

    def __init__(self, inner: Any) -> None:
        super().__init__()
        self._inner = inner
        self.d = inner.d
        self.m = inner.m
        self.lb = inner.lb
        self.ub = inner.ub
        self.history_x: list[np.ndarray] = []
        self.history_y: list[np.ndarray] = []

    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        y = self._inner.evaluate(pop)
        x_np = pop.detach().cpu().double().numpy()
        y_np = y.detach().cpu().double().numpy()
        if x_np.ndim == 1:
            x_np = x_np[None, :]
        if y_np.ndim == 1:
            y_np = y_np[None, :]
        self.history_x.append(x_np)
        self.history_y.append(y_np)
        return y

    def stacked_history(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.history_x:
            return np.zeros((0, self.d)), np.zeros((0, self.m))
        return np.vstack(self.history_x), np.vstack(self.history_y)


def _select_result_indices(Y: np.ndarray, k: int) -> np.ndarray:
    """与 metrics._select_result_set 严格一致的非支配分层 + 归一化最远点采样，返回索引。"""

    Y = np.asarray(Y, dtype=np.float64)
    finite = np.all(np.isfinite(Y), axis=1)
    valid_idx = np.flatnonzero(finite)
    if valid_idx.size <= k:
        return valid_idx
    values = Y[valid_idx]
    order = np.lexsort(values.T[::-1])
    values_s = values[order]
    chosen_local: list[int] = []
    for front in _pareto_fronts(torch.from_numpy(values_s)):
        slots = k - len(chosen_local)
        if slots == 0:
            break
        if len(front) <= slots:
            chosen_local.extend(front)
            continue
        pts = values_s[front]
        lo = pts.min(axis=0)
        scaled = (pts - lo) / np.maximum(np.ptp(pts, axis=0), 1e-12)
        pick = int(np.argmin(np.sum(scaled ** 2, axis=1)))
        nearest = np.full(len(front), np.inf)
        for _ in range(slots):
            chosen_local.append(front[pick])
            nearest = np.minimum(nearest, np.sum((scaled - scaled[pick]) ** 2, axis=1))
            nearest[pick] = -np.inf
            pick = int(np.argmax(nearest))
        break
    return valid_idx[order[np.asarray(chosen_local, dtype=np.int64)]]


def _compute_hv_history(Y_all: np.ndarray, ref: np.ndarray, initial: int, total: int) -> dict[str, float]:
    n = Y_all.shape[0]
    checkpoints = list(range(initial, total + 1, 50))
    if total not in checkpoints:
        checkpoints.append(total)
    history: dict[str, float] = {}
    for fe in checkpoints:
        if fe > n:
            continue
        sub = Y_all[:fe]
        idx = _select_result_indices(sub, min(25, sub.shape[0]))
        history[str(fe)] = round(float(_normalized_hv(sub[idx], ref)), 6)
    return history


def _build_llm_backend(config: EngineeringConfig) -> Any:
    if config.llm_backend_mode == "rule":
        return RuleBasedBackend()
    return OpenAICompatibleBackend.from_env(
        max_retries=config.llm_max_retries,
        retry_backoff=config.llm_retry_backoff,
        min_request_interval=config.llm_min_request_interval,
        failure_mode=config.llm_failure_mode,
        max_tokens=1280,
        max_format_attempts=1,
        cache_size=0,
    )


_worker_backend: Any = None


def _init_worker(config: EngineeringConfig, shared_clock) -> None:
    global _worker_backend
    needs_llm = config.llm_backend_mode == "llm" and any(a in {"Full", "LLM-SAEA"} for a in config.algorithms)
    if needs_llm:
        _worker_backend = _build_llm_backend(config)
        if isinstance(_worker_backend, OpenAICompatibleBackend):
            _worker_backend.shared_request_clock = shared_clock
    else:
        _worker_backend = RuleBasedBackend()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _checkpoint_key(rec: dict[str, Any]) -> tuple[str, str, int]:
    return (str(rec["problem"]), str(rec["variant"]), int(rec["seed"]))


def run_one_engineering(
    algorithm_name: str,
    problem_name: str,
    seed: int,
    config: EngineeringConfig,
    backend: Any | None = None,
) -> dict[str, Any]:
    """在指定水下机器人工程问题上执行单个算法的单次独立运行。"""

    _set_seed(seed)
    inner_prob = make_engineering_problem(problem_name)
    rec_prob = _RecordingProblem(inner_prob)
    ref = engineering_reference_point(problem_name)
    active_backend = backend if backend is not None else _build_llm_backend(config)
    usage_before = (
        dict(active_backend.usage_snapshot())
        if hasattr(active_backend, "usage_snapshot")
        else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
    )

    t0 = time.perf_counter()
    if algorithm_name == "Full":
        device = torch.device(config.device if config.device == "cpu" or torch.cuda.is_available() else "cpu")
        remaining = config.total_evaluations - config.initial_evaluations
        if remaining <= 0 or remaining % config.iterations != 0:
            raise ValueError("For Full, (total_evaluations - initial_evaluations) must be divisible by iterations")
        exact_batch = remaining // config.iterations
        pool_size = max(config.population_size * 2, exact_batch)
        if pool_size % 2:
            pool_size += 1
        alg = BudgetedNSGA3(
            pop_size=config.population_size,
            n_objs=inner_prob.m,
            lb=torch.zeros(inner_prob.d, device=device),
            ub=torch.ones(inner_prob.d, device=device),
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
            refresh_period=config.llm_refresh_period,
            arbiter_period=1,
            adaptive_coordination=True,
            budget_equalization=True,
            specialist_tracks=SPECIALIST_TRACKS,
            use_coordinator_agent=True,
            structure_mode="dual_synthesis",
            allow_population_innovation=True,
        )
        runner = AdaptiveEvoXRunner(
            algorithm=alg,
            problem=rec_prob,
            controller=controller,
            dispatch_interval=config.dispatch_interval,
            device=device,
            trial_evaluations=exact_batch,
            trial_reject_threshold=0.0,
            formula_trial_reject_threshold=0.0,
            policy_update_rate=0.65,
        )
        runner.run(config.iterations)
        true_evals = int(runner.algorithm.true_eval_count.item())
        infill_used = exact_batch
        backend_mode = config.llm_backend_mode
    else:
        extra: dict[str, Any] = {}
        backend_mode = "surrogate"
        if algorithm_name == "LLM-SAEA":
            backend_mode = config.llm_backend_mode
            extra = {
                "backend_mode": config.llm_backend_mode,
                "llm_backend": active_backend,
                "n_decision_slots": config.llm_decision_slots,
                "llm_failure_mode": config.llm_failure_mode,
            }
        alg = create_sota_algorithm(
            algorithm_name,
            pop_size=config.population_size,
            lb=inner_prob.lb,
            ub=inner_prob.ub,
            n_objs=inner_prob.m,
            initial_evaluations=config.initial_evaluations,
            max_true_evaluations=config.total_evaluations,
            infill_size=config.infill_size,
            w_max=config.w_max,
            seed=seed,
            device=config.device,
            **extra,
        )
        alg.run(rec_prob)
        true_evals = int(alg.true_eval_count.item())
        infill_used = config.infill_size

    elapsed = time.perf_counter() - t0
    X_all, Y_all = rec_prob.stacked_history()
    if X_all.shape[0] > config.total_evaluations:
        X_all = X_all[: config.total_evaluations]
        Y_all = Y_all[: config.total_evaluations]
    # 注意：AdaptiveEvoXRunner 在试运行回滚时会额外调用评估吗？严格以真实问题评估数为准校验。
    res_idx = _select_result_indices(Y_all, config.number_of_results)
    result_x = X_all[res_idx]
    result_y = Y_all[res_idx]
    hv_val = float(_normalized_hv(result_y, ref))
    hv_history = _compute_hv_history(Y_all, ref, config.initial_evaluations, config.total_evaluations)

    usage_after = (
        dict(active_backend.usage_snapshot())
        if hasattr(active_backend, "usage_snapshot")
        else {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0}
    )
    usage_delta = {k: int(usage_after.get(k, 0)) - int(usage_before.get(k, 0)) for k in usage_before}

    return {
        "problem": problem_name,
        "variant": algorithm_name,
        "seed": int(seed),
        "n_var": int(inner_prob.d),
        "n_objs": int(inner_prob.m),
        "hv": hv_val,
        "igd_plus": float("nan"),  # 导出阶段基于全局合并经验前沿 PF* 统一重算
        "true_evaluations": float(true_evals),
        "number_of_results": float(result_y.shape[0]),
        "infill_size": int(infill_used),
        "backend_mode": backend_mode,
        "llm_calls": int(usage_delta["calls"]) if algorithm_name in {"Full", "LLM-SAEA"} else 0,
        "llm_prompt_tokens": int(usage_delta["prompt_tokens"]) if algorithm_name in {"Full", "LLM-SAEA"} else 0,
        "llm_completion_tokens": int(usage_delta["completion_tokens"]) if algorithm_name in {"Full", "LLM-SAEA"} else 0,
        "runtime_sec": round(float(elapsed), 4),
        "hv_history": hv_history,
        "result_x": result_x.tolist(),
        "result_y": result_y.tolist(),
        "best_f1": float(np.min(result_y[:, 0])),
        "best_f2": float(np.min(result_y[:, 1])),
        "best_f3": float(np.min(result_y[:, 2])),
        "best_f4": float(np.min(result_y[:, 3])),
    }


def _worker_task(args: tuple[str, str, int, EngineeringConfig]) -> dict[str, Any]:
    alg, prob, seed, cfg = args
    return run_one_engineering(alg, prob, seed, cfg, backend=_worker_backend if alg in {"Full", "LLM-SAEA"} else None)


def _load_checkpoint(
    path: Path,
    config: EngineeringConfig,
    *,
    include_all_algorithms: bool = False,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    records: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not path.exists():
        return records
    allowed_probs = set(config.problems)
    allowed_algs = set(ENGINEERING_ALGORITHMS) if include_all_algorithms else set(config.algorithms)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            str(rec.get("problem")) in allowed_probs
            and str(rec.get("variant")) in allowed_algs
            and 0 <= int(rec.get("seed", -1)) < config.independent_runs
            and int(round(float(rec.get("true_evaluations", -1)))) == config.total_evaluations
        ):
            if rec.get("variant") in {"Full", "LLM-SAEA"} and not include_all_algorithms:
                if rec.get("backend_mode") != config.llm_backend_mode:
                    continue
            records[_checkpoint_key(rec)] = rec
    return records


def _compute_empirical_igd_plus(records: list[dict[str, Any]]) -> None:
    """对每个工程问题合并所有已完成算法全部 runs 的解集构造 PF*，统一计算精确 IGD+。"""

    problems = sorted({str(r["problem"]) for r in records})
    for prob_name in problems:
        sub = [r for r in records if r["problem"] == prob_name]
        stacked = np.vstack([np.asarray(r["result_y"], dtype=np.float64) for r in sub])
        fronts = _pareto_fronts(torch.from_numpy(stacked))
        pf_np = stacked[fronts[0]] if fronts else stacked
        # 统一归一化尺度，防止量纲差异主导 IGD+
        lo = np.min(pf_np, axis=0)
        span = np.maximum(np.max(pf_np, axis=0) - lo, 1e-8)
        pf_t = torch.from_numpy((pf_np - lo) / span).double()
        for r in sub:
            y_np = np.asarray(r["result_y"], dtype=np.float64)
            y_t = torch.from_numpy((y_np - lo) / span).double()
            r["igd_plus"] = float(_igd_plus(y_t, pf_t))


def export_engineering_reports(
    records: list[dict[str, Any]],
    config: EngineeringConfig,
    output_dir: Path,
    *,
    include_gif: bool = True,
) -> tuple[Path, list[Path]]:
    """导出 CSV、Markdown、论文 Excel 工作簿与全套 6 组顶刊配图/GIF。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    _compute_empirical_igd_plus(records)

    slim_rows = [
        {k: v for k, v in r.items() if k not in {"result_x", "result_y", "hv_history"}}
        for r in records
    ]
    df = pd.DataFrame(slim_rows).sort_values(["problem", "variant", "seed"]).reset_index(drop=True)
    df.to_csv(output_dir / "raw_results.csv", index=False, encoding="utf-8-sig")

    summary = df.groupby(["problem", "variant"], as_index=False).agg(
        hv_mean=("hv", "mean"),
        hv_std=("hv", "std"),
        igd_plus_mean=("igd_plus", "mean"),
        igd_plus_std=("igd_plus", "std"),
        runtime_mean=("runtime_sec", "mean"),
        llm_calls_mean=("llm_calls", "mean"),
        best_f1_mean=("best_f1", "mean"),
        best_f2_mean=("best_f2", "mean"),
        best_f3_mean=("best_f3", "mean"),
        best_f4_mean=("best_f4", "mean"),
    )
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")

    present = set(df["variant"].astype(str).unique())
    algorithms = [a for a in ENGINEERING_ALGORITHMS if a in present]
    baselines = [a for a in algorithms if a != "Full"]
    problems = [p for p in ENGINEERING_PROBLEMS if p in set(df["problem"].astype(str).unique())]

    # 构建论文级 Excel（PlatEMO +/-/= 约定）
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    def write_metric_sheet(title: str, metric: str, higher_is_better: bool, caption: str) -> None:
        ws = wb.create_sheet(title=title)
        n_cols = 1 + len(algorithms)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
        c0 = ws.cell(row=1, column=1, value=caption)
        c0.font = _FONT_SECTION
        c0.alignment = _ALIGN_LEFT
        ws.row_dimensions[1].height = 24
        for idx, h in enumerate(["Problem", *(display_variant_name(a) for a in algorithms)], start=1):
            c = ws.cell(row=2, column=idx, value=h)
            c.font = _FONT_HEADER
            c.fill = _FILL_HEADER
            c.alignment = _ALIGN_CENTER
            c.border = Border(top=_THICK, bottom=_THIN)
        totals = {b: [0, 0, 0] for b in baselines}
        row_i = 3
        for prob in problems:
            sub = df[df["problem"] == prob]
            means = {}
            stds = {}
            vals_map = {}
            for alg in algorithms:
                g = sub[sub["variant"] == alg].sort_values("seed")
                if g.empty:
                    continue
                arr = g[metric].to_numpy(dtype=float)
                vals_map[alg] = (arr, g["seed"].astype(int).tolist())
                means[alg] = float(np.mean(arr))
                stds[alg] = float(np.std(arr, ddof=1 if arr.size > 1 else 0))
            best = max(means.values()) if higher_is_better else min(means.values())
            pc = ws.cell(row=row_i, column=1, value=prob)
            pc.font = _FONT_BODY
            pc.alignment = _ALIGN_CENTER
            pc.border = Border(bottom=_LIGHT)
            for c_idx, alg in enumerate(algorithms, start=2):
                if alg not in means:
                    cell = ws.cell(row=row_i, column=c_idx, value="—")
                    cell.alignment = _ALIGN_CENTER
                    continue
                txt = f"{means[alg]:.4f} ± {stds[alg]:.4f}"
                if alg != "Full" and "Full" in vals_map:
                    ba, bs = vals_map[alg]
                    fa, fs = vals_map["Full"]
                    common = sorted(set(bs).intersection(fs))
                    if len(common) >= 5:
                        bi = [bs.index(s) for s in common]
                        fi = [fs.index(s) for s in common]
                        rel = wilcoxon_relation(ba[bi], fa[fi], higher_is_better=higher_is_better, alpha=0.05)
                    else:
                        rel = "="
                    txt = f"{txt} ({rel})"
                    totals[alg][0 if rel == "+" else (1 if rel == "-" else 2)] += 1
                cell = ws.cell(row=row_i, column=c_idx, value=txt)
                is_best = abs(means[alg] - best) <= 1e-12
                cell.font = _FONT_BEST if is_best else _FONT_BODY
                if is_best:
                    cell.fill = _FILL_BEST
                cell.alignment = _ALIGN_CENTER
                cell.border = Border(bottom=_LIGHT)
            row_i += 1
        tl = ws.cell(row=row_i, column=1, value="Total (+/-/=)")
        tl.font = _FONT_TOTAL
        tl.fill = _FILL_TOTAL
        tl.alignment = _ALIGN_CENTER
        tl.border = Border(top=_THIN, bottom=_THICK)
        for c_idx, alg in enumerate(algorithms, start=2):
            v = "Baseline (Ref)" if alg == "Full" else f"{totals[alg][0]}/{totals[alg][1]}/{totals[alg][2]}"
            c = ws.cell(row=row_i, column=c_idx, value=v)
            c.font = _FONT_TOTAL
            c.fill = _FILL_TOTAL
            c.alignment = _ALIGN_CENTER
            c.border = Border(top=_THIN, bottom=_THICK)
        ws.merge_cells(start_row=row_i + 2, start_column=1, end_row=row_i + 2, end_column=n_cols)
        n_cell = ws.cell(
            row=row_i + 2,
            column=1,
            value=f"注：PlatEMO / IEEE TEVC 约定：+ 表示对比算法显著更优，- 表示 {PROPOSED_ALGORITHM_NAME} 显著更优，= 表示无显著差异（α=0.05）。",
        )
        n_cell.font = _FONT_NOTE
        ws.column_dimensions["A"].width = 16
        for idx in range(2, n_cols + 1):
            ws.column_dimensions[get_column_letter(idx)].width = 21

    write_metric_sheet("HV_Table", "hv", True, "Table I. Normalized Hypervolume (HV ↑) — AUV Engineering Problems")
    write_metric_sheet("IGD_Plus_Table", "igd_plus", False, "Table II. Normalized IGD+ (↓) vs. Combined Empirical Front PF*")

    # Sheet 3: Physical_Best_Table
    ws_p = wb.create_sheet(title="Physical_Best_Table")
    headers_p = ["Problem", "Algorithm", "Best f1", "Best f2", "Best f3", "Best f4"]
    for i, h in enumerate(headers_p, start=1):
        c = ws_p.cell(row=1, column=i, value=h)
        c.font = _FONT_HEADER
        c.fill = _FILL_HEADER
        c.alignment = _ALIGN_CENTER
        c.border = Border(top=_THICK, bottom=_THIN)
    r_i = 2
    for prob in problems:
        for alg in algorithms:
            g = df[(df["problem"] == prob) & (df["variant"] == alg)]
            if g.empty:
                continue
            vals = [prob, display_variant_name(alg), round(float(g["best_f1"].mean()), 4), round(float(g["best_f2"].mean()), 4), round(float(g["best_f3"].mean()), 4), round(float(g["best_f4"].mean()), 4)]
            for ci, v in enumerate(vals, start=1):
                c = ws_p.cell(row=r_i, column=ci, value=v)
                c.font = _FONT_BODY
                c.alignment = _ALIGN_CENTER
                c.border = Border(bottom=_LIGHT)
            r_i += 1
    for col, w in zip("ABCDEF", (14, 15, 12, 12, 12, 12)):
        ws_p.column_dimensions[col].width = w

    # Sheet 4: Budget_Runtime_Audit
    ws_a = wb.create_sheet(title="Budget_Runtime_Audit")
    headers_a = ["Problem", "Algorithm", "Runs", "Mean FEs", "Mean Results", "Mean LLM Calls", "Mean Runtime (s)", "Infill Batch"]
    for i, h in enumerate(headers_a, start=1):
        c = ws_a.cell(row=1, column=i, value=h)
        c.font = _FONT_HEADER
        c.fill = _FILL_HEADER
        c.alignment = _ALIGN_CENTER
        c.border = Border(top=_THICK, bottom=_THIN)
    r_i = 2
    for prob in problems:
        for alg in algorithms:
            g = df[(df["problem"] == prob) & (df["variant"] == alg)]
            if g.empty:
                continue
            vals = [
                prob, display_variant_name(alg), int(len(g)),
                round(float(g["true_evaluations"].mean()), 2),
                round(float(g["number_of_results"].mean()), 2),
                round(float(g["llm_calls"].mean()), 2),
                round(float(g["runtime_sec"].mean()), 2),
                int(g["infill_size"].mode().iloc[0]),
            ]
            for ci, v in enumerate(vals, start=1):
                c = ws_a.cell(row=r_i, column=ci, value=v)
                c.font = _FONT_BODY
                c.alignment = _ALIGN_CENTER
                c.border = Border(bottom=_LIGHT)
            r_i += 1
    for col, w in zip("ABCDEFGH", (14, 15, 8, 11, 13, 14, 16, 12)):
        ws_a.column_dimensions[col].width = w

    xlsx_path = output_dir / "paper_auv_engineering_v45.xlsx"
    wb.save(xlsx_path)

    # Markdown 摘要
    summary_disp = summary.copy()
    summary_disp["variant"] = summary_disp["variant"].map(display_variant_name)
    md_lines = [
        f"# 水下机器人（AUV）四目标工程优化对比结果（{PROPOSED_ALGORITHM_NAME}）",
        "",
        summary_disp.to_markdown(index=False),
        "",
    ]
    (output_dir / "numeric_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 产出全套 6 组顶刊配图与 3D 动图
    figures = generate_engineering_figures(records, df, output_dir, include_gif=include_gif)
    return xlsx_path, figures


def run_engineering_suite(
    config: EngineeringConfig,
    *,
    export_only: bool = False,
    plot_only: bool = False,
    include_gif: bool = True,
) -> tuple[Path, list[Path]]:
    """执行水下机器人工程对比实验并导出 Excel 与全套顶刊配图。"""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoint.jsonl"
    completed = _load_checkpoint(ckpt_path, config, include_all_algorithms=False)

    if not export_only and not plot_only:
        tasks = [
            (alg, prob, seed, config)
            for prob in config.problems
            for alg in config.algorithms
            for seed in range(config.independent_runs)
            if (prob, alg, seed) not in completed
        ]
        print(
            f"[AUV] total_tasks={len(tasks)} already_done={len(completed)} "
            f"workers={config.parallel_workers} llm_mode={config.llm_backend_mode}",
            flush=True,
        )
        if tasks:
            needs_llm = (
                config.llm_backend_mode == "llm"
                and any(t[0] in {"Full", "LLM-SAEA"} for t in tasks)
            )
            if needs_llm:
                probe = _build_llm_backend(config)
                if isinstance(probe, OpenAICompatibleBackend):
                    probe.check_deepseek_access()

            with ckpt_path.open("a", encoding="utf-8") as f:
                if config.parallel_workers == 1:
                    single_backend = _build_llm_backend(config)
                    for idx, (alg, prob, seed, cfg) in enumerate(tasks, start=1):
                        rec = run_one_engineering(
                            alg, prob, seed, cfg,
                            backend=single_backend if alg in {"Full", "LLM-SAEA"} else None,
                        )
                        completed[_checkpoint_key(rec)] = rec
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        print(
                            f"[{idx}/{len(tasks)}] {prob} {alg} seed={seed} "
                            f"HV={rec['hv']:.4f} E={rec['best_f1']:.3f} "
                            f"time={rec['runtime_sec']:.2f}s",
                            flush=True,
                        )
                else:
                    ctx = multiprocessing.get_context("spawn")
                    mp_clock = ctx.Value("d", 0.0)
                    with ProcessPoolExecutor(
                        max_workers=config.parallel_workers,
                        mp_context=ctx,
                        initializer=_init_worker,
                        initargs=(config, mp_clock),
                    ) as executor:
                        pending = set()
                        it = iter(tasks)
                        done = 0
                        while True:
                            while len(pending) < config.parallel_workers * 2:
                                try:
                                    item = next(it)
                                except StopIteration:
                                    break
                                pending.add(executor.submit(_worker_task, item))
                            if not pending:
                                break
                            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for fut in fin:
                                rec = fut.result()
                                done += 1
                                completed[_checkpoint_key(rec)] = rec
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f.flush()
                                print(
                                    f"[{done}/{len(tasks)}] {rec['problem']} {rec['variant']} "
                                    f"seed={rec['seed']} HV={rec['hv']:.4f} time={rec['runtime_sec']:.2f}s",
                                    flush=True,
                                )

    all_records = list(_load_checkpoint(ckpt_path, config, include_all_algorithms=True).values())
    if not all_records:
        raise RuntimeError(f"No engineering records found in {ckpt_path}")

    if plot_only:
        _compute_empirical_igd_plus(all_records)
        slim = [{k: v for k, v in r.items() if k not in {"result_x", "result_y", "hv_history"}} for r in all_records]
        df = pd.DataFrame(slim)
        figs = generate_engineering_figures(all_records, df, output_dir, include_gif=include_gif)
        print(f"[AUV] regenerated {len(figs)} figures -> {output_dir / 'figures'}", flush=True)
        return output_dir / "paper_auv_engineering_v45.xlsx", figs

    xlsx_path, figs = export_engineering_reports(all_records, config, output_dir, include_gif=include_gif)
    print(f"[AUV] exported Excel -> {xlsx_path}", flush=True)
    print(f"[AUV] generated {len(figs)} figures -> {output_dir / 'figures'}", flush=True)
    return xlsx_path, figs
