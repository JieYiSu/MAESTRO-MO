"""MAESTRO-MO 双超参数敏感性与 Token 预算权衡实验脚本（面向 IEEE TETCI 投稿）。

受控变量：
    1. LLM 协同编排预算 / 调度频次 K_LLM in {4, 8, 12*, 16, 20}
       （固定 dispatch_interval=50，调节 refresh_period T_r in {10, 5, 4*, 3, 2}，
         对应 10 个调度窗口中触发 {1, 2, 3*, 4, 5} 轮主从协同编排，每轮 4 次 LLM 调用）
    2. 信任加权策略更新基率 eta in {0.25, 0.45, 0.65*, 0.85, 1.00}
       （固定默认 T_r=4, K_LLM=12，调节 AdaptiveEvoXRunner.policy_update_rate）

默认锚点配置 (T_r=4, eta=0.65, K_LLM=12) 自动只读复用 Formal SOTA 对比表
outputs/sota_comparison_v45_lhs100_m4_r25/checkpoint.jsonl 中同 seed=0..9 的正式 Full 记录。
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys
import time
from typing import Any

# 确保仓库根目录在 sys.path 中（直接运行 python scripts/run_hyperparameter_sensitivity.py）
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import torch

from multiagent_saea.agents.backend import OpenAICompatibleBackend, RuleBasedBackend
from multiagent_saea.agents.controller import ReliabilityDispatcher, UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.experiments.metrics import _metrics
from multiagent_saea.experiments.protocol import DTLZ_PROBLEMS
from multiagent_saea.experiments.reporting import wilcoxon_relation
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner

# ---------------------------------------------------------------------------
# 实验网格定义（默认锚点：refresh_period=4, policy_update_rate=0.65, K_LLM=12）
# ---------------------------------------------------------------------------
DEFAULT_TR = 4
DEFAULT_ETA = 0.65
BUDGET_GRID: tuple[tuple[int, int], ...] = (
    (10, 4),
    (5, 8),
    (4, 12),   # 默认锚点
    (3, 16),
    (2, 20),
)
ETA_GRID: tuple[float, ...] = (0.25, 0.45, 0.65, 0.85, 1.00)  # 0.65 为默认锚点

DEFAULT_PROBLEMS: tuple[tuple[int, str], ...] = (
    (30, "DTLZ1"),
    (30, "DTLZ4"),
    (50, "DTLZ2"),
)
SOTA_ALGORITHMS = ("RVMM", "DirHV-EGO", "EM-SAEA", "SAMOEA-TL2M", "LLM-SAEA")
DEFAULT_SOTA_DIR = Path("outputs/sota_comparison_v45_lhs100_m4_r25")
DEFAULT_OUT_DIR = Path("outputs/sensitivity_v47_r10")

# 三线表样式
_FONT_NAME = "Times New Roman"
_FONT_TITLE = Font(name=_FONT_NAME, size=11, bold=True, color="1A1A1A")
_FONT_HEADER = Font(name=_FONT_NAME, size=10, bold=True, color="1A1A1A")
_FONT_BODY = Font(name=_FONT_NAME, size=10, color="1A1A1A")
_FONT_BOLD = Font(name=_FONT_NAME, size=10, bold=True, color="1A1A1A")
_FILL_HEADER = PatternFill("solid", fgColor="EEF2F6")
_FILL_DEFAULT = PatternFill("solid", fgColor="FDF1EF")
_THIN = Side(style="thin", color="94A3B8")
_MED = Side(style="medium", color="1E293B")
_BORDER_TOP = Border(top=_MED, bottom=_THIN)
_BORDER_BOTTOM = Border(bottom=_MED)
_BORDER_NONE = Border()


def _config_id(refresh_period: int, policy_update_rate: float) -> str:
    return f"Tr{int(refresh_period)}_eta{float(policy_update_rate):.2f}"


def _expected_llm_calls(refresh_period: int, n_slots: int = 10) -> int:
    rounds = sum(1 for i in range(n_slots) if i % int(refresh_period) == 0)
    return rounds * 4  # 1 Master + 3 Specialists


def _unique_configs() -> list[tuple[int, float, int]]:
    """返回去重后的 9 组 (refresh_period, policy_update_rate, expected_llm_calls)。"""
    seen: set[str] = set()
    items: list[tuple[int, float, int]] = []
    for tr, k_llm in BUDGET_GRID:
        cid = _config_id(tr, DEFAULT_ETA)
        if cid not in seen:
            seen.add(cid)
            items.append((tr, DEFAULT_ETA, k_llm))
    for eta in ETA_GRID:
        cid = _config_id(DEFAULT_TR, eta)
        if cid not in seen:
            seen.add(cid)
            items.append((DEFAULT_TR, eta, _expected_llm_calls(DEFAULT_TR)))
    return items


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _record_key(rec: dict[str, Any]) -> tuple[str, int, str, int]:
    return (
        str(rec["config_id"]),
        int(rec["n_var"]),
        str(rec["problem"]),
        int(rec["seed"]),
    )


# ---------------------------------------------------------------------------
# 多进程 Worker 与单次运行逻辑（严格对齐 sota_comparison.py 中 Full 配置）
# ---------------------------------------------------------------------------
_worker_backend: Any = None


def _init_worker(llm_mode: str, min_interval: float, max_retries: int, retry_backoff: float, shared_clock) -> None:
    global _worker_backend
    if llm_mode == "llm":
        _worker_backend = OpenAICompatibleBackend.from_env(
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            min_request_interval=min_interval,
            failure_mode="raise",
            max_tokens=1280,
            max_format_attempts=1,
            cache_size=0,
        )
        _worker_backend.shared_request_clock = shared_clock
    else:
        _worker_backend = RuleBasedBackend()


def run_one_sensitivity(
    *,
    refresh_period: int,
    policy_update_rate: float,
    n_var: int,
    problem_name: str,
    seed: int,
    llm_mode: str,
    device_name: str = "cpu",
    n_objs: int = 4,
    population_size: int = 50,
    initial_evaluations: int = 100,
    total_evaluations: int = 600,
    number_of_results: int = 25,
    backend: Any | None = None,
) -> dict[str, Any]:
    _set_seed(seed)
    inner_problem = DTLZ_PROBLEMS[problem_name](d=int(n_var), m=int(n_objs))
    lb = getattr(inner_problem, "lb", torch.zeros(n_var))
    ub = getattr(inner_problem, "ub", torch.ones(n_var))
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")

    if backend is None:
        if llm_mode == "rule":
            backend = RuleBasedBackend()
        else:
            backend = OpenAICompatibleBackend.from_env(
                max_retries=5,
                retry_backoff=1.5,
                min_request_interval=0.35,
                failure_mode="raise",
                max_tokens=1280,
                max_format_attempts=1,
                cache_size=0,
            )

    usage_before = dict(backend.usage_snapshot()) if hasattr(backend, "usage_snapshot") else {
        "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0
    }

    remaining = total_evaluations - initial_evaluations
    iterations = remaining // 25
    exact_batch = 25
    pool_size = max(population_size * 2, exact_batch)
    if pool_size % 2:
        pool_size += 1

    t0 = time.perf_counter()
    algorithm = BudgetedNSGA3(
        pop_size=population_size,
        n_objs=int(n_objs),
        lb=lb.to(device=device),
        ub=ub.to(device=device),
        offspring_pool_size=pool_size,
        exact_batch_size=exact_batch,
        initial_evaluation_size=initial_evaluations,
        max_true_evaluations=total_evaluations,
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
        backend=backend,
        rag=StateAwareRAG(include_priors=True, enable_online=True),
        dispatcher=dispatcher,
        innovation_mode="innovate",
        refresh_period=int(refresh_period),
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
        problem=inner_problem,
        controller=controller,
        dispatch_interval=50,
        device=device,
        trial_evaluations=exact_batch,
        trial_reject_threshold=0.0,
        formula_trial_reject_threshold=0.0,
        policy_update_rate=float(policy_update_rate),
    )
    runner.run(iterations)
    elapsed = time.perf_counter() - t0

    metrics = _metrics(inner_problem, algorithm, number_of_results)
    usage_after = dict(backend.usage_snapshot()) if hasattr(backend, "usage_snapshot") else usage_before
    delta = {k: int(usage_after.get(k, 0)) - int(usage_before.get(k, 0)) for k in ("calls", "prompt_tokens", "completion_tokens", "failures")}

    expected_calls = _expected_llm_calls(refresh_period)
    rec = {
        "config_id": _config_id(refresh_period, policy_update_rate),
        "refresh_period": int(refresh_period),
        "expected_llm_calls": int(expected_calls),
        "policy_update_rate": float(policy_update_rate),
        "n_var": int(n_var),
        "n_objs": int(n_objs),
        "problem": problem_name,
        "seed": int(seed),
        "hv": float(metrics["hv"]),
        "igd_plus": float(metrics["igd_plus"]),
        "true_evaluations": float(metrics["true_evaluations"]),
        "number_of_results": float(metrics["number_of_results"]),
        "backend_mode": llm_mode,
        "source": "fresh_run",
        "llm_calls": int(delta["calls"]),
        "llm_prompt_tokens": int(delta["prompt_tokens"]),
        "llm_completion_tokens": int(delta["completion_tokens"]),
        "llm_total_tokens": int(delta["prompt_tokens"] + delta["completion_tokens"]),
        "llm_failures": int(delta["failures"]),
        "runtime_sec": round(float(elapsed), 4),
    }
    _audit_record(rec, total_evaluations, number_of_results, llm_mode)
    return rec


def _audit_record(rec: dict[str, Any], total_evals: int, n_res: int, llm_mode: str) -> None:
    if int(round(float(rec["true_evaluations"]))) != total_evals:
        raise ValueError(f"{_record_key(rec)} true_evaluations mismatch: {rec['true_evaluations']}")
    if int(round(float(rec["number_of_results"]))) != n_res:
        raise ValueError(f"{_record_key(rec)} number_of_results mismatch: {rec['number_of_results']}")
    if llm_mode == "llm":
        if int(rec.get("llm_failures", 0)) != 0:
            raise ValueError(f"{_record_key(rec)} llm_failures={rec.get('llm_failures')}")
        if int(rec.get("llm_calls", -1)) != int(rec["expected_llm_calls"]):
            raise ValueError(
                f"{_record_key(rec)} llm_calls={rec.get('llm_calls')} != expected {rec['expected_llm_calls']}"
            )


def _worker_task(args: tuple[int, float, int, str, int, str, str]) -> dict[str, Any]:
    tr, eta, n_var, prob, seed, llm_mode, device_name = args
    return run_one_sensitivity(
        refresh_period=tr,
        policy_update_rate=eta,
        n_var=n_var,
        problem_name=prob,
        seed=seed,
        llm_mode=llm_mode,
        device_name=device_name,
        backend=_worker_backend,
    )


# ---------------------------------------------------------------------------
# 锚点预填充与 checkpoint 读写
# ---------------------------------------------------------------------------
def _load_checkpoint(ckpt_path: Path, valid_keys: set[tuple[str, int, str, int]], llm_mode: str) -> dict[tuple[str, int, str, int], dict[str, Any]]:
    done: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    if not ckpt_path.exists():
        return done
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("backend_mode") != llm_mode:
            continue
        k = _record_key(rec)
        if k in valid_keys:
            done[k] = rec
    return done


def _prefill_default_anchors(
    sota_ckpt: Path,
    problems: tuple[tuple[int, str], ...],
    runs: int,
    completed: dict[tuple[str, int, str, int], dict[str, Any]],
    ckpt_path: Path,
) -> int:
    """只读复用 Formal SOTA checkpoint 中 Full (Tr=4, eta=0.65, K_LLM=12) 记录。"""
    if not sota_ckpt.exists():
        return 0
    prob_set = {(int(d), str(p)) for d, p in problems}
    default_cid = _config_id(DEFAULT_TR, DEFAULT_ETA)
    added = 0
    with ckpt_path.open("a", encoding="utf-8") as f:
        for line in sota_ckpt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("variant") != "Full" or r.get("backend_mode") != "llm":
                continue
            d, p, s = int(r["n_var"]), str(r["problem"]), int(r["seed"])
            if (d, p) not in prob_set or not (0 <= s < runs):
                continue
            key = (default_cid, d, p, s)
            if key in completed:
                continue
            ptok = int(r.get("llm_prompt_tokens", 0))
            ctok = int(r.get("llm_completion_tokens", 0))
            rec = {
                "config_id": default_cid,
                "refresh_period": DEFAULT_TR,
                "expected_llm_calls": 12,
                "policy_update_rate": DEFAULT_ETA,
                "n_var": d,
                "n_objs": int(r.get("n_objs", 4)),
                "problem": p,
                "seed": s,
                "hv": float(r["hv"]),
                "igd_plus": float(r["igd_plus"]),
                "true_evaluations": float(r["true_evaluations"]),
                "number_of_results": float(r["number_of_results"]),
                "backend_mode": "llm",
                "source": "reused_sota_full",
                "llm_calls": int(r.get("llm_calls", 12)),
                "llm_prompt_tokens": ptok,
                "llm_completion_tokens": ctok,
                "llm_total_tokens": ptok + ctok,
                "llm_failures": int(r.get("llm_failures", 0)),
                "runtime_sec": float(r.get("runtime_sec", 0.0)),
            }
            _audit_record(rec, 600, 25, "llm")
            completed[key] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
        f.flush()
    return added


def _load_best_sota_igd(sota_csv: Path, problems: tuple[tuple[int, str], ...], runs: int) -> dict[tuple[int, str], tuple[str, float]]:
    """读取同 seed=0..runs-1 下 5 个 SOTA 算法中最佳 (最低) 平均 IGD+ 作为参考虚线。"""
    if not sota_csv.exists():
        return {}
    df = pd.read_csv(sota_csv)
    df = df[(df["seed"].astype(int) < runs) & (df["variant"].isin(SOTA_ALGORITHMS))]
    best_map: dict[tuple[int, str], tuple[str, float]] = {}
    for d, p in problems:
        sub = df[(df["n_var"].astype(int) == d) & (df["problem"] == p)]
        if sub.empty:
            continue
        means = sub.groupby("variant")["igd_plus"].mean()
        best_alg = str(means.idxmin())
        best_map[(d, p)] = (best_alg, float(means.loc[best_alg]))
    return best_map


# ---------------------------------------------------------------------------
# 表格与 IEEE TETCI 出版级配图导出
# ---------------------------------------------------------------------------
def _fmt_mean_sd(vals: np.ndarray, *, high_scale: bool = False) -> str:
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    if high_scale:
        return f"{mu:.2f} ± {sd:.2f}"
    return f"{mu:.4f} ± {sd:.4f}"


def _style_three_line_sheet(ws, n_rows: int, n_cols: int) -> None:
    ws.views.sheetView[0].showGridLines = False
    for c in range(1, n_cols + 1):
        hc = ws.cell(2, c)
        hc.font = _FONT_HEADER
        hc.fill = _FILL_HEADER
        hc.border = _BORDER_TOP
        hc.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for r in range(3, n_rows + 1):
        for c in range(1, n_cols + 1):
            cell = ws.cell(r, c)
            if cell.font is None or cell.font.name != _FONT_NAME:
                cell.font = _FONT_BODY
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = _BORDER_BOTTOM if r == n_rows else _BORDER_NONE
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    tcell = ws.cell(1, 1)
    tcell.font = _FONT_TITLE
    tcell.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 24
    for r in range(3, n_rows + 1):
        ws.row_dimensions[r].height = 20
    for c in range(1, n_cols + 1):
        ws.column_dimensions[get_column_letter(c)].width = 20 if c > 2 else 16


def export_all(
    records: list[dict[str, Any]],
    problems: tuple[tuple[int, str], ...],
    runs: int,
    out_dir: Path,
    sota_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    raw_csv = out_dir / "raw_results.csv"
    df.sort_values(["refresh_period", "policy_update_rate", "n_var", "problem", "seed"]).to_csv(
        raw_csv, index=False, encoding="utf-8-sig"
    )

    best_sota = _load_best_sota_igd(sota_dir / "raw_results.csv", problems, runs)

    wb = openpyxl.Workbook()
    # 移除默认空表，按顺序创建
    wb.remove(wb.active)

    md_lines = [
        "# MAESTRO-MO 超参数敏感性与 Token 预算权衡汇总",
        "",
        f"- 种子数：`{runs}`（`seed = 0..{runs-1}`，共享 LHS 100 初始点，严格 `600 FEs`）",
        "- 显著性符号（双侧配对 Wilcoxon，α = 0.05，vs 默认锚点 `*`）：`+` 该配置显著更优，`-` 默认配置显著更优，`=` 无显著差异。",
        "",
    ]

    # ---------- Table 1: LLM Budget (K_LLM) ----------
    ws1 = wb.create_sheet("Table_LLM_Budget")
    prob_labels = [f"{d}D-{p}" for d, p in problems]
    hdr1 = ["Config (T_r)", "K_LLM", "Mean Tokens", "Mean Time (s)"] + [f"{pl} IGD+" for pl in prob_labels] + [f"{pl} HV" for pl in prob_labels]
    ws1.cell(1, 1, "Table I. Sensitivity to LLM Orchestration Budget K_LLM (η = 0.65, Default: K_LLM = 12*)")
    for ci, h in enumerate(hdr1, start=1):
        ws1.cell(2, ci, h)

    origin1_rows = []
    md_lines += ["## 一、LLM 协同编排预算 K_LLM（固定 η = 0.65）", "", "| Config | K_LLM | Mean Tokens | Time (s) | " + " | ".join(f"{pl} IGD+ (HV)" for pl in prob_labels) + " |", "| :--- | :---: | :---: | :---: | " + " | ".join(":---:" for _ in problems) + " |"]

    def_sub = df[df["config_id"] == _config_id(DEFAULT_TR, DEFAULT_ETA)]
    for ri, (tr, k_llm) in enumerate(BUDGET_GRID, start=3):
        cid = _config_id(tr, DEFAULT_ETA)
        sub = df[df["config_id"] == cid]
        is_def = (tr == DEFAULT_TR)
        tag = f"T_r = {tr}" + (" *" if is_def else "")
        tok_mean = float(sub["llm_total_tokens"].mean()) if not sub.empty else 0.0
        rt_mean = float(sub["runtime_sec"].mean()) if not sub.empty else 0.0
        ws1.cell(ri, 1, tag)
        ws1.cell(ri, 2, k_llm)
        ws1.cell(ri, 3, round(tok_mean, 0))
        ws1.cell(ri, 4, round(rt_mean, 2))
        if is_def:
            for c in range(1, len(hdr1) + 1):
                ws1.cell(ri, c).fill = _FILL_DEFAULT
                ws1.cell(ri, c).font = _FONT_BOLD

        origin_row = [k_llm, round(tok_mean, 1), round(rt_mean, 2)]
        md_cells = []
        for pi, (d, p) in enumerate(problems):
            ps = sub[(sub["n_var"] == d) & (sub["problem"] == p)].sort_values("seed")
            pd_def = def_sub[(def_sub["n_var"] == d) & (def_sub["problem"] == p)].sort_values("seed")
            igd_arr = ps["igd_plus"].to_numpy(dtype=float)
            hv_arr = ps["hv"].to_numpy(dtype=float)
            high_scale = p in {"DTLZ1", "DTLZ3"}
            if is_def or len(igd_arr) != len(pd_def) or len(igd_arr) < 5:
                mark_igd = ""
                mark_hv = ""
            else:
                # wilcoxon_relation(candidate, reference, higher_is_better) -> '+': cand better, '-': ref better
                mark_igd = " " + wilcoxon_relation(igd_arr, pd_def["igd_plus"].to_numpy(dtype=float), higher_is_better=False)
                mark_hv = " " + wilcoxon_relation(hv_arr, pd_def["hv"].to_numpy(dtype=float), higher_is_better=True)
            s_igd = _fmt_mean_sd(igd_arr, high_scale=high_scale) + mark_igd
            s_hv = _fmt_mean_sd(hv_arr, high_scale=False) + mark_hv
            ws1.cell(ri, 5 + pi, s_igd)
            ws1.cell(ri, 5 + len(problems) + pi, s_hv)
            origin_row.append(round(float(np.mean(igd_arr)), 6))
            md_cells.append(f"{s_igd} ({s_hv})")
        for pi, (d, p) in enumerate(problems):
            ps = sub[(sub["n_var"] == d) & (sub["problem"] == p)]
            origin_row.append(round(float(ps["hv"].mean()), 6))
        origin1_rows.append(origin_row)
        md_lines.append(f"| {tag} | {k_llm} | {tok_mean:.0f} | {rt_mean:.2f} | " + " | ".join(md_cells) + " |")
    _style_three_line_sheet(ws1, 2 + len(BUDGET_GRID), len(hdr1))

    # ---------- Table 2: Trust Rate (eta) ----------
    ws2 = wb.create_sheet("Table_Trust_Rate")
    hdr2 = ["Policy Rate η", "Mean Tokens", "Mean Time (s)"] + [f"{pl} IGD+" for pl in prob_labels] + [f"{pl} HV" for pl in prob_labels]
    ws2.cell(1, 1, "Table II. Sensitivity to Trust-Weighted Update Rate η (K_LLM = 12, Default: η = 0.65*)")
    for ci, h in enumerate(hdr2, start=1):
        ws2.cell(2, ci, h)

    origin2_rows = []
    md_lines += ["", "## 二、信任加权策略更新基率 η（固定 K_LLM = 12, T_r = 4）", "", "| η | Mean Tokens | Time (s) | " + " | ".join(f"{pl} IGD+ (HV)" for pl in prob_labels) + " |", "| :--- | :---: | :---: | " + " | ".join(":---:" for _ in problems) + " |"]

    for ri, eta in enumerate(ETA_GRID, start=3):
        cid = _config_id(DEFAULT_TR, eta)
        sub = df[df["config_id"] == cid]
        is_def = abs(eta - DEFAULT_ETA) < 1e-9
        tag = f"{eta:.2f}" + (" *" if is_def else "")
        tok_mean = float(sub["llm_total_tokens"].mean()) if not sub.empty else 0.0
        rt_mean = float(sub["runtime_sec"].mean()) if not sub.empty else 0.0
        ws2.cell(ri, 1, tag)
        ws2.cell(ri, 2, round(tok_mean, 0))
        ws2.cell(ri, 3, round(rt_mean, 2))
        if is_def:
            for c in range(1, len(hdr2) + 1):
                ws2.cell(ri, c).fill = _FILL_DEFAULT
                ws2.cell(ri, c).font = _FONT_BOLD

        origin_row = [eta, round(tok_mean, 1), round(rt_mean, 2)]
        md_cells = []
        for pi, (d, p) in enumerate(problems):
            ps = sub[(sub["n_var"] == d) & (sub["problem"] == p)].sort_values("seed")
            pd_def = def_sub[(def_sub["n_var"] == d) & (def_sub["problem"] == p)].sort_values("seed")
            igd_arr = ps["igd_plus"].to_numpy(dtype=float)
            hv_arr = ps["hv"].to_numpy(dtype=float)
            high_scale = p in {"DTLZ1", "DTLZ3"}
            if is_def or len(igd_arr) != len(pd_def) or len(igd_arr) < 5:
                mark_igd = ""
                mark_hv = ""
            else:
                mark_igd = " " + wilcoxon_relation(igd_arr, pd_def["igd_plus"].to_numpy(dtype=float), higher_is_better=False)
                mark_hv = " " + wilcoxon_relation(hv_arr, pd_def["hv"].to_numpy(dtype=float), higher_is_better=True)
            s_igd = _fmt_mean_sd(igd_arr, high_scale=high_scale) + mark_igd
            s_hv = _fmt_mean_sd(hv_arr, high_scale=False) + mark_hv
            ws2.cell(ri, 4 + pi, s_igd)
            ws2.cell(ri, 4 + len(problems) + pi, s_hv)
            origin_row.append(round(float(np.mean(igd_arr)), 6))
            md_cells.append(f"{s_igd} ({s_hv})")
        for pi, (d, p) in enumerate(problems):
            ps = sub[(sub["n_var"] == d) & (sub["problem"] == p)]
            origin_row.append(round(float(ps["hv"].mean()), 6))
        origin2_rows.append(origin_row)
        md_lines.append(f"| {tag} | {tok_mean:.0f} | {rt_mean:.2f} | " + " | ".join(md_cells) + " |")
    _style_three_line_sheet(ws2, 2 + len(ETA_GRID), len(hdr2))

    # ---------- OriginPro 纯均值页 ----------
    ws_o1 = wb.create_sheet("Origin_LLM_Budget_Mean")
    oh1 = ["K_LLM", "Mean_Tokens", "Mean_Time_s"] + [f"{pl}_IGD+" for pl in prob_labels] + [f"{pl}_HV" for pl in prob_labels]
    ws_o1.append(oh1)
    ws_o1.append(["X"] + ["Y"] * (len(oh1) - 1))
    for rw in origin1_rows:
        ws_o1.append(rw)

    ws_o2 = wb.create_sheet("Origin_Trust_Rate_Mean")
    oh2 = ["Eta", "Mean_Tokens", "Mean_Time_s"] + [f"{pl}_IGD+" for pl in prob_labels] + [f"{pl}_HV" for pl in prob_labels]
    ws_o2.append(oh2)
    ws_o2.append(["X"] + ["Y"] * (len(oh2) - 1))
    for rw in origin2_rows:
        ws_o2.append(rw)

    xlsx_path = out_dir / "paper_sensitivity_v47.xlsx"
    wb.save(xlsx_path)
    wb.close()

    md_path = out_dir / "sensitivity_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # ---------- IEEE TETCI 出版级 2×3 敏感性配图 ----------
    _plot_sensitivity_figure(df, problems, best_sota, out_dir)
    print(f"[SENS] Exported -> {raw_csv}, {xlsx_path}, {md_path}")


def _plot_sensitivity_figure(
    df: pd.DataFrame,
    problems: tuple[tuple[int, str], ...],
    best_sota: dict[tuple[int, str], tuple[str, float]],
    out_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    n_cols = len(problems)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.15 * n_cols, 6.4), dpi=300)
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    crimson = "#C0392B"
    ref_blue = "#0072B2"
    tok_gray = "#64748B"

    # 上排: LLM Budget K_LLM (双 Y 轴在右侧最末展示 Token 或直接轻标)
    ks = [k for _, k in BUDGET_GRID]
    trs = [tr for tr, _ in BUDGET_GRID]
    for ci, (d, p) in enumerate(problems):
        ax = axes[0, ci]
        means = []
        stds = []
        toks = []
        for tr in trs:
            sub = df[(df["config_id"] == _config_id(tr, DEFAULT_ETA)) & (df["n_var"] == d) & (df["problem"] == p)]
            arr = sub["igd_plus"].to_numpy(dtype=float)
            means.append(float(np.mean(arr)))
            stds.append(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)
            toks.append(float(sub["llm_total_tokens"].mean()) / 1000.0)
        means_a, stds_a = np.array(means), np.array(stds)
        ax.plot(ks, means_a, color=crimson, lw=2.1, marker="o", markersize=5.2, label="MAESTRO-MO", zorder=3)
        ax.fill_between(ks, means_a - stds_a, means_a + stds_a, color=crimson, alpha=0.12, zorder=2)
        def_i = trs.index(DEFAULT_TR)
        ax.scatter([ks[def_i]], [means_a[def_i]], marker="*", s=165, color="#F59E0B", edgecolor="#1E293B", linewidth=0.8, zorder=5, label="Default (K=12)")
        if (d, p) in best_sota:
            b_alg, b_val = best_sota[(d, p)]
            ax.axhline(b_val, color=ref_blue, ls="--", lw=1.35, alpha=0.85, label=f"Best SOTA ({b_alg})", zorder=1)
        ax.set_xticks(ks)
        ax.set_xticklabels([f"{k}\n({t:.1f}k)" if max(toks) > 0 else f"{k}" for k, t in zip(ks, toks)])
        ax.set_xlabel("LLM Calls $K_{\\mathrm{LLM}}$ (Tokens/run)")
        if ci == 0:
            ax.set_ylabel("Mean IGD$^+$")
        panel_letter = chr(ord("a") + ci)
        ax.set_title(f"({panel_letter}) {p} (D = {d})")
        ax.grid(True, linestyle="--", alpha=0.32)
        # 动态留出顶部图例空间，避免遮挡任何数据点
        lo, hi = ax.get_ylim()
        span = max(hi - lo, 1e-6)
        ax.set_ylim(lo - 0.05 * span, hi + 0.24 * span)
        ax.legend(loc="upper right", fontsize=6.9, framealpha=0.92, edgecolor="#CBD5E1")

    # 下排: Trust-Weighted Update Rate eta
    etas = list(ETA_GRID)
    for ci, (d, p) in enumerate(problems):
        ax = axes[1, ci]
        means = []
        stds = []
        for eta in etas:
            sub = df[(df["config_id"] == _config_id(DEFAULT_TR, eta)) & (df["n_var"] == d) & (df["problem"] == p)]
            arr = sub["igd_plus"].to_numpy(dtype=float)
            means.append(float(np.mean(arr)))
            stds.append(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)
        means_a, stds_a = np.array(means), np.array(stds)
        ax.plot(etas, means_a, color=crimson, lw=2.1, marker="o", markersize=5.2, label="MAESTRO-MO", zorder=3)
        ax.fill_between(etas, means_a - stds_a, means_a + stds_a, color=crimson, alpha=0.12, zorder=2)
        def_i = etas.index(DEFAULT_ETA)
        ax.scatter([etas[def_i]], [means_a[def_i]], marker="*", s=165, color="#F59E0B", edgecolor="#1E293B", linewidth=0.8, zorder=5, label="Default (η=0.65)")
        if (d, p) in best_sota:
            b_alg, b_val = best_sota[(d, p)]
            ax.axhline(b_val, color=ref_blue, ls="--", lw=1.35, alpha=0.85, label=f"Best SOTA ({b_alg})", zorder=1)
        ax.set_xticks(etas)
        ax.set_xticklabels([f"{e:.2f}" for e in etas])
        ax.set_xlabel("Trust-Weighted Update Rate $\\eta$")
        if ci == 0:
            ax.set_ylabel("Mean IGD$^+$")
        panel_letter = chr(ord("a") + n_cols + ci)
        ax.set_title(f"({panel_letter}) {p} (D = {d})")
        ax.grid(True, linestyle="--", alpha=0.32)
        lo, hi = ax.get_ylim()
        span = max(hi - lo, 1e-6)
        ax.set_ylim(lo - 0.05 * span, hi + 0.24 * span)
        ax.legend(loc="upper right", fontsize=6.9, framealpha=0.92, edgecolor="#CBD5E1")

    fig.tight_layout(h_pad=2.0, w_pad=1.6)
    png_path = out_dir / "fig_hyperparameter_sensitivity.png"
    pdf_path = out_dir / "fig_hyperparameter_sensitivity.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[SENS] Saved figure -> {png_path} & {pdf_path}")


def _parse_problems(text: str) -> tuple[tuple[int, str], ...]:
    items = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        d_s, prob = part.split(":", 1)
        items.append((int(d_s), prob.strip()))
    return tuple(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="MAESTRO-MO 双超参数敏感性分析实验")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-interval", type=float, default=0.35)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-backoff", type=float, default=1.5)
    parser.add_argument("--llm-mode", choices=("llm", "rule"), default="llm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--problems", default="30:DTLZ1,30:DTLZ4,50:DTLZ2")
    parser.add_argument("--sota-dir", default=str(DEFAULT_SOTA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--no-reuse-anchor", action="store_true")
    args = parser.parse_args()

    problems = _parse_problems(args.problems)
    configs = _unique_configs()
    out_dir = Path(args.output_dir)
    sota_dir = Path(args.sota_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.jsonl"

    valid_keys = {
        (_config_id(tr, eta), int(d), str(p), s)
        for tr, eta, _ in configs
        for d, p in problems
        for s in range(args.runs)
    }
    completed = _load_checkpoint(ckpt_path, valid_keys, args.llm_mode)

    if args.llm_mode == "llm" and not args.no_reuse_anchor and not args.export_only:
        reused = _prefill_default_anchors(sota_dir / "checkpoint.jsonl", problems, args.runs, completed, ckpt_path)
        if reused:
            print(f"[SENS] Reused {reused} default anchor runs (Tr=4, eta=0.65, K_LLM=12) from {sota_dir}", flush=True)

    tasks = [
        (tr, eta, d, p, s, args.llm_mode, args.device)
        for d, p in problems
        for tr, eta, _ in configs
        for s in range(args.runs)
        if (_config_id(tr, eta), int(d), str(p), s) not in completed
    ]
    print(f"[SENS] total_grid={len(valid_keys)} already_done={len(completed)} remaining={len(tasks)} workers={args.workers} mode={args.llm_mode}", flush=True)

    if not args.export_only and tasks:
        with ckpt_path.open("a", encoding="utf-8") as ckpt_file:
            if args.workers <= 1:
                backend = RuleBasedBackend() if args.llm_mode == "rule" else OpenAICompatibleBackend.from_env(
                    max_retries=args.max_retries,
                    retry_backoff=args.retry_backoff,
                    min_request_interval=args.min_interval,
                    failure_mode="raise",
                    max_tokens=1280,
                    max_format_attempts=1,
                    cache_size=0,
                )
                for idx, (tr, eta, d, p, s, llm_mode, dev) in enumerate(tasks, start=1):
                    rec = run_one_sensitivity(
                        refresh_period=tr,
                        policy_update_rate=eta,
                        n_var=d,
                        problem_name=p,
                        seed=s,
                        llm_mode=llm_mode,
                        device_name=dev,
                        backend=backend,
                    )
                    completed[_record_key(rec)] = rec
                    ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_file.flush()
                    print(
                        f"[{idx}/{len(tasks)}] {d}D {p} {rec['config_id']} seed={s} "
                        f"calls={rec['llm_calls']} tok={rec['llm_total_tokens']} "
                        f"HV={rec['hv']:.4f} IGD+={rec['igd_plus']:.4f} time={rec['runtime_sec']:.2f}s",
                        flush=True,
                    )
            else:
                ctx = multiprocessing.get_context("spawn")
                mp_clock = ctx.Value("d", 0.0)
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=ctx,
                    initializer=_init_worker,
                    initargs=(args.llm_mode, args.min_interval, args.max_retries, args.retry_backoff, mp_clock),
                ) as executor:
                    pending = set()
                    it = iter(tasks)
                    max_inflight = args.workers * 2
                    done_cnt = 0
                    while True:
                        while len(pending) < max_inflight:
                            try:
                                item = next(it)
                            except StopIteration:
                                break
                            pending.add(executor.submit(_worker_task, item))
                        if not pending:
                            break
                        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            rec = fut.result()
                            done_cnt += 1
                            completed[_record_key(rec)] = rec
                            ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            ckpt_file.flush()
                            print(
                                f"[{done_cnt}/{len(tasks)}] {rec['n_var']}D {rec['problem']} {rec['config_id']} "
                                f"seed={rec['seed']} calls={rec['llm_calls']} tok={rec['llm_total_tokens']} "
                                f"HV={rec['hv']:.4f} IGD+={rec['igd_plus']:.4f} time={rec['runtime_sec']:.2f}s",
                                flush=True,
                            )

    if len(completed) < len(valid_keys):
        print(f"[SENS] Incomplete: {len(completed)}/{len(valid_keys)} done; skipping final export.", flush=True)
        return

    export_all(list(completed.values()), problems, args.runs, out_dir, sota_dir)


if __name__ == "__main__":
    main()
