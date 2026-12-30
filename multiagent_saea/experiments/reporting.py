"""实验结果汇总、数值报告和 Wilcoxon 统计。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .protocol import DTLZ_PROBLEMS, VARIANTS, _format_mean_std

PROPOSED_ALGORITHM_NAME = "MAESTRO-MO"
PROPOSED_ALGORITHM_FULL_NAME = (
    "Multi-Agent Hierarchical Strategy Orchestrator for Expensive Multi-Objective Optimization"
)


def display_variant_name(name: str) -> str:
    """将内部参考键名 ``Full`` 映射为正式论文算法名称 ``MAESTRO-MO``。"""

    return PROPOSED_ALGORITHM_NAME if str(name) == "Full" else str(name)


def _variant_order(frame: pd.DataFrame) -> list[str]:
    """保留协议顺序，并把独立诊断基线追加到报告。"""

    available = set(frame["variant"].astype(str).unique())
    ordered = [variant for variant in VARIANTS if variant in available]
    ordered.extend(sorted(available.difference(ordered)))
    return ordered

def _summary_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["problem", "variant"]
    if "n_var" in frame.columns and frame["n_var"].nunique() > 1:
        group_columns.insert(0, "n_var")
    return (
        frame.groupby(group_columns, as_index=False)
        .agg(
            hv_mean=("hv", "mean"),
            hv_std=("hv", "std"),
            igd_plus_mean=("igd_plus", "mean"),
            igd_plus_std=("igd_plus", "std"),
            evaluations_mean=("true_evaluations", "mean"),
        )
    )


def _write_summary(frame: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    summary = _summary_statistics(frame)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    return summary


def _write_usage_summary(frame: pd.DataFrame, output_dir: Path) -> None:
    """保存每个方法的 LLM 调用和 token 用量。"""

    usage_columns = [
        "agent_request_slots",
        "memory_retrieval_opportunities",
        "llm_calls",
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_failures",
        "llm_cache_hits",
    ]
    if not set(usage_columns).issubset(frame.columns):
        return
    group_columns = ["problem", "variant"]
    if "n_var" in frame.columns and frame["n_var"].nunique() > 1:
        group_columns.insert(0, "n_var")
    usage = frame.groupby(group_columns, as_index=False)[usage_columns].agg(["sum", "mean"])
    usage.columns = [
        "_".join(str(part) for part in column if str(part) != "") if isinstance(column, tuple) else str(column)
        for column in usage.columns
    ]
    usage.to_csv(output_dir / "llm_usage.csv", index=False, encoding="utf-8-sig")


def _write_trial_summary(frame: pd.DataFrame, output_dir: Path) -> None:
    """保存策略试运行接受和回滚统计，便于复核安全策略是否生效。"""

    trial_columns = [
        "trial_slots",
        "unused_trial_slots",
        "online_memory_retrievals",
        "memory_fusions",
        "memory_parameter_changes",
        "online_memory_records",
        "coordinated_memory_records",
        "joint_dispatches",
        "diagnostic_reallocations",
        "partial_rollbacks",
        "policy_trials",
        "accepted_trials",
        "rollback_trials",
        "trial_gain_mean",
        "objective_gain_mean",
        "hypervolume_gain_mean",
        "diagnostic_gain_mean",
    ]
    optional_columns = [
        "loo_arbitration_calls",
        "loo_model_rejections",
        "portfolio_regime_steps",
        "episodic_residual_rectifications",
        "episodic_transition_offspring",
    ]
    if not set(trial_columns).issubset(frame.columns):
        return
    selected_columns = [*trial_columns, *(c for c in optional_columns if c in frame.columns)]
    group_columns = ["problem", "variant"]
    if "n_var" in frame.columns and frame["n_var"].nunique() > 1:
        group_columns.insert(0, "n_var")
    summary = frame.groupby(group_columns, as_index=False)[selected_columns].agg(["sum", "mean"])
    summary.columns = [
        "_".join(str(part) for part in column if str(part) != "")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "policy_trial_summary.csv", index=False, encoding="utf-8-sig")


def _write_formula_activation_summary(frame: pd.DataFrame, output_dir: Path) -> None:
    """汇总结构公式的实际进入候选池比例。"""

    columns = {
        "formula_activation_attempts",
        "formula_effective_activations",
        "formula_real_trial_evaluations",
        "formula_effective_activation_rate",
    }
    if not columns.issubset(frame.columns):
        return
    group_columns = ["problem", "variant"]
    if "n_var" in frame.columns and frame["n_var"].nunique() > 1:
        group_columns.insert(0, "n_var")
    summary = (
        frame.groupby(group_columns, as_index=False)[list(columns)]
        .agg(["sum", "mean"])
    )
    summary.columns = [
        "_".join(str(part) for part in column if str(part) != "")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "formula_activation_summary.csv", index=False, encoding="utf-8-sig")


def _write_population_restructure_summary(frame: pd.DataFrame, output_dir: Path) -> None:
    """按组合后候选池、引导后代、实际评估后代三个口径汇总。"""

    columns = {
        "population_restructure_attempts",
        "population_restructure_effective",
        "reference_direction_parent_calls",
        "population_restructure_activation_rate",
    }
    if not columns.issubset(frame.columns):
        return
    group_columns = ["problem", "variant"]
    if "n_var" in frame.columns and frame["n_var"].nunique() > 1:
        group_columns.insert(0, "n_var")
    if "guided_offspring_evaluated" in frame.columns:
        columns.add("guided_offspring_evaluated")
    summary = frame.groupby(group_columns, as_index=False)[sorted(columns)].agg(["sum", "mean"])
    summary.columns = [
        "_".join(str(part) for part in column if str(part) != "")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / "population_restructure_summary.csv", index=False, encoding="utf-8-sig")


def _numeric_metric_table(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """按方法和问题整理均值 ± 标准差数值。"""

    rows: list[dict[str, str]] = []
    grouped = frame.groupby(["problem", "variant"])[metric]
    available_problems = set(frame["problem"].astype(str).unique())
    problem_names = [name for name in DTLZ_PROBLEMS if name in available_problems]
    variants = _variant_order(frame)
    for variant in variants:
        row: dict[str, str] = {"variant": variant}
        for problem_name in problem_names:
            values = grouped.get_group((problem_name, variant)).to_numpy()
            ddof = 1 if values.size > 1 else 0
            row[problem_name] = _format_mean_std(float(np.mean(values)), float(np.std(values, ddof=ddof)))
        rows.append(row)
    return pd.DataFrame(rows, columns=["variant", *problem_names])


def _numeric_tables_markdown(frame: pd.DataFrame) -> str:
    """生成包含 HV 和 IGD+ 均值 ± 标准差的 Markdown 表格。"""

    dimensions = sorted(frame["n_var"].unique().tolist()) if "n_var" in frame.columns else [None]
    run_count = int(frame["seed"].nunique())
    result_count = int(frame["number_of_results"].iloc[0]) if "number_of_results" in frame.columns else 1
    sections = [
        "# 数值结果汇总",
        "",
        f"每个单元格为 {run_count} 次独立运行的均值 ± 标准差。每次运行从最终候选集中取 {result_count} 个结果计算指标。HV 越大越好，IGD+ 越小越好。",
        "",
    ]
    for dimension in dimensions:
        subset = frame if dimension is None else frame[frame.n_var == dimension]
        if dimension is not None:
            sections.extend([f"## 决策维度 n_var={dimension}", ""])
        sections.extend(
            [
                "### HV",
                "",
                _numeric_metric_table(subset, "hv").to_markdown(index=False),
                "",
                "### IGD+",
                "",
                _numeric_metric_table(subset, "igd_plus").to_markdown(index=False),
                "",
            ]
        )
    return "\n".join(sections)


def _write_numeric_summary(frame: pd.DataFrame, output_dir: Path) -> None:
    (output_dir / "numeric_summary.md").write_text(_numeric_tables_markdown(frame), encoding="utf-8")


def wilcoxon_relation(
    proposed: list[float] | np.ndarray,
    baseline: list[float] | np.ndarray,
    higher_is_better: bool,
    alpha: float = 0.05,
) -> str:
    """返回以 proposed 相对 baseline 的 +、- 或 =。"""

    proposed_arr = np.asarray(proposed, dtype=float)
    baseline_arr = np.asarray(baseline, dtype=float)
    difference = proposed_arr - baseline_arr if higher_is_better else baseline_arr - proposed_arr
    difference = difference[np.isfinite(difference)]
    if difference.size == 0 or np.allclose(difference, 0.0):
        return "="
    try:
        _, p_value = wilcoxon(difference, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        return "="
    if p_value < alpha and float(np.median(difference)) > 0:
        return "+"
    if p_value < alpha and float(np.median(difference)) < 0:
        return "-"
    return "="


def _wilcoxon_matrix(frame: pd.DataFrame, metric: str, higher_is_better: bool) -> pd.DataFrame:
    frame = frame.sort_values("seed")
    available_problems = set(frame["problem"].astype(str).unique())
    problem_names = [name for name in DTLZ_PROBLEMS if name in available_problems]
    variants = [variant for variant in _variant_order(frame) if variant != "Full"]
    rows: list[dict[str, Any]] = []
    for variant in variants:
        row: dict[str, Any] = {"variant": variant}
        plus = minus = equal = 0
        for problem_name in problem_names:
            proposed = frame[(frame.problem == problem_name) & (frame.variant == "Full")][metric].to_numpy()
            baseline = frame[(frame.problem == problem_name) & (frame.variant == variant)][metric].to_numpy()
            # PlatEMO / IEEE TEVC 约定：+ 表示对应消融变体显著更优（Full 更差），- 表示 Full 显著更优
            relation = wilcoxon_relation(baseline, proposed, higher_is_better=higher_is_better)
            row[problem_name] = relation
            if relation == "+":
                plus += 1
            elif relation == "-":
                minus += 1
            else:
                equal += 1
        row["+/-/="] = f"{plus}/{minus}/{equal}"
        rows.append(row)
    return pd.DataFrame(rows, columns=["variant", *problem_names, "+/-/="])


def _append_wilcoxon_total_row(table: pd.DataFrame, problem_columns: list[str]) -> pd.DataFrame:
    """在 Wilcoxon 表格底部追加跨版本的 +/−/= 汇总行。"""

    total: dict[str, str] = {"variant": "总计 (+/-/=)"}
    total_plus = total_minus = total_equal = 0
    for problem_name in problem_columns:
        values = table[problem_name].tolist()
        plus = values.count("+")
        minus = values.count("-")
        equal = values.count("=")
        total[problem_name] = f"{plus}/{minus}/{equal}"
        total_plus += plus
        total_minus += minus
        total_equal += equal
    total["+/-/="] = f"{total_plus}/{total_minus}/{total_equal}"
    return pd.concat([table, pd.DataFrame([total], columns=table.columns)], ignore_index=True)


def _wilcoxon_aggregate(frame: pd.DataFrame, metric: str, higher_is_better: bool) -> pd.DataFrame:
    """汇总所有决策维度和 DTLZ 问题的 Wilcoxon 符号。"""

    frame = frame.sort_values("seed")
    dimensions = sorted(frame["n_var"].astype(int).unique().tolist())
    available_problems = set(frame["problem"].astype(str).unique())
    problem_names = [name for name in DTLZ_PROBLEMS if name in available_problems]
    variants = _variant_order(frame)
    rows: list[dict[str, Any]] = []
    for variant in [item for item in variants if item != "Full"]:
        counts = {"+": 0, "-": 0, "=": 0}
        for dimension in dimensions:
            for problem_name in problem_names:
                proposed = frame[
                    (frame.n_var == dimension)
                    & (frame.problem == problem_name)
                    & (frame.variant == "Full")
                ][metric].to_numpy()
                baseline = frame[
                    (frame.n_var == dimension)
                    & (frame.problem == problem_name)
                    & (frame.variant == variant)
                ][metric].to_numpy()
                # 困难场景可能只覆盖部分维度-问题组合。缺失组合不应
                # 被当成无差异，否则跨维度 +/−/= 统计会虚增。
                if proposed.size == 0 or baseline.size == 0:
                    continue
                # PlatEMO / IEEE TEVC 约定：+ 表示对应消融变体显著更优（Full 更差），- 表示 Full 显著更优
                counts[wilcoxon_relation(baseline, proposed, higher_is_better)] += 1
        rows.append(
            {
                "variant": variant,
                "+": counts["+"],
                "-": counts["-"],
                "=": counts["="],
                "+/-/=": f"{counts['+']}/{counts['-']}/{counts['=']}",
            }
        )
    return pd.DataFrame(rows, columns=["variant", "+", "-", "=", "+/-/="])


def _write_wilcoxon_tables(frame: pd.DataFrame, output_dir: Path) -> None:
    hv_table = _wilcoxon_matrix(frame, "hv", higher_is_better=True)
    igd_table = _wilcoxon_matrix(frame, "igd_plus", higher_is_better=False)
    problem_names = [
        name for name in DTLZ_PROBLEMS
        if name in set(frame["problem"].astype(str).unique())
    ]
    hv_table_with_total = _append_wilcoxon_total_row(hv_table, problem_names)
    igd_table_with_total = _append_wilcoxon_total_row(igd_table, problem_names)
    hv_table_with_total.to_csv(output_dir / "wilcoxon_hv.csv", index=False, encoding="utf-8-sig")
    igd_table_with_total.to_csv(output_dir / "wilcoxon_igd_plus.csv", index=False, encoding="utf-8-sig")
    run_count = int(frame["seed"].nunique())

    lines = [
        "# Wilcoxon 消融统计表",
        "",
        f"采用 PlatEMO / IEEE TEVC 统一符号约定（对应消融变体相对完整算法 `{PROPOSED_ALGORITHM_NAME}`）：`+` 表示消融变体显著更优（即 `{PROPOSED_ALGORITHM_NAME}` 显著更差），`-` 表示消融变体显著更差（即 `{PROPOSED_ALGORITHM_NAME}` 显著更优），`=` 表示无显著差异。显著性水平为 0.05，配对样本为 {run_count} 次独立运行。",
        "",
        "## HV",
        "",
        hv_table_with_total.to_markdown(index=False),
        "",
        "## IGD+",
        "",
        igd_table_with_total.to_markdown(index=False),
        "",
        "表格最后一行为跨消融版本的 `+/-/=` 汇总，最右列为每个版本跨 DTLZ1-DTLZ7 的统计。",
    ]
    (output_dir / "wilcoxon_tables.md").write_text("\n".join(lines), encoding="utf-8")


def export_ablation_excel(
    frame: pd.DataFrame,
    output_dir: Path,
    filename: str = "paper_ablation_tables.xlsx",
) -> Path:
    """导出与 SOTA 对比表完全统一 IEEE 三线表风格与 PlatEMO +/-/= 约定的消融论文 Excel。"""

    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    font_name = "Times New Roman"
    f_header = Font(name=font_name, size=10, bold=True, color="1A1A1A")
    f_body = Font(name=font_name, size=10, bold=False, color="1A1A1A")
    f_best = Font(name=font_name, size=10, bold=True, color="0B3D6B")
    f_sub = Font(name=font_name, size=10, bold=True, italic=True, color="1A1A1A")
    f_tot = Font(name=font_name, size=10, bold=True, color="0B3D6B")
    f_note = Font(name=font_name, size=9, italic=True, color="555555")
    f_sec = Font(name=font_name, size=11, bold=True, color="0B3D6B")

    fill_header = PatternFill(start_color="F2F4F8", end_color="F2F4F8", fill_type="solid")
    fill_best = PatternFill(start_color="EAF2FA", end_color="EAF2FA", fill_type="solid")
    fill_sub = PatternFill(start_color="F8F9FB", end_color="F8F9FB", fill_type="solid")
    fill_tot = PatternFill(start_color="E8EEF5", end_color="E8EEF5", fill_type="solid")

    thin = Side(style="thin", color="444444")
    thick = Side(style="medium", color="1A1A1A")
    light = Side(style="hair", color="CCCCCC")
    align_c = Alignment(horizontal="center", vertical="center")
    align_l = Alignment(horizontal="left", vertical="center")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = _variant_order(frame)
    # Full 放最末列作为参考基线
    if "Full" in variants:
        variants = [v for v in variants if v != "Full"] + ["Full"]
    baselines = [v for v in variants if v != "Full"]
    dimensions = sorted(frame["n_var"].astype(int).unique().tolist()) if "n_var" in frame.columns else [0]
    available_probs = set(frame["problem"].astype(str).unique())
    problems = [p for p in DTLZ_PROBLEMS if p in available_probs]
    if not problems:
        problems = sorted(available_probs)

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    def build_sheet(title: str, metric: str, higher_is_better: bool, caption: str) -> dict[str, str]:
        ws = wb.create_sheet(title=title)
        ws.views.sheetView[0].showGridLines = True
        n_cols = 2 + len(variants)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
        cap = ws.cell(row=1, column=1, value=caption)
        cap.font = f_sec
        cap.alignment = align_l
        ws.row_dimensions[1].height = 24

        headers = ["Dim", "Problem", *(display_variant_name(v) for v in variants)]
        for c_i, h in enumerate(headers, start=1):
            c = ws.cell(row=2, column=c_i, value=h)
            c.font = f_header
            c.fill = fill_header
            c.alignment = align_c
            c.border = Border(top=thick, bottom=thin)
        ws.row_dimensions[2].height = 22

        total_counts = {b: [0, 0, 0] for b in baselines}
        row_cur = 3
        for dim in dimensions:
            dim_counts = {b: [0, 0, 0] for b in baselines}
            dim_start = row_cur
            for prob in problems:
                if "n_var" in frame.columns:
                    sub = frame[(frame["n_var"].astype(int) == dim) & (frame["problem"] == prob)]
                else:
                    sub = frame[frame["problem"] == prob]
                if sub.empty:
                    continue
                means: dict[str, float] = {}
                stds: dict[str, float] = {}
                vals_map: dict[str, tuple[np.ndarray, list[int]]] = {}
                for var in variants:
                    g = sub[sub["variant"] == var].sort_values("seed")
                    if g.empty:
                        continue
                    arr = g[metric].to_numpy(dtype=float)
                    vals_map[var] = (arr, g["seed"].astype(int).tolist())
                    means[var] = float(np.mean(arr))
                    stds[var] = float(np.std(arr, ddof=1 if arr.size > 1 else 0))
                if not means:
                    continue
                best_val = max(means.values()) if higher_is_better else min(means.values())

                d_lbl = f"{dim}D" if dim > 0 else "—"
                c_d = ws.cell(row=row_cur, column=1, value=d_lbl)
                c_d.font = f_body
                c_d.alignment = align_c
                c_d.border = Border(bottom=light)
                c_p = ws.cell(row=row_cur, column=2, value=prob)
                c_p.font = f_body
                c_p.alignment = align_c
                c_p.border = Border(bottom=light)

                for c_i, var in enumerate(variants, start=3):
                    if var not in means:
                        cell = ws.cell(row=row_cur, column=c_i, value="—")
                        cell.font = f_body
                        cell.alignment = align_c
                        cell.border = Border(bottom=light)
                        continue
                    text = f"{means[var]:.4f} ± {stds[var]:.4f}"
                    if var != "Full" and "Full" in vals_map:
                        b_arr, b_seeds = vals_map[var]
                        f_arr, f_seeds = vals_map["Full"]
                        common = sorted(set(b_seeds).intersection(f_seeds))
                        if b_seeds == f_seeds and b_arr.size >= 5:
                            sign = wilcoxon_relation(b_arr, f_arr, higher_is_better=higher_is_better)
                        elif len(common) >= 5:
                            bi = [b_seeds.index(s) for s in common]
                            fi = [f_seeds.index(s) for s in common]
                            sign = wilcoxon_relation(b_arr[bi], f_arr[fi], higher_is_better=higher_is_better)
                        else:
                            sign = "="
                        text = f"{text} ({sign})"
                        pos = 0 if sign == "+" else (1 if sign == "-" else 2)
                        dim_counts[var][pos] += 1
                        total_counts[var][pos] += 1
                    cell = ws.cell(row=row_cur, column=c_i, value=text)
                    is_best = abs(means[var] - best_val) <= 1e-12
                    cell.font = f_best if is_best else f_body
                    if is_best:
                        cell.fill = fill_best
                    cell.alignment = align_c
                    cell.border = Border(bottom=light)
                ws.row_dimensions[row_cur].height = 20
                row_cur += 1

            if row_cur > dim_start:
                ws.merge_cells(start_row=row_cur, start_column=1, end_row=row_cur, end_column=2)
                sub_lbl = ws.cell(row=row_cur, column=1, value=f"Subtotal {dim}D (+/-/=)" if dim > 0 else "Subtotal (+/-/=)")
                sub_lbl.font = f_sub
                sub_lbl.fill = fill_sub
                sub_lbl.alignment = align_c
                sub_lbl.border = Border(top=thin, bottom=thin)
                ws.cell(row=row_cur, column=2).border = Border(top=thin, bottom=thin)
                for c_i, var in enumerate(variants, start=3):
                    val = "—" if var == "Full" else f"{dim_counts[var][0]}/{dim_counts[var][1]}/{dim_counts[var][2]}"
                    cell = ws.cell(row=row_cur, column=c_i, value=val)
                    cell.font = f_sub
                    cell.fill = fill_sub
                    cell.alignment = align_c
                    cell.border = Border(top=thin, bottom=thin)
                ws.row_dimensions[row_cur].height = 21
                row_cur += 1

        ws.merge_cells(start_row=row_cur, start_column=1, end_row=row_cur, end_column=2)
        tot_lbl = ws.cell(row=row_cur, column=1, value="Total (+/-/=)")
        tot_lbl.font = f_tot
        tot_lbl.fill = fill_tot
        tot_lbl.alignment = align_c
        tot_lbl.border = Border(top=thin, bottom=thick)
        ws.cell(row=row_cur, column=2).border = Border(top=thin, bottom=thick)
        total_summary: dict[str, str] = {}
        for c_i, var in enumerate(variants, start=3):
            if var == "Full":
                val = "Baseline (Ref)"
            else:
                p, m, e = total_counts[var]
                val = f"{p}/{m}/{e}"
                total_summary[var] = val
            cell = ws.cell(row=row_cur, column=c_i, value=val)
            cell.font = f_tot
            cell.fill = fill_tot
            cell.alignment = align_c
            cell.border = Border(top=thin, bottom=thick)
        ws.row_dimensions[row_cur].height = 22

        ws.merge_cells(start_row=row_cur + 2, start_column=1, end_row=row_cur + 2, end_column=n_cols)
        note = ws.cell(
            row=row_cur + 2,
            column=1,
            value=f"Note (PlatEMO / IEEE TEVC convention): '+' = ablation variant significantly better ({PROPOSED_ALGORITHM_NAME} worse), '-' = ablation variant significantly worse ({PROPOSED_ALGORITHM_NAME} better), '=' = no significant difference (two-sided paired Wilcoxon signed-rank test, α=0.05). Bold+shaded = best mean.",
        )
        note.font = f_note
        note.alignment = align_l
        ws.column_dimensions["A"].width = 8
        ws.column_dimensions["B"].width = 11
        for c_i in range(3, n_cols + 1):
            ws.column_dimensions[get_column_letter(c_i)].width = 24
        return total_summary

    hv_totals = build_sheet("HV_Table", "hv", True, "Table I. Ablation Study on HV (↑, mean ± std, PlatEMO +/-/=)")
    igd_totals = build_sheet("IGD_Plus_Table", "igd_plus", False, "Table II. Ablation Study on IGD+ (↓, mean ± std, PlatEMO +/-/=)")

    ws_w = wb.create_sheet(title="Wilcoxon_Summary")
    ws_w.cell(row=1, column=1, value=f"Table III. Overall Wilcoxon Signed-Rank Summary (PlatEMO +/-/= vs {PROPOSED_ALGORITHM_NAME})").font = f_sec
    ws_w.merge_cells("A1:D1")
    for idx, h in enumerate(["Variant", "HV (+/-/=)", "IGD+ (+/-/=)", "Runs/Setting"], start=1):
        c = ws_w.cell(row=2, column=idx, value=h)
        c.font = f_header
        c.fill = fill_header
        c.alignment = align_c
        c.border = Border(top=thick, bottom=thin)
    for r_i, var in enumerate(baselines, start=3):
        grp_cols = ["n_var", "problem"] if "n_var" in frame.columns else ["problem"]
        n_runs = int(frame[frame["variant"] == var].groupby(grp_cols).size().median()) if not frame[frame["variant"] == var].empty else 0
        for c_i, val in enumerate([var, hv_totals.get(var, "—"), igd_totals.get(var, "—"), n_runs], start=1):
            c = ws_w.cell(row=r_i, column=c_i, value=val)
            c.font = f_body
            c.alignment = align_c
            c.border = Border(bottom=thick if r_i == 2 + len(baselines) else light)
    ws_w.merge_cells(start_row=4 + len(baselines), start_column=1, end_row=4 + len(baselines), end_column=4)
    ws_w.cell(
        row=4 + len(baselines),
        column=1,
        value=f"PlatEMO convention: '+' = variant better ({PROPOSED_ALGORITHM_NAME} worse), '-' = {PROPOSED_ALGORITHM_NAME} better, '=' = tie (α=0.05).",
    ).font = f_note
    for col, width in zip("ABCD", (20, 16, 16, 14)):
        ws_w.column_dimensions[col].width = width

    xlsx_path = output_dir / filename
    wb.save(xlsx_path)
    return xlsx_path
