from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import pandas as pd
import numpy as np
import torch

from multiagent_saea.experiments.protocol import (
    AblationConfig,
    BudgetPlan,
    _format_mean_std,
    CORE_ABLATION_VARIANTS,
    CORE_INNOVATIONS,
    VARIANTS,
    variant_spec,
    parse_dimension_list,
)
from multiagent_saea.experiments.metrics import (
    _normalized_hv,
    _select_result_set,
)
from multiagent_saea.experiments.reporting import (
    _append_wilcoxon_total_row,
    _write_numeric_summary,
    _wilcoxon_aggregate,
    wilcoxon_relation,
)
from multiagent_saea.experiments.runner import _checkpoint_key


class AblationTests(unittest.TestCase):
    def test_ablation_variants_isolate_three_core_innovations(self) -> None:
        self.assertEqual(
            VARIANTS,
            ("NSGA-II", "SAEA-Base", "w/o-Coordinator", "w/o-Innovation", "w/o-Memory", "Full"),
        )
        self.assertFalse(variant_spec("w/o-Coordinator").adaptive_coordination)
        self.assertFalse(variant_spec("w/o-Innovation").allow_formula_innovation)
        self.assertFalse(variant_spec("w/o-Memory").use_prior_rag)
        self.assertFalse(variant_spec("w/o-Memory").use_online_rag)
        self.assertTrue(variant_spec("Full").use_online_rag)
        self.assertEqual(len(CORE_INNOVATIONS), 3)
        self.assertEqual(
            CORE_ABLATION_VARIANTS,
            ("w/o-Coordinator", "w/o-Innovation", "w/o-Memory"),
        )

    def test_budget_plan_uses_100_initial_evaluations_up_to_dimension_100(self) -> None:
        plan = BudgetPlan.for_dimension(n_var=100, total_evaluations=600, iterations=20)

        self.assertEqual(plan.initial_evaluations, 100)
        self.assertEqual(plan.exact_batch_size, 25)
        self.assertEqual(plan.total_evaluations, 600)

    def test_budget_plan_uses_200_initial_evaluations_above_dimension_100(self) -> None:
        plan = BudgetPlan.for_dimension(n_var=101, total_evaluations=600, iterations=20)

        self.assertEqual(plan.initial_evaluations, 200)
        self.assertEqual(plan.exact_batch_size, 20)

    def test_budget_plan_rejects_non_divisible_remaining_budget(self) -> None:
        with self.assertRaises(ValueError):
            BudgetPlan.for_dimension(n_var=100, total_evaluations=601, iterations=20)

    def test_wilcoxon_relation_returns_plus_minus_or_equal(self) -> None:
        proposed = [2.0] * 15
        baseline = [1.0] * 15
        self.assertEqual(wilcoxon_relation(proposed, baseline, higher_is_better=True), "+")
        self.assertEqual(wilcoxon_relation(baseline, proposed, higher_is_better=True), "-")
        self.assertEqual(wilcoxon_relation(baseline, baseline, higher_is_better=True), "=")

    def test_default_ablation_config_matches_requested_protocol(self) -> None:
        config = AblationConfig()

        self.assertEqual(config.total_evaluations, 600)
        self.assertEqual(config.iterations, 20)
        self.assertEqual(config.population_size, 50)
        self.assertEqual(config.independent_runs, 25)
        self.assertEqual(config.number_of_results, 25)
        self.assertEqual(config.backend_mode, "rule")
        self.assertEqual(config.llm_failure_mode, "raise")

    def test_wilcoxon_table_has_bottom_total_row(self) -> None:
        columns = ["variant", "DTLZ1", "DTLZ2", "+/-/="]
        table = pd.DataFrame(
            [
                {"variant": "A", "DTLZ1": "+", "DTLZ2": "=", "+/-/=": "1/0/1"},
                {"variant": "B", "DTLZ1": "-", "DTLZ2": "+", "+/-/=": "1/1/0"},
            ],
            columns=columns,
        )

        with_total = _append_wilcoxon_total_row(table, ["DTLZ1", "DTLZ2"])

        self.assertEqual(with_total.iloc[-1]["variant"], "总计 (+/-/=)")
        self.assertEqual(with_total.iloc[-1]["DTLZ1"], "1/1/0")
        self.assertEqual(with_total.iloc[-1]["DTLZ2"], "1/0/1")
        self.assertEqual(with_total.iloc[-1]["+/-/="], "2/1/1")

    def test_dimension_list_parser_keeps_requested_order(self) -> None:
        self.assertEqual(parse_dimension_list("10,30,50"), [10, 30, 50])

    def test_numeric_result_formatter_contains_mean_and_std(self) -> None:
        self.assertEqual(_format_mean_std(12.5, 0.25), "12.5 ± 0.25")

    def test_numeric_summary_writes_from_a_complete_result_frame(self) -> None:
        rows = [
            {
                "problem": problem,
                "variant": variant,
                "n_var": 30,
                "seed": 0,
                "number_of_results": 15,
                "hv": 0.5,
                "igd_plus": 0.2,
            }
            for seed in (0, 1)
            for problem in ("DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "DTLZ5", "DTLZ6", "DTLZ7")
            for variant in VARIANTS
        ]
        with tempfile.TemporaryDirectory() as directory:
            _write_numeric_summary(pd.DataFrame(rows), Path(directory))
            self.assertTrue((Path(directory) / "numeric_summary.md").exists())

    def test_numeric_summary_supports_a_problem_subset(self) -> None:
        rows = []
        for variant in ("NSGA-II", "Full"):
            rows.append(
                {
                    "n_var": 10,
                    "problem": "DTLZ5",
                    "variant": variant,
                    "seed": 0,
                    "hv": 0.5,
                    "igd_plus": 0.5,
                    "true_evaluations": 600,
                    "number_of_results": 25,
                }
            )
        with tempfile.TemporaryDirectory() as directory:
            _write_numeric_summary(pd.DataFrame(rows), Path(directory))
            text = (Path(directory) / "numeric_summary.md").read_text(encoding="utf-8")
            self.assertIn("DTLZ5", text)
            self.assertNotIn("DTLZ1", text)

    def test_result_count_is_a_limit_on_real_evaluated_solutions(self) -> None:
        values = torch.arange(50, dtype=torch.float32).unsqueeze(1)
        fitness = values.repeat(1, 3)
        selected = _select_result_set(values, fitness, number_of_results=15)
        torch.testing.assert_close(selected, fitness[:15])

    def test_split_front_preserves_both_ends_independent_of_input_order(self) -> None:
        x = torch.linspace(0.0, 1.0, 50).unsqueeze(1)
        fit = torch.cat((x, 1 - x, torch.ones_like(x)), dim=1)
        result = _select_result_set(x, fit, 25)
        shuffled = _select_result_set(x.flip(0), fit.flip(0), 25)
        torch.testing.assert_close(result, shuffled)
        self.assertEqual(result.unique(dim=0).shape[0], 25)
        self.assertEqual(float(result[:, 0].amin()), 0.0)
        self.assertEqual(float(result[:, 0].amax()), 1.0)

    def test_hypervolume_ignores_points_outside_the_reference_box(self) -> None:
        reference = np.ones(3)
        observations = np.array([[0.5, 0.5, 0.5], [0.1, 0.1, 2.0]])
        self.assertAlmostEqual(_normalized_hv(observations, reference), 0.125)
        self.assertEqual(_normalized_hv(observations[1:], reference), 0.0)

    def test_wilcoxon_aggregate_covers_all_problem_dimension_pairs(self) -> None:
        rows = []
        for seed in range(25):
            for n_var in (30, 50):
                for problem in ("DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "DTLZ5", "DTLZ6", "DTLZ7"):
                    for variant in VARIANTS:
                        rows.append(
                            {
                                "seed": seed,
                                "n_var": n_var,
                                "problem": problem,
                                "variant": variant,
                                "hv": 1.0,
                            }
                        )
        aggregate = _wilcoxon_aggregate(pd.DataFrame(rows), "hv", higher_is_better=True)
        self.assertEqual(set(aggregate["+/-/="]), {"0/0/14"})

    def test_checkpoint_key_identifies_a_completed_run(self) -> None:
        record = {"n_var": 30, "problem": "DTLZ2", "variant": "Full", "seed": 4}
        self.assertEqual(_checkpoint_key(record), (30, "DTLZ2", "Full", 4))

    def test_ablation_wilcoxon_uses_platemo_sign_convention(self) -> None:
        import openpyxl
        from multiagent_saea.experiments.reporting import _wilcoxon_matrix, export_ablation_excel

        rows = []
        for seed in range(15):
            # Full 在 DTLZ1 上 HV 显著更优（应标记 '-'）；在 DTLZ2 上显著更差（应标记 '+'）
            rows.append({"seed": seed, "n_var": 10, "problem": "DTLZ1", "variant": "Full", "hv": 0.90 + 1e-3 * seed, "igd_plus": 0.10})
            rows.append({"seed": seed, "n_var": 10, "problem": "DTLZ1", "variant": "w/o-Innovation", "hv": 0.50 + 1e-3 * seed, "igd_plus": 0.50})
            rows.append({"seed": seed, "n_var": 10, "problem": "DTLZ2", "variant": "Full", "hv": 0.40 + 1e-3 * seed, "igd_plus": 0.60})
            rows.append({"seed": seed, "n_var": 10, "problem": "DTLZ2", "variant": "w/o-Innovation", "hv": 0.85 + 1e-3 * seed, "igd_plus": 0.20})
        df = pd.DataFrame(rows)

        hv_mat = _wilcoxon_matrix(df, "hv", higher_is_better=True)
        self.assertEqual(hv_mat.loc[0, "DTLZ1"], "-")
        self.assertEqual(hv_mat.loc[0, "DTLZ2"], "+")
        self.assertEqual(hv_mat.loc[0, "+/-/="], "1/1/0")

        hv_agg = _wilcoxon_aggregate(df, "hv", higher_is_better=True)
        self.assertEqual(hv_agg.loc[0, "+/-/="], "1/1/0")

        with tempfile.TemporaryDirectory() as tmp:
            xlsx = export_ablation_excel(df, Path(tmp))
            self.assertTrue(xlsx.exists())
            wb = openpyxl.load_workbook(xlsx, data_only=True)
            self.assertEqual(wb.sheetnames, ["HV_Table", "IGD_Plus_Table", "Wilcoxon_Summary"])
            ws_hv = wb["HV_Table"]
            self.assertIn("(-)", str(ws_hv.cell(3, 3).value))
            self.assertIn("(+)", str(ws_hv.cell(4, 3).value))


