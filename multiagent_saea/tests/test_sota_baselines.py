"""5 个近三年 SOTA 代理辅助多目标算法及对比实验流水线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openpyxl
import pandas as pd
import torch
from evox.problems.numerical import DTLZ2

from multiagent_saea.baselines import SOTA_ALGORITHMS, create_sota_algorithm
from multiagent_saea.baselines.common import (
    CubicRBF,
    DaceKrigingGP,
    compute_sde,
    das_dennis_vectors,
    idw_uncertainty,
)
from multiagent_saea.baselines.dirhv_ego import (
    compute_mTche_boxes,
    dirhv_ei_closed_form,
    submodular_batch_select,
)
from multiagent_saea.baselines.em_saea import compute_cv_ensemble_weights
from multiagent_saea.baselines.llm_saea import INFILL_POOL, SURROGATE_POOL, default_decision_points
from multiagent_saea.baselines.rvmm import adaptive_reference_vectors, compute_aucb
from multiagent_saea.baselines.samoea_tl2m import compute_ari
from multiagent_saea.experiments.metrics import _metrics
from multiagent_saea.experiments.sota_comparison import (
    SOTAComparisonConfig,
    export_sota_reports,
    run_one_sota,
)


class _MockLLMBackend:
    """模拟 OpenAICompatibleBackend.chat_json 供 LLM-SAEA 双专家等预算验证。"""

    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[str] = []

    def usage_snapshot(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.calls * 100,
            "completion_tokens": self.calls * 30,
            "failures": 0,
        }

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs) -> dict:
        self.calls += 1
        self.prompts.append(system_prompt)
        if "LLM-SE" in system_prompt:
            return {
                "surrogate_scores": {k: 0.5 + 0.1 * i for i, k in enumerate(SURROGATE_POOL)},
                "infill_scores": {k: 0.4 + 0.12 * i for i, k in enumerate(INFILL_POOL)},
            }
        return {"surrogate": "ensemble", "infill": "ei", "beta": 1.25}


class TestSOTABaselines(unittest.TestCase):
    def test_dace_kriging_interpolation_and_positive_std(self) -> None:
        rng = np.random.default_rng(7)
        d = 4
        lb, ub = np.zeros(d), np.ones(d)
        X = rng.random((25, d))
        Y = np.column_stack([np.sum(X**2, axis=1), np.sum((X - 0.5) ** 2, axis=1)])
        for kernel in ("matern52", "gaussian"):
            gp = DaceKrigingGP(kernel=kernel).fit(X, Y, lb, ub)
            mu_tr, sd_tr = gp.predict(X)
            self.assertLess(float(np.max(np.abs(mu_tr - Y))), 0.12)
            self.assertTrue(np.all(sd_tr >= 0.0))
            X_new = rng.random((5, d))
            _, sd_new = gp.predict(X_new)
            self.assertTrue(np.all(sd_new >= 0.0))
            self.assertGreater(float(np.mean(sd_new)), float(np.mean(sd_tr)))

    def test_dirhv_ei_closed_form_matches_monte_carlo(self) -> None:
        rng = np.random.default_rng(42)
        mu = np.array([[0.3, 0.4, 0.5, 0.45]])
        sigma = np.array([[0.15, 0.12, 0.10, 0.18]])
        xi = np.array([[0.55, 0.52, 0.60, 0.58]])

        exact = float(dirhv_ei_closed_form(mu, sigma, xi)[0])
        samples = rng.normal(loc=mu, scale=sigma, size=(200000, 4))
        mc = float(np.mean(np.prod(np.maximum(xi - samples, 0.0), axis=1)))
        self.assertGreater(exact, 0.0)
        self.assertAlmostEqual(exact, mc, delta=max(1e-5, 0.05 * mc))

        # 单调性：xi 越大，DirHV-EI 越大
        exact_larger = float(dirhv_ei_closed_form(mu, sigma, xi + 0.1)[0])
        self.assertGreater(exact_larger, exact)

    def test_dirhv_boxes_and_submodular_selection(self) -> None:
        refs = das_dennis_vectors(4, 20)
        Y_nd = np.array([[0.1, 0.8, 0.5, 0.4], [0.6, 0.2, 0.3, 0.7], [0.4, 0.4, 0.7, 0.2]])
        xi = compute_mTche_boxes(Y_nd, refs)
        self.assertEqual(xi.shape, refs.shape)
        self.assertTrue(np.all(np.isfinite(xi)))
        self.assertTrue(np.all(xi <= 1.10 + 1e-12))

        rng = np.random.default_rng(1)
        ei_mat = rng.random((15, refs.shape[0]))
        cands = rng.random((15, 6))
        picked = submodular_batch_select(ei_mat, cands, q=5)
        self.assertEqual(picked.shape[0], 5)
        self.assertEqual(len(set(picked.tolist())), 5)

    def test_rvmm_dual_vectors_and_aucb(self) -> None:
        base = das_dennis_vectors(4, 20)
        Y = np.array([[0.0, 10.0, 1.0, 2.0], [1.0, 0.0, 0.5, 4.0], [0.5, 5.0, 0.0, 3.0]])
        v_adapt = adaptive_reference_vectors(base, Y)
        self.assertEqual(v_adapt.shape, base.shape)
        self.assertTrue(np.allclose(np.linalg.norm(v_adapt, axis=1), 1.0, atol=1e-6))
        mu = np.array([[1.0, 2.0], [0.5, 3.0]])
        sd = np.array([[0.2, 0.4], [0.1, 0.2]])
        aucb, beta = compute_aucb(mu, sd, progress=0.2)
        self.assertGreater(beta, 0.0)
        self.assertTrue(np.all(aucb < mu))

    def test_em_saea_cv_weights_normalized(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.random((30, 5))
        Y = np.column_stack([np.sum(X, axis=1), np.sum(X**2, axis=1)])
        w, rmse = compute_cv_ensemble_weights(X, Y, np.zeros(5), np.ones(5), n_folds=3, rng=rng)
        self.assertEqual(w.shape, (2, 4))
        self.assertTrue(np.allclose(np.sum(w, axis=1), 1.0, atol=1e-6))
        self.assertTrue(np.all(rmse >= 0.0))

    def test_samoea_sde_idw_and_ari(self) -> None:
        Y = np.array([[0.1, 0.1], [0.9, 0.9], [0.1, 0.9]])
        sde = compute_sde(Y)
        # 支配其他解的 [0.1, 0.1] 必须具有最大 SDE
        self.assertGreater(sde[0], sde[1])
        self.assertGreater(sde[0], sde[2])

        X_tr = np.zeros((3, 4))
        X_cand = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        idw = idw_uncertainty(X_cand, X_tr, np.zeros(4), np.ones(4))
        self.assertGreater(idw[1], idw[0])

        arch = np.array([[1.0, 1.0], [2.0, 2.0]])
        pred_good = np.array([[0.2, 0.2], [3.0, 3.0]])
        true_y = np.array([[0.3, 0.3], [3.1, 3.1]])
        pred_bad = np.array([[3.0, 3.0], [0.2, 0.2]])
        self.assertGreater(compute_ari(pred_good, true_y, arch), compute_ari(pred_bad, true_y, arch))

    def test_llm_saea_exact_12_calls_with_mock_backend(self) -> None:
        self.assertEqual(len(default_decision_points(100, 600, n_slots=6)), 6)
        mock = _MockLLMBackend()
        prob = DTLZ2(d=10, m=4)
        alg = create_sota_algorithm(
            "LLM-SAEA",
            pop_size=30,
            lb=torch.zeros(10),
            ub=torch.ones(10),
            n_objs=4,
            initial_evaluations=40,
            max_true_evaluations=100,
            infill_size=5,
            w_max=4,
            seed=0,
            backend_mode="llm",
            llm_backend=mock,
            n_decision_slots=6,
        )
        alg.run(prob)
        self.assertEqual(mock.calls, 12)
        self.assertEqual(alg.extra_stats["decision_slots_triggered"], 6)
        self.assertEqual(alg.extra_stats["final_surrogate"], "ensemble")
        self.assertEqual(alg.extra_stats["final_infill"], "ei")
        self.assertEqual(int(alg.true_eval_count.item()), 100)

    def test_all_5_algorithms_exact_budget_and_finite_metrics(self) -> None:
        prob = DTLZ2(d=10, m=4)
        for name in SOTA_ALGORITHMS:
            kwargs = {"backend_mode": "rule"} if name == "LLM-SAEA" else {}
            alg = create_sota_algorithm(
                name,
                pop_size=30,
                lb=torch.zeros(10),
                ub=torch.ones(10),
                n_objs=4,
                initial_evaluations=40,
                max_true_evaluations=60,
                infill_size=5,
                w_max=4,
                seed=1,
                device="cpu",
                **kwargs,
            )
            alg.run(prob)
            m = _metrics(prob, alg, number_of_results=25)
            self.assertEqual(int(m["true_evaluations"]), 60, msg=name)
            self.assertEqual(int(m["number_of_results"]), 25, msg=name)
            self.assertTrue(np.isfinite(m["hv"]), msg=name)
            self.assertTrue(np.isfinite(m["igd_plus"]), msg=name)

    def test_export_excel_platemo_wilcoxon_sign_convention(self) -> None:
        # 构造 HV：Full=0.5，RVMM=0.8（应标 +），DirHV-EGO=0.2（应标 -），EM-SAEA=0.5（应标 =）
        rows = []
        for seed in range(10):
            base_vals = {
                "RVMM": 0.80 + 0.001 * seed,
                "DirHV-EGO": 0.20 + 0.001 * seed,
                "EM-SAEA": 0.50 + (0.01 if seed % 2 == 0 else -0.01),
                "Full": 0.50 + 0.001 * seed,
            }
            for alg, hv in base_vals.items():
                rows.append(
                    {
                        "n_var": 10,
                        "n_objs": 4,
                        "problem": "DTLZ2",
                        "variant": alg,
                        "seed": seed,
                        "hv": hv,
                        "igd_plus": 1.0 - hv,
                        "true_evaluations": 600.0,
                        "number_of_results": 25.0,
                        "infill_size": 5 if alg != "Full" else 25,
                        "backend_mode": "llm" if alg == "Full" else "surrogate",
                        "llm_calls": 12 if alg == "Full" else 0,
                        "llm_prompt_tokens": 0,
                        "llm_completion_tokens": 0,
                        "llm_failures": 0,
                        "runtime_sec": 1.2,
                        "extra_stats": "{}",
                    }
                )
        df = pd.DataFrame(rows)
        cfg = SOTAComparisonConfig(
            dimensions=(10,),
            problems=("DTLZ2",),
            algorithms=("RVMM", "DirHV-EGO", "EM-SAEA"),
            independent_runs=10,
            llm_backend_mode="rule",
        )
        with tempfile.TemporaryDirectory() as tmp:
            xlsx = export_sota_reports(df, cfg, Path(tmp))
            self.assertTrue(xlsx.exists())
            wb = openpyxl.load_workbook(xlsx)
            self.assertEqual(
                wb.sheetnames,
                ["HV_Table", "IGD_Plus_Table", "Wilcoxon_Summary", "Budget_Runtime_Audit"],
            )
            ws = wb["HV_Table"]
            # 行 3: 10D, DTLZ2, RVMM (+), DirHV-EGO (-), EM-SAEA (=), Full
            self.assertTrue(str(ws.cell(3, 3).value).endswith("(+)"))
            self.assertTrue(str(ws.cell(3, 4).value).endswith("(-)"))
            self.assertTrue(str(ws.cell(3, 5).value).endswith("(=)"))

    def test_run_one_sota_integration(self) -> None:
        cfg = SOTAComparisonConfig(
            dimensions=(10,),
            problems=("DTLZ2",),
            algorithms=("SAMOEA-TL2M",),
            independent_runs=1,
            initial_evaluations=40,
            total_evaluations=55,
            population_size=24,
            number_of_results=25,
            infill_size=5,
            w_max=3,
            llm_backend_mode="rule",
        )
        rec = run_one_sota("SAMOEA-TL2M", "DTLZ2", 10, 0, cfg)
        self.assertEqual(rec["true_evaluations"], 55.0)
        stats = json.loads(rec["extra_stats"])
        self.assertGreaterEqual(stats["level1_steps"] + stats["level2_steps"], 1)
        self.assertIn("40", rec["hv_history"])
        self.assertIn("55", rec["hv_history"])
        self.assertIn("40", rec["igd_plus_history"])
        self.assertIn("55", rec["igd_plus_history"])

    def test_full_in_sota_suite_and_origin_convergence_export(self) -> None:
        from multiagent_saea.experiments.sota_comparison import export_dtlz_origin_convergence

        cfg = SOTAComparisonConfig(
            dimensions=(10,),
            problems=("DTLZ2",),
            algorithms=("SAMOEA-TL2M", "Full"),
            independent_runs=1,
            initial_evaluations=40,
            total_evaluations=65,
            population_size=26,
            number_of_results=25,
            infill_size=5,
            w_max=3,
            llm_backend_mode="rule",
        )
        rec_sota = run_one_sota("SAMOEA-TL2M", "DTLZ2", 10, 0, cfg)
        rec_full = run_one_sota("Full", "DTLZ2", 10, 0, cfg)
        self.assertEqual(rec_full["true_evaluations"], 65.0)
        self.assertIn("40", rec_full["hv_history"])
        self.assertIn("65", rec_full["hv_history"])
        with tempfile.TemporaryDirectory() as tmp:
            out = export_dtlz_origin_convergence([rec_sota, rec_full], Path(tmp))
            self.assertIsNotNone(out)
            hv_xlsx, igd_xlsx, csv_dir = out
            self.assertTrue(hv_xlsx.exists() and igd_xlsx.exists())
            wb = openpyxl.load_workbook(hv_xlsx)
            self.assertIn("10D_DTLZ2", wb.sheetnames)
            self.assertIn("Color_Palette", wb.sheetnames)
            ws = wb["10D_DTLZ2"]
            headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
            self.assertIn("MAESTRO-MO_Mean", headers)
            self.assertIn("MAESTRO-MO_SD", headers)
            self.assertTrue((csv_dir / "10D_DTLZ2_hv.csv").exists())
            self.assertTrue((csv_dir / "10D_DTLZ2_igd_plus.csv").exists())


if __name__ == "__main__":
    unittest.main()
