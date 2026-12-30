"""水下机器人（AUV）工程优化问题、运行器与顶刊配图/GIF 单元测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import openpyxl
from PIL import Image
import torch

from multiagent_saea.baselines import create_sota_algorithm
from multiagent_saea.experiments.engineering_benchmark import (
    ENGINEERING_ALGORITHMS,
    EngineeringConfig,
    export_engineering_reports,
    run_one_engineering,
)
from multiagent_saea.optimization.lhs import generate_lhs_samples
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.problems import (
    AUVHullMDOProblem,
    AUVPath3DProblem,
    engineering_reference_point,
)


class TestAUVEngineeringProblems(unittest.TestCase):
    def test_auv_path3d_physics_monotonicity_and_decode(self) -> None:
        prob = AUVPath3DProblem()
        # 直线巡航基线（y 从 0->1, z 偏浅避海山）
        base = np.zeros(prob.d, dtype=np.float64)
        base[0::3] = np.linspace(0.05, 0.95, prob.n_waypoints)  # y
        base[1::3] = 0.22                                       # z (~52m)
        base[2::3] = 0.10                                       # v 慢速 (~1.2 m/s)

        fast = base.copy()
        fast[2::3] = 0.95                                       # v 高速 (~2.9 m/s)

        zigzag = base.copy()
        zigzag[0::3] = np.array([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9])

        # 刻意贴近第 2 号暗礁障碍中心 (470, 520, 88)
        collide = base.copy()
        collide[0::3] = 0.52
        collide[1::3] = 0.43

        X = torch.tensor(np.vstack([base, fast, zigzag, collide]), dtype=torch.float64)
        F = prob.evaluate(X)
        self.assertEqual(tuple(F.shape), (4, 4))
        self.assertEqual(F.dtype, torch.float64)
        self.assertTrue(bool(torch.isfinite(F).all()))

        f_base, f_fast, f_zig, f_col = F.numpy()
        # 提速：航行时间减少，但三次方推进能耗显著增加
        self.assertLess(f_fast[1], f_base[1])
        self.assertGreater(f_fast[0], f_base[0])
        # 之字弯曲：平滑度代价显著增加
        self.assertGreater(f_zig[3], f_base[3])
        # 侵入暗礁：安全风险显著高于安全路径
        self.assertGreater(f_col[2], f_base[2])

        det = prob.decode_trajectory(base)
        self.assertEqual(det["pts"].shape, (prob.n_samples, 3))
        self.assertTrue(np.isfinite(det["energy_mj"]))

    def test_auv_hull_mdo_myring_geometry_and_physics(self) -> None:
        prob = AUVHullMDOProblem()
        # 中等基准设计
        base = np.array([0.5, 0.5, 0.5, 0.5, 0.45, 0.45, 0.65, 0.30, 0.55, 0.50], dtype=np.float64)
        fast = base.copy()
        fast[7] = 0.95  # 提速 V

        fat = base.copy()
        fat[1] = 0.90   # 增大中体长度 b
        fat[3] = 0.90   # 增大壳体直径 d

        thin = base.copy()
        thin[6] = 0.0   # 极薄耐压壳 t_s = 8mm

        X = torch.tensor(np.vstack([base, fast, fat, thin]), dtype=torch.float32)
        F = prob.evaluate(X)
        self.assertEqual(tuple(F.shape), (4, 4))
        self.assertEqual(F.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(F).all()))

        d_base = prob.decode_design(base)
        d_fast = prob.decode_design(fast)
        d_fat = prob.decode_design(fat)
        d_thin = prob.decode_design(thin)

        # Myring 轮廓非负且满足首端为 0
        self.assertTrue(np.all(d_base["r_grid"] >= 0.0))
        self.assertAlmostEqual(float(d_base["r_grid"][0]), 0.0, places=5)
        # 提速阻力增加
        self.assertGreater(d_fast["drag_n"], d_base["drag_n"])
        # 大直径/长中体容积显著增加且阻力增加
        self.assertGreater(d_fat["payload_vol_m3"], d_base["payload_vol_m3"])
        self.assertGreater(d_fat["drag_n"], d_base["drag_n"])
        # 薄壁屈曲安全系数下降
        self.assertLess(d_thin["sf_buckling"], d_base["sf_buckling"])

    def test_engineering_reference_points_are_finite_positive(self) -> None:
        for name in ("AUV-Path3D", "AUV-HullMDO"):
            ref = engineering_reference_point(name)
            self.assertEqual(ref.shape, (4,))
            self.assertTrue(np.all(np.isfinite(ref)))
            self.assertTrue(np.all(ref > 0.0))

    def test_shared_lhs_initial_100_points_identical_across_full_and_sota(self) -> None:
        seed = 7
        prob = AUVHullMDOProblem()
        lhs = generate_lhs_samples(100, prob.d, prob.lb, prob.ub, seed=seed)
        self.assertEqual(lhs.shape, (100, prob.d))
        # 验证严格 1D 分层：每一维的 100 个点恰好落在 100 个等宽区间 [k/100, (k+1)/100) 中
        for col in range(prob.d):
            bins = np.floor(lhs[:, col] * 100.0).astype(int)
            self.assertEqual(set(bins.tolist()), set(range(100)), msg=f"column {col} violates LHS stratification")

        # 验证 Full (BudgetedNSGA3) 与 SOTA (RVMM / DirHV-EGO / SAMOEA-TL2M) 初始 100 点逐元素完全一致
        full_alg = BudgetedNSGA3(
            pop_size=50,
            n_objs=prob.m,
            lb=prob.lb,
            ub=prob.ub,
            offspring_pool_size=100,
            exact_batch_size=25,
            initial_evaluation_size=100,
            max_true_evaluations=100,
            initial_sampling="lhs",
            initial_seed=seed,
            device=torch.device("cpu"),
        )
        self.assertIsNotNone(full_alg._initial_lhs_population)
        full_init = full_alg._initial_lhs_population.detach().cpu().double().numpy()
        self.assertLess(float(np.max(np.abs(full_init - lhs))), 1e-6)

        for sota_name in ("RVMM", "DirHV-EGO", "SAMOEA-TL2M"):
            sota = create_sota_algorithm(
                sota_name,
                pop_size=50,
                lb=prob.lb,
                ub=prob.ub,
                n_objs=prob.m,
                initial_evaluations=100,
                max_true_evaluations=100,
                infill_size=5,
                seed=seed,
            )
            sota.run(prob)
            self.assertLess(float(np.max(np.abs(sota.archive_x - lhs))), 1e-6, msg=sota_name)

        # 端到端验证工程运行器下 FE=100 时所有算法初始 HV 完全重合
        cfg = EngineeringConfig(
            problems=("AUV-HullMDO",),
            algorithms=("Full", "RVMM", "SAMOEA-TL2M"),
            independent_runs=1,
            total_evaluations=125,
            initial_evaluations=100,
            population_size=50,
            number_of_results=25,
            infill_size=5,
            w_max=3,
            iterations=1,
            dispatch_interval=25,
            llm_refresh_period=1,
            llm_backend_mode="rule",
            parallel_workers=1,
        )
        r_full = run_one_engineering("Full", "AUV-HullMDO", seed, cfg)
        r_rvmm = run_one_engineering("RVMM", "AUV-HullMDO", seed, cfg)
        r_tl2m = run_one_engineering("SAMOEA-TL2M", "AUV-HullMDO", seed, cfg)
        self.assertAlmostEqual(r_full["hv_history"]["100"], r_rvmm["hv_history"]["100"], places=5)
        self.assertAlmostEqual(r_full["hv_history"]["100"], r_tl2m["hv_history"]["100"], places=5)

    def test_full_and_sota_end_to_end_export_and_gif(self) -> None:
        cfg = EngineeringConfig(
            problems=("AUV-Path3D", "AUV-HullMDO"),
            algorithms=("Full", "SAMOEA-TL2M", "LLM-SAEA"),
            independent_runs=1,
            total_evaluations=140,
            initial_evaluations=100,
            population_size=30,
            number_of_results=25,
            infill_size=5,
            w_max=4,
            iterations=4,
            dispatch_interval=20,
            llm_refresh_period=2,
            llm_backend_mode="rule",
            parallel_workers=1,
        )
        records = []
        for prob_name in cfg.problems:
            for alg_name in ("Full", "SAMOEA-TL2M", "LLM-SAEA"):
                rec = run_one_engineering(alg_name, prob_name, 0, cfg)
                self.assertEqual(int(rec["true_evaluations"]), 140, msg=f"{prob_name}-{alg_name}")
                self.assertEqual(int(rec["number_of_results"]), 25, msg=f"{prob_name}-{alg_name}")
                self.assertTrue(np.isfinite(rec["hv"]))
                records.append(rec)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            xlsx, figs = export_engineering_reports(records, cfg, out_dir, include_gif=True)
            self.assertTrue(xlsx.exists())
            wb = openpyxl.load_workbook(xlsx)
            self.assertEqual(
                wb.sheetnames,
                ["HV_Table", "IGD_Plus_Table", "Physical_Best_Table", "Budget_Runtime_Audit"],
            )
            names = {p.name for p in figs}
            expected = {
                "fig1_auv_path3d_overview.png",
                "fig2_auv_path3d_animation.gif",
                "fig3_auv_hullmdo_design.png",
                "fig4_runtime_comparison.png",
                "fig5_convergence_hv.png",
                "fig6_metrics_boxplot.png",
            }
            self.assertEqual(names, expected)
            gif_path = out_dir / "figures" / "fig2_auv_path3d_animation.gif"
            with Image.open(gif_path) as im:
                self.assertGreaterEqual(getattr(im, "n_frames", 1), 30)


if __name__ == "__main__":
    unittest.main()
