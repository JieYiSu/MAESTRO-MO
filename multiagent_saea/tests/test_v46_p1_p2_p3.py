"""v46 三大增强模块（P1 不连续前沿感知 + P2 局部代理与分区域记忆 + P3 自适应微批与 Token 优化）单元测试。"""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch

from multiagent_saea.agents.backend import AgentRequest, OpenAICompatibleBackend
from multiagent_saea.agents.prompts import build_system_prompt, build_user_prompt
from multiagent_saea.experiments.runner import run_one
from multiagent_saea.optimization.episodic_memory import EpisodicLandscapeMemory
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.optimization.reference import (
    _adapt_reference_manifold,
    _das_dennis_reference_vectors,
    detect_front_components,
)
from multiagent_saea.optimization.surrogate import KernelSurrogate
from multiagent_saea.runtime.types import ReliabilitySnapshot
from run_ablation import build_ablation_config


class TestV46P1P2P3(unittest.TestCase):
    def test_p1_mst_detects_disconnected_islands_and_relocates_dead_rays(self) -> None:
        torch.manual_seed(0)
        # 构造 4 个明显分离的 Pareto 岛屿
        centers = torch.tensor(
            [
                [0.05, 0.05, 0.05, 0.90],
                [0.05, 0.85, 0.05, 0.10],
                [0.85, 0.05, 0.05, 0.10],
                [0.85, 0.85, 0.85, 0.05],
            ],
            dtype=torch.float32,
        )
        islands = torch.cat([c + 0.015 * torch.randn(6, 4) for c in centers], dim=0).clamp(0.0, 1.0)
        labels, disc, n_comp = detect_front_components(islands)
        self.assertGreaterEqual(n_comp, 3)
        self.assertGreaterEqual(disc, 0.25)
        self.assertEqual(labels.shape[0], islands.shape[0])

        # 验证不连续满维前沿确实触发“空海死射线”迁移
        base_ref = _das_dennis_reference_vectors(4, 50, torch.device("cpu"), torch.float32)
        adapted = _adapt_reference_manifold(base_ref, islands, reference_bias=0.70, selection_strategy="active_manifold")
        diff_norm = float((adapted - base_ref).abs().sum().item())
        self.assertGreater(diff_norm, 0.05)

        # 验证连续单簇前沿不误报多岛屿
        t = torch.linspace(0.0, 1.0, 24)
        cont = torch.stack([t, 1.0 - t, 0.5 * (1.0 - (2 * t - 1) ** 2), 0.2 + 0.3 * t], dim=1)
        _, _, n_comp_c = detect_front_components(cont)
        self.assertEqual(n_comp_c, 1)

    def test_p2_local_partition_gp_beats_global_on_piecewise_jump(self) -> None:
        torch.manual_seed(42)
        n, d = 96, 6
        x = torch.rand((n, d), dtype=torch.float64)
        # 分段强跳跃非线性函数：x[:, 0] < 0.5 与 >= 0.5 存在剧烈偏移与不同频率
        y0 = torch.where(
            x[:, 0] < 0.5,
            0.2 + torch.sin(3.0 * x[:, 1]) + 0.3 * x[:, 2] ** 2,
            4.5 + torch.cos(6.0 * x[:, 1]) - 0.8 * x[:, 2],
        )
        y1 = torch.where(x[:, 0] < 0.5, 1.0 + x[:, 3], 5.0 - 2.0 * x[:, 3])
        y = torch.stack([y0, y1], dim=1)

        s_global = KernelSurrogate(length_scale=0.25, surrogate_family="matern52_gp")
        s_global.update(x, y)
        s_local = KernelSurrogate(length_scale=0.25, surrogate_family="local_partition_gp")
        s_local.update(x, y)

        loo_g = s_global.loo_predict()
        loo_l = s_local.loo_predict()
        self.assertIsNotNone(loo_g)
        self.assertIsNotNone(loo_l)
        mae_g = float((loo_g - y).abs().mean().item())
        mae_l = float((loo_l - y).abs().mean().item())
        self.assertLess(mae_l, mae_g * 0.95)

        qx = torch.rand((12, d), dtype=torch.float64)
        pred_l, unc_l, dis_l = s_local.predict(qx, return_disagreement=True)
        self.assertEqual(tuple(pred_l.shape), (12, 2))
        self.assertTrue(bool(torch.isfinite(pred_l).all()))
        self.assertTrue(bool((unc_l >= 0.0).all() and (dis_l >= 0.0).all()))

    def test_p2_regional_episodic_memory_blocks_cross_region_negative_transfer(self) -> None:
        torch.manual_seed(1)
        mem = EpisodicLandscapeMemory(enabled=True, max_regions=4)
        lb, ub = torch.zeros(4), torch.ones(4)
        # 在区域 A ([0, 0.15]^4) 制造大量成功残差与跃迁
        ax = 0.12 * torch.rand((24, 4))
        ay = torch.rand((24, 2))
        ap = ay - 0.5
        mem.record_batch(ax, ay, ap, lb, ub, prev_x=ax + 0.01, prev_y=ay + 0.5)
        # 在区域 B ([0.85, 1.0]^4) 记录少量零误差样本形成第二个独立区域
        bx = 0.88 + 0.10 * torch.rand((12, 4))
        by = torch.ones((12, 2)) * 2.0
        mem.record_batch(bx, by, by, lb, ub, prev_x=bx - 0.01, prev_y=by - 1.0)

        self.assertGreaterEqual(mem.region_count, 2)
        # 区域 B 查询点不应被区域 A 的正残差污染
        pen_a = mem.residual_bias_penalty(torch.full((4, 4), 0.08), lb, ub, torch.ones(2))
        pen_b = mem.residual_bias_penalty(torch.full((4, 4), 0.92), lb, ub, torch.ones(2))
        self.assertGreater(float(pen_a.mean().item()), float(pen_b.mean().item()))

        # snapshot/restore 完整保留区域中心与信任权重
        snap = mem.snapshot()
        self.assertIsNotNone(snap.region_centers)
        mem2 = EpisodicLandscapeMemory(enabled=True, max_regions=4)
        mem2.restore(snap)
        self.assertEqual(mem2.region_count, mem.region_count)

    def test_p3_adaptive_batch_size_and_compact_prompts(self) -> None:
        # 1. 验证不连续问题 DTLZ7 下自适应微批激活（update 次数 > 20 宏轮）且严格耗尽 600 FEs
        cfg = replace(build_ablation_config(), backend_mode="rule", device="cpu", n_var=10)
        row = run_one("DTLZ7", "Full", 0, cfg)
        self.assertEqual(int(row["true_evaluations"]), 600)
        self.assertGreater(int(row["adaptive_subbatch_updates"]), int(row["iterations"]))
        self.assertLess(float(row["mean_effective_batch_size"]), 25.0)

        # 2. 验证轨道专属精简 Prompt 与 Top-2 记忆压缩显著降低字符长度
        snap = ReliabilitySnapshot(
            rank_reliability=0.62,
            calibration_error=0.38,
            acquisition_error=0.41,
            stagnation=0.25,
            diversity_deficit=0.31,
            coverage_deficit=0.55,
            hv_improvement=0.03,
            remaining_budget=300,
            landscape_fingerprint={
                "funnel_r2": 0.32,
                "ruggedness": 0.45,
                "axis_skew": 0.28,
                "manifold_degeneracy": 0.10,
                "discontinuity": 0.72,
            },
        )
        cases = tuple(
            {
                "source": "online",
                "action": {
                    "track": "surrogate",
                    "skill_id": "InventSurrogateHybrid",
                    "parameters": {"surrogate_family": "local_partition_gp", "length_scale": 0.22},
                    "innovation_id": f"id_{i}",
                    "novelty_claim": "long verbose explanation " * 8,
                },
                "outcome": {"hv_gain_per_eval": 0.0123456, "trial_gain": 0.054321, "policy_trial_status": "accepted"},
                "retrieval_quality": 0.85,
            }
            for i in range(5)
        )
        req = AgentRequest(
            track="surrogate",
            snapshot=snap,
            retrieved_cases=cases,
            available_skills=("InventSurrogateHybrid", "TuneInfillBalance"),
            role="proposal",
            focus="local_partition_gp",
            innovation_mode="innovate",
            structure_mode="dual_synthesis",
            load_skill_details=False,
        )
        sys_p = build_system_prompt(include_skill_details=False, role="proposal", track="surrogate")
        usr_p = build_user_prompt(req)
        # 目标：轨道系统 Prompt < 800 字符，用户 Prompt < 950 字符（较旧 v45 压缩超 55%）
        self.assertLess(len(sys_p), 800)
        self.assertLess(len(usr_p), 950)
        self.assertNotIn("pbest_diff", sys_p)

        # 验证 completion budget 收紧
        be = OpenAICompatibleBackend(endpoint="https://api.deepseek.com/chat/completions", model="deepseek-chat", api_key="sk-test", max_tokens=1280)
        self.assertLessEqual(be._completion_budget_for(req), 384)
        coord_req = replace(req, role="coordinator")
        self.assertLessEqual(be._completion_budget_for(coord_req), 256)

    def test_p2_local_partition_gp_linear_boundary_extrapolation(self) -> None:
        torch.manual_seed(7)
        n, d = 100, 6
        # 训练集仅落在 [0.35, 1.0]，边界 x=0.0 在训练集外部
        x = 0.35 + 0.65 * torch.rand((n, d), dtype=torch.float64)
        y0 = 2.0 + 4.0 * x.mean(dim=1)
        y1 = 1.0 + 3.0 * x[:, 0] + 2.0 * x[:, 1]
        y = torch.stack([y0, y1], dim=1)

        s_local = KernelSurrogate(length_scale=0.25, surrogate_family="local_partition_gp")
        s_local.update(x, y)

        loo = s_local.loo_predict()
        self.assertIsNotNone(loo)
        mae = float((loo - y).abs().mean().item())
        self.assertLess(mae, 0.25)

        qx = torch.zeros((6, d), dtype=torch.float64)
        qx[:, 0] = torch.linspace(0.0, 0.2, 6, dtype=torch.float64)
        pred, _ = s_local.predict(qx)
        # 外推点必须显著低于训练集均值，证明局部线性趋势有效外推
        self.assertLess(float(pred[:, 0].mean().item()), float(y[:, 0].mean().item()) - 1.2)
        self.assertLess(float(pred[:, 1].mean().item()), float(y[:, 1].mean().item()) - 1.5)

    def test_p1_mst_4d_multisland_vs_continuous_sphere(self) -> None:
        torch.manual_seed(11)
        # 4D 8 岛屿合成前沿（类似 DTLZ7 结构，但纯几何验证）
        pts = []
        for b0 in (0.1, 0.8):
            for b1 in (0.1, 0.8):
                base = torch.tensor([b0, b1, 0.15, 0.85 - 0.35 * (b0 + b1)], dtype=torch.float32)
                pts.append(base + 0.02 * torch.randn(10, 4))
        islands = torch.cat(pts, dim=0)
        _, disc_i, n_comp_i = detect_front_components(islands)
        self.assertGreaterEqual(n_comp_i, 2)
        self.assertGreaterEqual(disc_i, 0.30)

        # 4D 连续球面第一象限前沿（模拟 DTLZ2）
        g = torch.rand((60, 4), dtype=torch.float32).abs() + 0.05
        sphere = g / torch.linalg.vector_norm(g, dim=1, keepdim=True)
        _, disc_s, n_comp_s = detect_front_components(sphere)
        self.assertEqual(n_comp_s, 1)
        self.assertLess(disc_s, 0.25)

    def test_p1_p2_p3_inner_evolve_respects_budget_and_masks(self) -> None:
        from evox.problems.numerical import DTLZ7

        p = DTLZ7(d=10, m=4)
        alg = BudgetedNSGA3(
            pop_size=50,
            lb=torch.zeros(10),
            ub=torch.ones(10),
            n_objs=4,
            exact_batch_size=25,
            offspring_pool_size=128,
            max_true_evaluations=600,
            use_surrogate=True,
            use_coordinated_portfolio=True,
            use_episodic_memory=True,
            adaptive_batch_size=True,
            initial_sampling="lhs",
            initial_seed=0,
        )
        alg.policy_state.operator_expression = "parent + 0.25 * (pbest - parent) + 0.1 * rand_diff"
        alg.policy_state.formula_mix_weight = 0.35
        alg.evaluate = p.evaluate
        torch.manual_seed(0)
        alg.init_step()
        for _ in range(30):
            if int(alg.true_eval_count.item()) >= 600:
                break
            alg.step()
        self.assertEqual(int(alg.true_eval_count.item()), 600)
        self.assertGreater(alg.adaptive_subbatch_updates, 20)

    def test_v46_landscape_gate_and_high_dim_dof_guard(self) -> None:
        from evox.problems.numerical import DTLZ2, DTLZ7
        from multiagent_saea.problems import make_engineering_problem

        # 1. 50D 光滑漏斗（n=100, d=50）下 local_partition_gp 禁用局部线性趋势，无欠定过拟合
        torch.manual_seed(0)
        x50 = torch.rand((100, 50), dtype=torch.float64)
        y50 = DTLZ2(d=50, m=4).evaluate(x50.float()).double()
        s_loc = KernelSurrogate(length_scale=0.25, surrogate_family="local_partition_gp")
        s_loc.update(x50, y50)
        cache = s_loc._ensure_fitted(x50.device)
        for lm in cache["local_models"]:
            self.assertEqual(float(lm["trend_w"].abs().max().item()), 0.0)
            self.assertEqual(float(lm["h_diag"].abs().max().item()), 0.0)

        # 2. 景观门控：50D DTLZ2 返回 False；10D/30D DTLZ7 与双 AUV 返回 True
        cases = [
            (DTLZ2(d=50, m=4), 50, torch.zeros(50), torch.ones(50), False),
            (DTLZ7(d=10, m=4), 10, torch.zeros(10), torch.ones(10), True),
            (DTLZ7(d=30, m=4), 30, torch.zeros(30), torch.ones(30), True),
            (make_engineering_problem("AUV-Path3D"), 30, None, None, True),
            (make_engineering_problem("AUV-HullMDO"), 10, None, None, True),
        ]
        for prob, d, lb_in, ub_in, expected in cases:
            lb = prob.lb.float() if lb_in is None else lb_in
            ub = prob.ub.float() if ub_in is None else ub_in
            alg = BudgetedNSGA3(
                pop_size=50,
                lb=lb,
                ub=ub,
                n_objs=4,
                exact_batch_size=25,
                offspring_pool_size=128,
                initial_evaluation_size=100,
                max_true_evaluations=600,
                use_surrogate=True,
                use_coordinated_portfolio=True,
                use_episodic_memory=True,
                adaptive_batch_size=True,
                initial_sampling="lhs",
                initial_seed=0,
            )
            alg.evaluate = prob.evaluate
            alg.init_step()
            self.assertEqual(
                alg._is_discontinuous_or_asymmetric_landscape(),
                expected,
                msg=f"Unexpected landscape gate for dim={d} prob={prob}",
            )

    def test_upper_tail_only_winsorization_preserves_pareto_tail(self) -> None:
        torch.manual_seed(0)
        x = torch.rand((50, 4), dtype=torch.float64)
        # 下尾包含明显分离的极优值 0.01，上尾包含极端离群值 500.0
        y = torch.linspace(1.0, 2.0, 50, dtype=torch.float64).unsqueeze(1).expand(50, 2).clone()
        y[0] = torch.tensor([0.01, 0.02], dtype=torch.float64)
        y[1] = torch.tensor([0.10, 0.12], dtype=torch.float64)
        y[-1] = torch.tensor([500.0, 400.0], dtype=torch.float64)

        s = KernelSurrogate(length_scale=0.25, surrogate_family="matern52_gp")
        s.update(x, y)
        cache = s._ensure_fitted(x.device)
        ty_recon = cache["scaled_y"] * cache["y_std"] + cache["y_mean"]
        # 最优的两个解下尾绝不能被截平为同一常数
        self.assertLess(float(ty_recon[0, 0].item()), float(ty_recon[1, 0].item()) - 0.05)
        # 极端上尾离群点仍应被压制
        self.assertLess(float(ty_recon[-1, 0].item()), 50.0)

    def test_predict_per_obj_eb_finite_nonnegative_and_exact_at_known(self) -> None:
        torch.manual_seed(3)
        x = torch.rand((40, 8), dtype=torch.float32)
        y = torch.stack(
            [
                x[:, 0] ** 2 + 0.2 * x[:, 1],
                torch.sin(4.0 * x[:, 2]) + x[:, 3],
                torch.exp(-2.0 * (x[:, 4] - 0.5) ** 2),
                x.mean(dim=1),
            ],
            dim=1,
        )
        s = KernelSurrogate(length_scale=0.25, surrogate_family="hybrid_gp_trend")
        s.update(x, y)
        qx = torch.cat((x[:4], torch.rand((6, 8), dtype=torch.float32)), dim=0)
        mu_n, sd_n, y_min, y_span = s.predict_per_obj_eb(qx)
        self.assertEqual(tuple(mu_n.shape), (10, 4))
        self.assertEqual(tuple(sd_n.shape), (10, 4))
        self.assertTrue(bool(torch.isfinite(mu_n).all() and torch.isfinite(sd_n).all()))
        self.assertTrue(bool((sd_n >= 0.0).all()))
        # 已知点处后验标准差为 0 且均值精确还原
        self.assertLess(float(sd_n[:4].abs().max().item()), 1e-6)
        y_true_n = (y[:4] - y_min) / y_span
        self.assertLess(float((mu_n[:4] - y_true_n).abs().max().item()), 1e-5)
        # 未知点处各目标后验标准差应 > 0
        self.assertGreater(float(sd_n[4:].min().item()), 0.0)

    def test_split_discontinuous_vs_asymmetric_gate(self) -> None:
        from evox.problems.numerical import DTLZ2, DTLZ7
        from multiagent_saea.problems import make_engineering_problem

        # 验证三态分流矩阵
        cases = [
            (DTLZ2(d=10, m=4), torch.zeros(10), torch.ones(10), False, False),
            (DTLZ7(d=10, m=4), torch.zeros(10), torch.ones(10), True, False),
            (make_engineering_problem("AUV-Path3D"), None, None, True, True),
            (make_engineering_problem("AUV-HullMDO"), None, None, True, True),
        ]
        for prob, lb_in, ub_in, exp_disc_asym, exp_nonfunnel_ms in cases:
            lb = prob.lb.float() if lb_in is None else lb_in
            ub = prob.ub.float() if ub_in is None else ub_in
            alg = BudgetedNSGA3(
                pop_size=50,
                lb=lb,
                ub=ub,
                n_objs=4,
                exact_batch_size=25,
                offspring_pool_size=128,
                initial_evaluation_size=100,
                max_true_evaluations=600,
                use_surrogate=True,
                use_coordinated_portfolio=True,
                use_episodic_memory=True,
                adaptive_batch_size=True,
                initial_sampling="lhs",
                initial_seed=0,
            )
            alg.evaluate = prob.evaluate
            alg.init_step()
            self.assertEqual(alg._is_discontinuous_or_asymmetric_landscape(), exp_disc_asym)
            self.assertEqual(alg._is_nonfunnel_multiscale_landscape(), exp_nonfunnel_ms)

        # 直接用严格互不支配的 4 个 4D 单纯形角点岛屿验证 _is_true_discontinuous_front() == True
        torch.manual_seed(0)
        centers = torch.tensor(
            [
                [0.90, 0.04, 0.03, 0.03],
                [0.04, 0.90, 0.03, 0.03],
                [0.03, 0.04, 0.90, 0.03],
                [0.03, 0.03, 0.04, 0.90],
            ],
            dtype=torch.float32,
        )
        island_list = []
        for c in centers:
            # 沿单纯形超平面构造互不支配的簇（每点严格满足 sum == 1 且彼此非支配）
            t = torch.linspace(-0.015, 0.015, 6).unsqueeze(1)
            dir_v = torch.tensor([[1.0, -1.0, 0.5, -0.5]], dtype=torch.float32)
            cluster = (c.unsqueeze(0) + t * dir_v).clamp_min(0.001)
            cluster = cluster / cluster.sum(dim=1, keepdim=True)
            island_list.append(cluster)
        islands = torch.cat(island_list, dim=0)
        alg_i = BudgetedNSGA3(
            pop_size=24,
            lb=torch.zeros(4),
            ub=torch.ones(4),
            n_objs=4,
            exact_batch_size=12,
            offspring_pool_size=48,
            initial_evaluation_size=24,
            max_true_evaluations=100,
            use_surrogate=True,
            use_coordinated_portfolio=True,
            use_episodic_memory=True,
            adaptive_batch_size=True,
            initial_sampling="lhs",
            initial_seed=0,
        )
        alg_i.fit = islands
        alg_i._geometry = None
        self.assertTrue(alg_i._is_true_discontinuous_front())
        self.assertTrue(alg_i._is_discontinuous_or_asymmetric_landscape())
        self.assertFalse(alg_i._is_nonfunnel_multiscale_landscape())

    def test_dirhv_ei_closed_form_torch_matches_numpy_reference(self) -> None:
        import numpy as np
        from multiagent_saea.baselines.dirhv_ego import compute_mTche_boxes, dirhv_ei_closed_form
        from multiagent_saea.optimization.nsga2 import (
            _compute_mtche_boxes_torch,
            _dirhv_ei_closed_form_torch,
        )

        torch.manual_seed(5)
        y_nd = torch.rand((12, 4), dtype=torch.float64)
        refs = _das_dennis_reference_vectors(4, 30, torch.device("cpu"), torch.float64)
        mu = torch.rand((15, 4), dtype=torch.float64)
        sigma = 0.05 + 0.25 * torch.rand((15, 4), dtype=torch.float64)

        xi_t = _compute_mtche_boxes_torch(y_nd, refs)
        xi_n = compute_mTche_boxes(y_nd.numpy(), refs.numpy())
        np.testing.assert_allclose(xi_t.numpy(), xi_n, rtol=1e-10, atol=1e-12)

        ei_t = _dirhv_ei_closed_form_torch(mu, sigma, xi_t, pairwise=False)
        ei_n = dirhv_ei_closed_form(mu.numpy(), sigma.numpy(), xi_n, pairwise=False)
        self.assertTrue(bool(torch.isfinite(ei_t).all() and (ei_t >= 0.0).all()))
        np.testing.assert_allclose(ei_t.numpy(), ei_n, rtol=1e-10, atol=1e-12)

        # Pairwise check
        ei_tp = _dirhv_ei_closed_form_torch(mu, sigma, xi_t[:15], pairwise=True)
        ei_np = dirhv_ei_closed_form(mu.numpy(), sigma.numpy(), xi_n[:15], pairwise=True)
        np.testing.assert_allclose(ei_tp.numpy(), ei_np, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
