"""v45 三创新点（A1 留一法反事实仲裁+三态采样配额、v44 共演化趋势、B1 景观指纹与双层情节记忆）单元测试。"""

from __future__ import annotations

import math
import unittest

import torch

from evox.problems.numerical import DTLZ1, DTLZ2, DTLZ4
from evox.workflows import StdWorkflow

from multiagent_saea.agents.backend import RuleBasedBackend
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.experiments.protocol import AblationConfig, CORE_INNOVATIONS, variant_spec
from multiagent_saea.experiments.runner import run_one
from multiagent_saea.optimization.episodic_memory import (
    FINGERPRINT_KEYS,
    EpisodicLandscapeMemory,
    extract_landscape_fingerprint,
)
from multiagent_saea.optimization.nsga2 import BudgetedNSGA3
from multiagent_saea.optimization.surrogate import KernelSurrogate
from multiagent_saea.runtime.types import AgentAction, ReliabilitySnapshot


class V45InnovationTests(unittest.TestCase):
    def test_v45_protocol_core_innovations_and_isolation(self) -> None:
        self.assertEqual(
            CORE_INNOVATIONS,
            (
                "loo_counterfactual_arbitration_and_dynamic_infill_portfolio_coordination",
                "reference_direction_parent_reconstruction_and_surrogate_coevolution",
                "landscape_fingerprint_and_residual_transition_episodic_memory",
            ),
        )
        self.assertFalse(variant_spec("w/o-Coordinator").adaptive_coordination)
        self.assertTrue(variant_spec("w/o-Coordinator").use_online_rag)
        self.assertFalse(variant_spec("w/o-Memory").use_prior_rag)
        self.assertFalse(variant_spec("w/o-Memory").use_online_rag)
        self.assertTrue(variant_spec("w/o-Memory").adaptive_coordination)
        self.assertFalse(variant_spec("w/o-Innovation").allow_formula_innovation)
        self.assertTrue(variant_spec("Full").allow_formula_innovation)
        self.assertTrue(variant_spec("Full").adaptive_coordination)
        self.assertTrue(variant_spec("Full").use_online_rag)
        self.assertEqual(variant_spec("Full").structure_mode, "dual_synthesis")

    def test_convergence_target_recovers_separable_quadratic_minimum(self) -> None:
        torch.manual_seed(0)
        dim = 6
        lb = torch.zeros(dim)
        ub = torch.ones(dim)
        x = torch.rand(64, dim)
        # 前 2 维为位置变量（控制各目标比例），后 4 维为距离变量（极小点在 0.5）
        g = ((x[:, 2:] - 0.5).square().sum(dim=1)) * 4.0
        f0 = (1.0 + g) * torch.cos(x[:, 0] * (math.pi / 2.0))
        f1 = (1.0 + g) * torch.sin(x[:, 0] * (math.pi / 2.0))
        y = torch.stack((f0, f1), dim=1)

        sur = KernelSurrogate(length_scale=0.25)
        sur.update(x, y)
        target = sur.convergence_target(lb, ub)
        self.assertIsNotNone(target)
        center, movable = target  # type: ignore[misc]
        self.assertTrue(bool(movable[2:].any()))
        self.assertGreater(sur.separable_funnel_r2(lb, ub), 0.70)
        self.assertTrue(bool(torch.allclose(center[2:][movable[2:]], torch.full_like(center[2:][movable[2:]], 0.5), atol=0.12)))

    def test_landscape_fingerprint_ranges_and_discrimination(self) -> None:
        torch.manual_seed(1)
        dim = 8
        lb = torch.zeros(dim)
        ub = torch.ones(dim)
        x = torch.rand(60, dim)
        # 平滑可分满维球面凹面前沿（3D 第一卦限网格）
        theta = torch.linspace(0.15, math.pi / 2.0 - 0.15, 6)
        phi = torch.linspace(0.15, math.pi / 2.0 - 0.15, 6)
        tg, pg = torch.meshgrid(theta, phi, indexing="ij")
        smooth_f0 = torch.stack(
            (
                (torch.sin(tg) * torch.cos(pg)).reshape(-1),
                (torch.sin(tg) * torch.sin(pg)).reshape(-1),
                torch.cos(tg).reshape(-1),
            ),
            dim=1,
        )
        fp_smooth = extract_landscape_fingerprint(x, smooth_f0, lb, ub, smooth_f0, smooth_f0, funnel_r2=0.92)
        for key in FINGERPRINT_KEYS:
            self.assertIn(key, fp_smooth)
            self.assertTrue(0.0 <= fp_smooth[key] <= 1.0)
        self.assertGreater(fp_smooth["funnel_r2"], 0.9)
        self.assertLess(fp_smooth["manifold_degeneracy"], 0.25)

        # 退化流形 vs 偏斜前沿
        t = torch.linspace(0.0, 1.0, 36)
        degen_f0 = torch.stack((t, t * 0.98 + 0.01, 1.0 - t), dim=1)
        fp_degen = extract_landscape_fingerprint(x, degen_f0, lb, ub, None, degen_f0, funnel_r2=0.6)
        self.assertGreater(fp_degen["manifold_degeneracy"], fp_smooth["manifold_degeneracy"])

        # 偏斜前沿（第 2 个目标几乎塌缩为 0）
        angles = torch.linspace(0.05, math.pi / 2.0 - 0.05, 36)
        skew_f0 = torch.stack((torch.cos(angles), torch.sin(angles), 0.01 * torch.rand_like(angles)), dim=1)
        fp_skew = extract_landscape_fingerprint(x, skew_f0, lb, ub, None, skew_f0, funnel_r2=0.6)
        self.assertGreater(fp_skew["axis_skew"], 0.35)

        # 残差大时 ruggedness 更高
        noisy_pred = smooth_f0 + 0.8 * torch.randn_like(smooth_f0)
        fp_rugged = extract_landscape_fingerprint(x, smooth_f0, lb, ub, noisy_pred, smooth_f0, funnel_r2=0.2)
        self.assertGreater(fp_rugged["ruggedness"], 0.5)

    def test_episodic_memory_residual_rectifier_and_transitions(self) -> None:
        torch.manual_seed(2)
        dim = 6
        lb = torch.zeros(dim)
        ub = torch.ones(dim)
        mem = EpisodicLandscapeMemory(enabled=True)

        prev_x = torch.rand(40, dim)
        prev_y = (prev_x - 0.8).square().sum(dim=1, keepdim=True).repeat(1, 3) + torch.rand(40, 3) * 0.2
        new_x = torch.clamp(prev_x[:10] * 0.5 + 0.1, 0.0, 1.0)
        new_y_obs = torch.full((10, 3), 2.0)
        # 代理严重低估（预测 0.1，真实 2.0）
        new_y_pred = torch.full((10, 3), 0.1)

        mem.record_batch(new_x, new_y_obs, new_y_pred, lb, ub, prev_x=prev_x, prev_y=prev_y)
        self.assertGreaterEqual(mem.residual_count, 8)
        scale = torch.ones(3)
        pen_near = mem.residual_bias_penalty(new_x[:3], lb, ub, scale)
        pen_far = mem.residual_bias_penalty(torch.ones((3, dim)) * 0.99, lb, ub, scale)
        self.assertGreater(float(pen_near.mean().item()), 0.25)
        self.assertGreater(float(pen_near.mean().item()), float(pen_far.mean().item()))

        # 写入一组突破的非支配新解
        better_x = torch.full((8, dim), 0.8) + 0.02 * torch.randn(8, dim)
        better_x = torch.clamp(better_x, 0.0, 1.0)
        better_y = torch.full((8, 3), 0.05) + 0.02 * torch.rand(8, 3)
        mem.record_batch(better_x, better_y, better_y, lb, ub, prev_x=prev_x, prev_y=prev_y)
        self.assertGreaterEqual(mem.transition_count, 4)

        children, count = mem.sample_transition_offspring(prev_x[:6], lb, ub, max_count=6)
        self.assertEqual(count, 6)
        self.assertEqual(tuple(children.shape), (6, dim))
        self.assertTrue(bool((children >= lb).all() & (children <= ub).all()))

        # 快照与恢复
        snap = mem.snapshot()
        mem.record_batch(torch.rand(5, dim), torch.rand(5, 3), torch.rand(5, 3), lb, ub, prev_x=prev_x, prev_y=prev_y)
        self.assertGreater(mem.residual_count, snap.res_x.shape[0])
        mem.restore(snap)
        self.assertEqual(mem.residual_count, snap.res_x.shape[0])

    def test_a1_loo_arbitration_and_unified_25_point_portfolio(self) -> None:
        torch.manual_seed(3)
        dim = 10
        lb = torch.zeros(dim)
        ub = torch.ones(dim)
        alg = BudgetedNSGA3(
            pop_size=50,
            n_objs=4,
            lb=lb,
            ub=ub,
            offspring_pool_size=100,
            exact_batch_size=25,
            initial_evaluation_size=100,
            max_true_evaluations=600,
            use_surrogate=True,
            selection_mode="adaptive_nsga3",
            allow_formula_innovation=True,
            use_coordinated_portfolio=True,
            use_episodic_memory=True,
            device=torch.device("cpu"),
        )
        problem = DTLZ2(m=4, d=dim)
        wf = StdWorkflow(alg, problem, device=torch.device("cpu"))
        wf.init_step()
        exec_alg = wf.algorithm

        # 刻意构造劣化且高噪声的代理动作，检查 LOO 反事实仲裁会拦截（零额外真实评估）
        eval_before = int(exec_alg.true_eval_count.item())
        exec_alg.set_coordination_contract("manifold_expansion", (0.45, 0.35, 0.20))
        bad_action = AgentAction(
            track="surrogate",
            skill_id="SwitchSurrogateFamily",
            parameters={
                "surrogate_family": "local_nw",
                "length_scale": 5.0,
                "ridge_noise": 0.45,
            },
            innovation_id="bad_test_switch",
            innovation_type="surrogate_invention",
        ).validated()
        arb_action, info = exec_alg.arbitrate_surrogate_action_loo(bad_action, trust_rate=1.0, allow_structural_candidates=False)
        self.assertEqual(int(exec_alg.true_eval_count.item()), eval_before)
        self.assertGreaterEqual(exec_alg.loo_arbitration_calls, 1)
        self.assertIn(info["status"], {"rejected_switch", "accepted"})
        if info["status"] == "rejected_switch":
            self.assertNotIn("surrogate_family", arb_action.parameters)

        # 验证单批 25 个互异点在同一协调配额中选出
        cands = exec_alg._generate_offspring()
        selected, pred, unc = exec_alg._select_infill(cands)
        self.assertEqual(tuple(selected.shape), (25, dim))
        self.assertEqual(selected.unique(dim=0).shape[0], 25)
        self.assertGreaterEqual(exec_alg.portfolio_regime_steps, 1)

    def test_rag_uses_landscape_fingerprint_similarity(self) -> None:
        rag = StateAwareRAG(include_priors=True, enable_online=False)
        rugged_state = ReliabilitySnapshot(
            0.45, 0.68, 0.65, 0.45, 0.30, 0.48, 0.01, 480,
            landscape_fingerprint={
                "funnel_r2": 0.35,
                "ruggedness": 0.82,
                "axis_skew": 0.25,
                "manifold_degeneracy": 0.15,
                "discontinuity": 0.20,
            },
        )
        degen_state = ReliabilitySnapshot(
            0.64, 0.34, 0.34, 0.28, 0.32, 0.74, 0.02, 450,
            landscape_fingerprint={
                "funnel_r2": 0.68,
                "ruggedness": 0.30,
                "axis_skew": 0.22,
                "manifold_degeneracy": 0.86,
                "discontinuity": 0.18,
            },
        )
        rugged_cases = rag.retrieve(rugged_state, track="surrogate", top_k=1)
        degen_cases = rag.retrieve(degen_state, track="surrogate", top_k=1)
        self.assertEqual(rugged_cases[0]["prior_family"], "multimodal_rugged_funnel")
        self.assertEqual(degen_cases[0]["prior_family"], "degenerate_manifold")

    def test_strict_ablation_isolation_and_equal_budget_end_to_end(self) -> None:
        config = AblationConfig(
            total_evaluations=600,
            iterations=20,
            population_size=50,
            independent_runs=1,
            number_of_results=25,
            n_var=10,
            n_objs=4,
            backend_mode="rule",
            dispatch_interval=50,
            llm_refresh_period=4,
            budget_equalization=True,
            policy_trial_evaluations=25,
            device="cpu",
        )
        results = {}
        for var in ("w/o-Coordinator", "w/o-Innovation", "w/o-Memory", "Full"):
            res = run_one("DTLZ2", var, seed=0, config=config, backend=RuleBasedBackend())
            results[var] = res
            self.assertEqual(res["true_evaluations"], 600)
            self.assertEqual(res["dispatches"], 10)
            self.assertEqual(res["trial_slots"], 3)
            self.assertEqual(res["agent_request_slots"], 12)
            self.assertEqual(res["validation_actions"], 0)

        # A1 严格隔离
        self.assertEqual(results["w/o-Coordinator"]["loo_arbitration_calls"], 0)
        self.assertEqual(results["w/o-Coordinator"]["portfolio_regime_steps"], 0)
        self.assertGreater(results["Full"]["loo_arbitration_calls"], 0)
        self.assertGreater(results["Full"]["portfolio_regime_steps"], 0)

        # B1 严格隔离
        self.assertEqual(results["w/o-Memory"]["episodic_residual_rectifications"], 0)
        self.assertEqual(results["w/o-Memory"]["episodic_transition_offspring"], 0)
        self.assertGreater(results["Full"]["episodic_residual_rectifications"], 0)


if __name__ == "__main__":
    unittest.main()
