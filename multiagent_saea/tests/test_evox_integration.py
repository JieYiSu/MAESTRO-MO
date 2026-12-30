from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from evox.core import Problem
from evox.workflows import StdWorkflow

from multiagent_saea.optimization.nsga2 import (
    BudgetedNSGA2,
    _das_dennis_reference_vectors,
    nsga3_environmental_selection,
)
from multiagent_saea.runtime.types import AgentAction, DispatchDecision, PolicyState, ReliabilitySnapshot
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner


class BiObjectiveSphere(Problem):
    def evaluate(self, pop: torch.Tensor) -> torch.Tensor:
        return torch.stack((torch.sum(pop**2, dim=1), torch.sum((pop - 0.5) ** 2, dim=1)), dim=1)


class EvoXIntegrationTests(unittest.TestCase):
    def test_agent_action_updates_evox_policy_state(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )

        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="RestructurePopulation",
                parameters={"exploration_weight": 0.8},
            )
        )

        self.assertAlmostEqual(float(algorithm.exploration_weight.item()), 0.8)

    def test_joint_validation_action_does_not_overwrite_search_policy(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )

        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="SchedulePairedTrial",
                parameters={"exploration_weight": 1.0},
            )
        )

        self.assertAlmostEqual(float(algorithm.exploration_weight.item()), 0.35)

    def test_accepted_policy_keeps_a_safe_anchor_shadow(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="RestructurePopulation",
                parameters={"exploration_weight": 0.8},
            )
        )

        self.assertIsNotNone(algorithm._shadow_baseline_policy())

    def test_trial_portfolio_accepts_different_candidate_pool_sizes(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
        )
        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()

        portfolio = algorithm._select_trial_portfolio(
            torch.rand((6, 3)),
            torch.rand((4, 3)),
        )

        self.assertEqual(portfolio.shape[1], 3)
        self.assertGreaterEqual(portfolio.shape[0], 4)
        self.assertTrue(torch.isfinite(portfolio).all())

    def test_trial_portfolio_keeps_a_baseline_quota_when_candidate_always_scores_better(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=10,
            initial_evaluation_size=12,
        )
        algorithm.surrogate.train_x = torch.ones((2, 3))
        algorithm.surrogate.train_y = torch.ones((2, 2))
        candidate = torch.zeros((10, 3))
        baseline = torch.ones((10, 3))
        predictions = [
            torch.zeros((10, 2)),
            torch.ones((10, 2)),
            torch.zeros((10, 2)),
            torch.ones((10, 2)),
        ]
        with patch.object(
            algorithm.surrogate,
            "predict",
            side_effect=[(predictions[0], torch.zeros(10)), (predictions[1], torch.zeros(10))],
        ):
            portfolio = algorithm._select_trial_portfolio(candidate, baseline)

        candidate_count = int((portfolio == 0.0).all(dim=1).sum().item())
        self.assertLessEqual(candidate_count, 6)
        self.assertGreaterEqual(int((portfolio == 1.0).all(dim=1).sum().item()), 4)

    def test_candidate_pool_multiplier_runs_through_evox_trial(self) -> None:
        class PoolController:
            def propose(self, snapshot):
                return (
                    DispatchDecision(("evolution",), "pool_trial", 0.8, 0.2),
                    [
                        AgentAction(
                            track="evolution",
                            skill_id="RestructurePopulation",
                            parameters={"offspring_multiplier": 2.0},
                        )
                    ],
                )

            def record_actions(self, *args) -> None:
                return None

            def invalidate_actions(self, actions) -> None:
                return None

        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
            max_true_evaluations=24,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            PoolController(),
            dispatch_interval=50,
            trial_evaluations=6,
            trial_reject_threshold=1.0,
        )

        runner.run(2)

        self.assertEqual(int(algorithm.true_eval_count.item()), 24)

    def test_shadow_generation_preserves_the_safe_baseline_random_stream(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
        )
        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="RestructurePopulation",
                parameters={"offspring_multiplier": 2.0},
            )
        )
        algorithm.begin_policy_trial(algorithm._policy_anchor)
        torch.manual_seed(2026)
        start_state = torch.get_rng_state().clone()
        algorithm._generate_offspring()
        observed = torch.rand(4)

        torch.set_rng_state(start_state)
        current_policy = algorithm.policy_state
        algorithm.policy_state = algorithm._policy_anchor
        algorithm._sync_policy_state()
        algorithm._generate_offspring_impl()
        expected = torch.rand(4)
        algorithm.policy_state = current_policy
        algorithm._sync_policy_state()

        self.assertTrue(torch.equal(observed, expected))

    def test_policy_snapshot_and_restore_only_change_agent_policy(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        workflow = StdWorkflow(algorithm, BiObjectiveSphere())
        workflow.init_step()
        evaluations_before = int(algorithm.true_eval_count.item())
        policy_before = algorithm.snapshot_policy()

        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="RestructurePopulation",
                parameters={"exploration_weight": 0.95, "offspring_multiplier": 2.0},
            )
        )
        algorithm.restore_policy(policy_before)

        self.assertAlmostEqual(float(algorithm.exploration_weight.item()), 0.35)
        self.assertAlmostEqual(float(algorithm.policy_state.offspring_multiplier), 1.0)
        self.assertEqual(int(algorithm.true_eval_count.item()), evaluations_before)

    def test_trial_restore_replays_the_same_torch_random_stream(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        torch.manual_seed(1234)
        checkpoint = algorithm.snapshot_trial_state()
        expected = torch.rand(8)
        algorithm.restore_trial_state(checkpoint)
        observed = torch.rand(8)

        self.assertTrue(torch.equal(expected, observed))

    def test_trial_gain_detects_a_reliability_regression(self) -> None:
        before = ReliabilitySnapshot(
            rank_reliability=0.8,
            calibration_error=0.2,
            acquisition_error=0.2,
            stagnation=0.1,
            diversity_deficit=0.2,
            coverage_deficit=0.2,
            hv_improvement=0.2,
            remaining_budget=100,
        )
        after = ReliabilitySnapshot(
            rank_reliability=0.4,
            calibration_error=0.7,
            acquisition_error=0.7,
            stagnation=0.8,
            diversity_deficit=0.6,
            coverage_deficit=0.6,
            hv_improvement=0.0,
            remaining_budget=75,
        )

        gain = AdaptiveEvoXRunner._trial_gain(before, after)

        self.assertLess(gain, -0.05)
        self.assertGreater(AdaptiveEvoXRunner._objective_gain(2.0, 1.5), 0.0)
        self.assertLess(AdaptiveEvoXRunner._objective_gain(2.0, 2.5), 0.0)

    def test_runner_rolls_back_a_low_gain_trial_before_next_dispatch(self) -> None:
        class TrialController:
            def __init__(self) -> None:
                self.outcomes = []
                self.invalidated = []

            def propose(self, snapshot):
                return (
                    DispatchDecision(("evolution",), "test_trial", 0.8, 0.2),
                    [
                        AgentAction(
                            track="evolution",
                            skill_id="RestructurePopulation",
                            parameters={"exploration_weight": 0.95},
                        )
                    ],
                )

            def record_actions(self, snapshot, actions, outcome) -> None:
                self.outcomes.append(outcome)

            def invalidate_actions(self, actions) -> None:
                self.invalidated.extend(actions)

        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
            max_true_evaluations=20,
        )
        controller = TrialController()
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            controller,
            dispatch_interval=50,
            trial_evaluations=6,
            trial_reject_threshold=1.0,
        )

        runner.run(1)

        self.assertEqual(runner.rollback_count, 1)
        self.assertEqual(runner.accepted_trial_count, 0)
        self.assertAlmostEqual(float(algorithm.exploration_weight.item()), 0.35)
        self.assertEqual(controller.outcomes[0]["policy_trial_status"], "rolled_back")
        self.assertEqual(len(controller.invalidated), 1)
        self.assertEqual(int(algorithm.surrogate.train_x.shape[0]), 18)

    def test_formula_trial_uses_a_separate_acceptance_threshold(self) -> None:
        class FormulaController:
            def propose(self, snapshot):
                return (
                    DispatchDecision(("evolution",), "formula_trial", 0.8, 0.2),
                    [
                        AgentAction(
                            track="evolution",
                            skill_id="InventMutationOperator",
                            innovation_id="strict_formula_v1",
                            innovation_type="operator_synthesis",
                            operator_expression="parent + scale * diff",
                            novelty_claim="strictly validated formula",
                        )
                    ],
                )

            def record_actions(self, *args) -> None:
                return None

            def invalidate_actions(self, actions) -> None:
                return None

        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
            max_true_evaluations=20,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            FormulaController(),
            dispatch_interval=50,
            trial_evaluations=6,
            trial_reject_threshold=0.0,
            formula_trial_reject_threshold=1.0,
        )

        runner.run(1)

        self.assertEqual(runner.rollback_count, 1)

    def test_formula_trial_rejects_front_quality_regression(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            object(),
            dispatch_interval=50,
            formula_trial_reject_threshold=0.05,
        )
        before = ReliabilitySnapshot(0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 100)

        self.assertTrue(
            runner._should_rollback(
                before,
                before,
                gain=0.10,
                objective_gain=0.10,
                hypervolume_gain=0.10,
                has_formula=True,
                front_quality_gain=-0.01,
            )
        )

    def test_trial_rejects_a_real_hypervolume_regression(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            object(),
            dispatch_interval=50,
        )
        before = ReliabilitySnapshot(0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 100)

        self.assertTrue(
            runner._should_rollback(
                before,
                before,
                gain=0.10,
                objective_gain=0.10,
                hypervolume_gain=-0.02,
                has_formula=False,
                front_quality_gain=0.10,
            )
        )

    def test_formula_trial_rejects_negative_hypervolume_even_with_scalar_gain(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            object(),
            dispatch_interval=50,
        )
        before = ReliabilitySnapshot(0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 100)

        self.assertTrue(
            runner._should_rollback(
                before,
                before,
                gain=0.10,
                objective_gain=0.10,
                hypervolume_gain=-0.001,
                has_formula=True,
                front_quality_gain=0.10,
            )
        )

    def test_rollback_updates_the_algorithm_used_by_evox_workflow(self) -> None:
        class TrialController:
            def propose(self, snapshot):
                return (
                    DispatchDecision(("evolution",), "test_trial", 0.8, 0.2),
                    [
                        AgentAction(
                            track="evolution",
                            skill_id="RestructurePopulation",
                            parameters={"exploration_weight": 0.95},
                        )
                    ],
                )

            def record_actions(self, *args) -> None:
                return None

            def invalidate_actions(self, actions) -> None:
                return None

        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=12,
            max_true_evaluations=20,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            TrialController(),
            dispatch_interval=50,
            trial_evaluations=6,
            trial_reject_threshold=1.0,
        )

        runner.run(1)

        self.assertAlmostEqual(float(algorithm.policy_state.exploration_weight), 0.35)
        self.assertAlmostEqual(float(runner.algorithm.policy_state.exploration_weight), 0.35)
        self.assertAlmostEqual(float(runner.workflow.algorithm.policy_state.exploration_weight), 0.35)
        self.assertEqual(
            int(algorithm.true_eval_count.item()),
            int(runner.algorithm.true_eval_count.item()),
        )

    def test_initial_evaluation_size_can_exceed_population_size(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
            initial_evaluation_size=18,
        )
        workflow = StdWorkflow(algorithm, BiObjectiveSphere())

        workflow.init_step()

        self.assertEqual(int(algorithm.true_eval_count.item()), 18)
        self.assertEqual(tuple(algorithm.pop.shape), (12, 3))

    def test_budgeted_nsga2_runs_in_evox_and_tracks_true_evaluations(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=12,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=36,
            exact_batch_size=6,
        )
        workflow = StdWorkflow(algorithm, BiObjectiveSphere())

        workflow.init_step()
        initial_evaluations = int(algorithm.true_eval_count.item())
        workflow.step()

        self.assertEqual(initial_evaluations, 12)
        self.assertEqual(int(algorithm.true_eval_count.item()), 18)
        self.assertEqual(tuple(algorithm.pop.shape), (12, 3))
        self.assertEqual(tuple(algorithm.fit.shape), (12, 2))

    def test_formula_level_operator_innovation_generates_evox_offspring(self) -> None:
        self.assertGreaterEqual(BudgetedNSGA2.FORMULA_MIX_WEIGHT, 0.05)
        self.assertLessEqual(BudgetedNSGA2.FORMULA_MIX_WEIGHT, 0.30)
        self.assertGreaterEqual(BudgetedNSGA2.FORMULA_ADVANTAGE_MARGIN, 0.02)

        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
            max_true_evaluations=20,
        )
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="InventMutationOperator",
                innovation_id="test_formula_v1",
                innovation_type="operator_synthesis",
                operator_expression="parent + scale * tanh(diff + 0.2 * randn)",
                novelty_claim="nonlinear directional mutation",
            )
        )

        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()
        algorithm.no_improvement_steps = torch.as_tensor(2)
        offspring = algorithm._generate_offspring()

        self.assertEqual(tuple(offspring.shape), (4, 3))
        self.assertTrue(torch.isfinite(offspring).all())
        self.assertGreater(algorithm.formula_activation_attempts, 0)
        self.assertGreater(algorithm.formula_effective_activations, 0)

    def test_nsga3_reference_direction_selection_keeps_population_size(self) -> None:
        population = torch.rand((50, 6))
        fitness = torch.rand((50, 4))
        selected_population, selected_fitness, rank, distance = nsga3_environmental_selection(
            population,
            fitness,
            pop_size=20,
        )

        self.assertEqual(tuple(selected_population.shape), (20, 6))
        self.assertEqual(tuple(selected_fitness.shape), (20, 4))
        self.assertEqual(tuple(rank.shape), (20,))
        self.assertEqual(tuple(distance.shape), (20,))
        self.assertTrue(torch.isfinite(selected_population).all())

    def test_formula_innovation_waits_for_search_stagnation(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
            max_true_evaluations=20,
        )
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="InventMutationOperator",
                innovation_id="stagnation_gate_v1",
                innovation_type="operator_synthesis",
                operator_expression="parent + scale * diff",
                novelty_claim="stagnation-gated directional mutation",
            )
        )
        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()

        self.assertFalse(algorithm._formula_innovation_active())
        algorithm.no_improvement_steps = torch.as_tensor(1)
        self.assertFalse(algorithm._formula_innovation_active())
        algorithm.no_improvement_steps = torch.as_tensor(2)
        self.assertTrue(algorithm._formula_innovation_active())

    def test_formula_trial_forces_real_formula_candidate(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
            max_true_evaluations=20,
        )
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="InventMutationOperator",
                innovation_id="forced_trial_v1",
                innovation_type="operator_synthesis",
                operator_expression="parent + scale * tanh(diff + 0.2 * randn)",
                novelty_claim="forced formula trial",
            )
        )
        algorithm.begin_policy_trial(PolicyState())
        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()
        algorithm._generate_offspring()
        selected, _, _ = algorithm._select_infill(algorithm._generate_offspring())

        self.assertGreater(algorithm.formula_activation_attempts, 0)
        self.assertGreater(algorithm.formula_effective_activations, 0)
        self.assertGreater(algorithm.formula_real_trial_evaluations, 0)
        self.assertEqual(tuple(selected.shape), (2, 3))

    def test_multiobjective_quality_uses_all_objectives(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
        )
        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()

        quality = algorithm.observed_multiobjective_quality()

        self.assertTrue(torch.isfinite(torch.as_tensor(quality)))

    def test_unreliable_surrogate_opens_a_control_sampling_fraction(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
        )

        algorithm.last_rank_reliability = torch.as_tensor(0.0)
        self.assertAlmostEqual(
            algorithm._control_fallback_fraction(),
            BudgetedNSGA2.CONTROL_FALLBACK_MAX_FRACTION,
        )
        algorithm.last_rank_reliability = torch.as_tensor(
            BudgetedNSGA2.CONTROL_RELIABILITY_THRESHOLD
        )
        self.assertEqual(algorithm._control_fallback_fraction(), 0.0)

    def test_rank_reliability_detects_reversed_multiobjective_order(self) -> None:
        predicted = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        observed = torch.tensor([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]])

        reliability = BudgetedNSGA2._rank_reliability(predicted, observed)

        self.assertEqual(float(reliability), 0.0)

    def test_coordinator_weights_trust_by_track_diagnostic(self) -> None:
        class CoordinatedController:
            adaptive_coordination = True

        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            CoordinatedController(),
            policy_update_rate=0.5,
        )
        decision = DispatchDecision(("evolution", "surrogate"), "joint", 0.8, 0.2)

        evolution_rate = runner._action_trust_rate(
            AgentAction("evolution", "RestructurePopulation"),
            decision,
        )
        surrogate_rate = runner._action_trust_rate(
            AgentAction("surrogate", "TuneInfillBalance"),
            decision,
        )

        self.assertGreater(evolution_rate, surrogate_rate)

    def test_coordinator_caps_a_track_with_bad_preview_score(self) -> None:
        class CoordinatedController:
            adaptive_coordination = True
            budget_equalization = True

            @staticmethod
            def adjusted_track_score(track: str, score: float) -> float:
                return score

        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
        )
        runner = AdaptiveEvoXRunner(
            algorithm,
            BiObjectiveSphere(),
            CoordinatedController(),
            policy_update_rate=0.5,
        )
        runner._preview_scores = {"surrogate": 0.15}
        decision = DispatchDecision(("evolution", "surrogate"), "joint", 0.2, 0.8)

        surrogate_rate = runner._action_trust_rate(
            AgentAction("surrogate", "TuneInfillBalance"),
            decision,
        )

        self.assertLessEqual(surrogate_rate, 0.10)

    def test_scalar_diagnostic_formula_is_broadcast_to_the_offspring_pool(self) -> None:
        algorithm = BudgetedNSGA2(
            pop_size=4,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=4,
            exact_batch_size=2,
            initial_evaluation_size=4,
            max_true_evaluations=20,
        )
        algorithm.apply_action(
            AgentAction(
                track="evolution",
                skill_id="InventMutationOperator",
                innovation_id="diagnostic_formula_v1",
                innovation_type="operator_synthesis",
                operator_expression="acquisition = (1 - uncertainty_weight) * predicted_improvement + uncertainty_weight * uncertainty",
                novelty_claim="diagnostic-guided acquisition signal",
            )
        )

        StdWorkflow(algorithm, BiObjectiveSphere()).init_step()
        offspring = algorithm._generate_offspring()

        self.assertEqual(tuple(offspring.shape), (4, 3))

    def test_das_dennis_reference_vectors_are_symmetric_across_all_objectives(self) -> None:
        ref = _das_dennis_reference_vectors(4, 50, torch.device("cpu"), torch.float32)

        row_sums = ref.sum(dim=1)
        col_max = ref.amax(dim=0)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4))
        self.assertTrue(torch.allclose(col_max, torch.ones_like(col_max), atol=1e-4))

    def test_init_step_calibrates_surrogate_reliability_with_loo(self) -> None:
        torch.manual_seed(42)
        algorithm = BudgetedNSGA2(
            pop_size=16,
            n_objs=2,
            lb=torch.zeros(3),
            ub=torch.ones(3),
            offspring_pool_size=32,
            exact_batch_size=8,
            initial_evaluation_size=32,
        )
        workflow = StdWorkflow(algorithm, BiObjectiveSphere())
        workflow.init_step()

        exec_alg = workflow.algorithm
        reliability = float(exec_alg.last_rank_reliability.item())
        self.assertNotAlmostEqual(reliability, 0.5, places=3)
        self.assertGreater(reliability, 0.50)


