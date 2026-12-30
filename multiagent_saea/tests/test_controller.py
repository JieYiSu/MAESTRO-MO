from __future__ import annotations

import unittest

from multiagent_saea.agents.backend import AgentRequest, RuleBasedBackend
from multiagent_saea.agents.controller import UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.runtime.types import AgentAction, ReliabilitySnapshot


class ControllerTests(unittest.TestCase):
    def test_equalized_budget_generates_and_executes_both_track_slots(self) -> None:
        class CountingBackend:
            def __init__(self) -> None:
                self.requests = []

            def generate(self, request: AgentRequest) -> AgentAction:
                self.requests.append(request)
                skill = "InventMutationOperator" if request.track == "evolution" else "TuneInfillBalance"
                return AgentAction(track=request.track, skill_id=skill)

            def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
                return [self.generate(request) for request in requests]

        backend = CountingBackend()
        controller = UnifiedAgentController(
            backend=backend,
            rag=StateAwareRAG(include_priors=False, enable_online=False),
            budget_equalization=True,
        )
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.0,
            diversity_deficit=0.0,
            coverage_deficit=0.0,
            hv_improvement=0.5,
            remaining_budget=20,
        )

        decision, actions = controller.propose(snapshot)

        self.assertEqual(decision.active_tracks, ("surrogate",))
        self.assertEqual({request.track for request in backend.requests}, {"evolution", "surrogate"})
        self.assertEqual(controller.request_slot_count, 2)
        self.assertEqual({action.track for action in actions}, {"evolution", "surrogate"})

    def test_fixed_coordination_keeps_both_tracks_active(self) -> None:
        controller = UnifiedAgentController(
            backend=RuleBasedBackend(),
            rag=StateAwareRAG(include_priors=False, enable_online=False),
            adaptive_coordination=False,
        )
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.95,
            calibration_error=0.05,
            acquisition_error=0.05,
            stagnation=0.0,
            diversity_deficit=0.0,
            coverage_deficit=0.0,
            hv_improvement=0.5,
            remaining_budget=20,
        )

        decision, actions = controller.propose(snapshot)

        self.assertEqual(decision.reason, "fixed_dual_tracks")
        self.assertEqual(decision.active_tracks, ("evolution", "surrogate"))
        self.assertEqual({action.track for action in actions}, {"evolution", "surrogate"})

    def test_controller_generates_valid_actions_for_active_tracks(self) -> None:
        controller = UnifiedAgentController(
            backend=RuleBasedBackend(),
            rag=StateAwareRAG(),
        )
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.8,
            diversity_deficit=0.8,
            coverage_deficit=0.8,
            hv_improvement=0.0,
            remaining_budget=20,
        )

        decision, actions = controller.propose(snapshot)

        self.assertEqual(decision.active_tracks, ("evolution", "surrogate"))
        self.assertEqual({action.track for action in actions}, {"evolution", "surrogate"})

    def test_controller_uses_second_level_synergy_memory_for_joint_dispatch(self) -> None:
        rag = StateAwareRAG()
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.8,
            diversity_deficit=0.8,
            coverage_deficit=0.8,
            hv_improvement=0.0,
            remaining_budget=20,
        )
        rag.add(
            snapshot,
            AgentAction("evolution", "RestructurePopulation", {"exploration_weight": 0.8}),
            {"hv_gain_per_eval": 0.2},
            score=0.2,
            synergy_key="InventMutationOperator+TuneInfillBalance",
        )
        rag.add(
            snapshot,
            AgentAction("surrogate", "TuneInfillBalance", {"uncertainty_weight": 0.8}),
            {"hv_gain_per_eval": 0.2},
            score=0.2,
            synergy_key="InventMutationOperator+TuneInfillBalance",
        )
        controller = UnifiedAgentController(RuleBasedBackend(), rag)

        _, actions = controller.propose(snapshot)

        self.assertTrue(any(action.skill_id == "SchedulePairedTrial" for action in actions))

    def test_parameter_mode_strips_formula_innovation_from_llm_action(self) -> None:
        class FormulaIgnoringBackend:
            def generate(self, request: AgentRequest) -> AgentAction:
                return AgentAction(
                    track=request.track,
                    skill_id="InventMutationOperator",
                    parameters={"mutation_probability": 0.4},
                    innovation_id="llm_formula_that_must_not_run",
                    innovation_type="operator_synthesis",
                    operator_expression="acquisition = (1 - uncertainty_weight) * predicted_improvement + uncertainty_weight * uncertainty",
                    novelty_claim="formula proposal",
                )

            def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
                return [self.generate(request) for request in requests]

        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.8,
            diversity_deficit=0.8,
            coverage_deficit=0.8,
            hv_improvement=0.0,
            remaining_budget=20,
        )
        controller = UnifiedAgentController(
            backend=FormulaIgnoringBackend(),
            rag=StateAwareRAG(),
            innovation_mode="parameter_tuning",
        )

        _, actions = controller.propose(snapshot)

        self.assertTrue(actions)
        self.assertTrue(all(action.innovation_type == "parameter_tuning" for action in actions))
        self.assertTrue(all(action.operator_expression == "" for action in actions))

    def test_parameter_mode_does_not_call_synergy_arbiter(self) -> None:
        class CountingBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, request: AgentRequest) -> AgentAction:
                self.calls += 1
                skill_id = "RestructurePopulation" if request.track == "evolution" else "TuneInfillBalance"
                return AgentAction(track=request.track, skill_id=skill_id)

            def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
                return [self.generate(request) for request in requests]

        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.8,
            diversity_deficit=0.8,
            coverage_deficit=0.8,
            hv_improvement=0.0,
            remaining_budget=20,
        )
        rag = StateAwareRAG()
        for track, skill_id in (
            ("evolution", "RestructurePopulation"),
            ("surrogate", "TuneInfillBalance"),
        ):
            rag.add(
                snapshot,
                AgentAction(track, skill_id),
                {"hv_gain_per_eval": 0.2},
                score=0.2,
                synergy_key="RestructurePopulation+TuneInfillBalance",
            )
        backend = CountingBackend()
        controller = UnifiedAgentController(
            backend=backend,
            rag=rag,
            innovation_mode="parameter_tuning",
        )

        _, actions = controller.propose(snapshot)

        self.assertEqual(backend.calls, 2)
        self.assertFalse(any(action.skill_id == "SchedulePairedTrial" for action in actions))

    def test_controller_reuses_actions_during_refresh_cooldown(self) -> None:
        class CountingBackend:
            def __init__(self) -> None:
                self.calls = 0

            def generate(self, request: AgentRequest) -> AgentAction:
                self.calls += 1
                return AgentAction(track=request.track, skill_id="TuneInfillBalance")

            def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
                return [self.generate(request) for request in requests]

        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.8,
            acquisition_error=0.8,
            stagnation=0.8,
            diversity_deficit=0.8,
            coverage_deficit=0.8,
            hv_improvement=0.0,
            remaining_budget=20,
        )
        backend = CountingBackend()
        controller = UnifiedAgentController(
            backend=backend,
            rag=StateAwareRAG(include_priors=False),
            innovation_mode="parameter_tuning",
            refresh_period=3,
        )

        _, first_actions = controller.propose(snapshot)
        _, second_actions = controller.propose(snapshot)
        _, third_actions = controller.propose(snapshot)
        _, fourth_actions = controller.propose(snapshot)

        self.assertTrue(first_actions)
        self.assertEqual(second_actions, [])
        self.assertEqual(third_actions, [])
        self.assertTrue(fourth_actions)
        self.assertEqual(backend.calls, 4)

    def test_main_agent_controls_detailed_skill_loading(self) -> None:
        class CapturingBackend:
            def __init__(self) -> None:
                self.requests = []

            def generate(self, request: AgentRequest) -> AgentAction:
                return AgentAction(track=request.track, skill_id="TuneInfillBalance")

            def generate_batch(self, requests: list[AgentRequest]) -> list[AgentAction]:
                self.requests.extend(requests)
                return [self.generate(request) for request in requests]

        snapshot = ReliabilitySnapshot(
            rank_reliability=0.1,
            calibration_error=0.95,
            acquisition_error=0.95,
            stagnation=0.95,
            diversity_deficit=0.95,
            coverage_deficit=0.95,
            hv_improvement=0.0,
            remaining_budget=20,
        )

        parameter_backend = CapturingBackend()
        parameter_controller = UnifiedAgentController(
            backend=parameter_backend,
            rag=StateAwareRAG(include_priors=False),
            innovation_mode="parameter_tuning",
        )
        parameter_controller.propose(snapshot)

        innovation_backend = CapturingBackend()
        innovation_controller = UnifiedAgentController(
            backend=innovation_backend,
            rag=StateAwareRAG(include_priors=False),
            innovation_mode="innovate",
        )
        innovation_controller.propose(snapshot)

        self.assertTrue(parameter_backend.requests)
        self.assertTrue(all(not request.load_skill_details for request in parameter_backend.requests))
        self.assertTrue(innovation_backend.requests)
        self.assertTrue(all(request.load_skill_details for request in innovation_backend.requests))

    def test_rolled_back_trial_is_quarantined_from_strategy_memory(self) -> None:
        rag = StateAwareRAG(include_priors=False)
        controller = UnifiedAgentController(RuleBasedBackend(), rag)
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.8,
            calibration_error=0.2,
            acquisition_error=0.2,
            stagnation=0.4,
            diversity_deficit=0.3,
            coverage_deficit=0.3,
            hv_improvement=0.1,
            remaining_budget=50,
        )
        action = AgentAction(
            track="evolution",
            skill_id="RestructurePopulation",
            parameters={"exploration_weight": 0.8},
        )

        controller.record_actions(
            snapshot,
            [action],
            {
                "hv_gain_per_eval": 0.0,
                "rank_reliability": 0.2,
                "calibration_error": 0.9,
                "acquisition_error": 0.9,
                "trial_gain": -0.2,
                "policy_trial_status": "rolled_back",
            },
        )

        self.assertEqual(len(rag.records), 1)
        self.assertEqual(rag.records[0]["memory_status"], "quarantined")
        self.assertEqual(rag.retrieve(snapshot, track="evolution"), [])

    def test_quality_memory_only_fuses_a_verified_online_strategy(self) -> None:
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.8,
            calibration_error=0.2,
            acquisition_error=0.2,
            stagnation=0.5,
            diversity_deficit=0.3,
            coverage_deficit=0.2,
            hv_improvement=0.1,
            remaining_budget=50,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=snapshot,
            retrieved_cases=(
                {
                    "source": "online",
                    "replay_eligible": True,
                    "retrieval_quality": 0.9,
                    "action": {
                        "innovation_id": "verified_memory_v1",
                        "parameters": {"exploration_weight": 0.9},
                    },
                    "outcome": {
                        "strategy_reward": 0.8,
                        "hypervolume_gain": 0.2,
                        "trial_gain": 0.1,
                    },
                },
            ),
            available_skills=("InventMutationOperator",),
        )
        action = AgentAction(
            track="evolution",
            skill_id="InventMutationOperator",
            parameters={"exploration_weight": 0.3},
            innovation_id="new_operator_v1",
            innovation_type="operator_synthesis",
            operator_expression="parent + scale * diff",
            novelty_claim="new operator",
        ).validated()

        fused = UnifiedAgentController._fuse_quality_memory(action, request)

        self.assertGreater(fused.parameters["exploration_weight"], 0.3)
        self.assertLess(fused.parameters["exploration_weight"], 0.9)
        self.assertEqual(fused.innovation_id, "new_operator_v1")
        self.assertEqual(fused.operator_expression, "parent + scale * diff")

    def test_quality_memory_rejects_a_marginal_short_term_gain(self) -> None:
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.8,
            calibration_error=0.2,
            acquisition_error=0.2,
            stagnation=0.5,
            diversity_deficit=0.3,
            coverage_deficit=0.2,
            hv_improvement=0.1,
            remaining_budget=50,
        )
        request = AgentRequest(
            track="evolution",
            snapshot=snapshot,
            retrieved_cases=(
                {
                    "source": "online",
                    "replay_eligible": True,
                    "retrieval_quality": 0.9,
                    "action": {
                        "innovation_id": "marginal_memory_v1",
                        "parameters": {"exploration_weight": 0.9},
                    },
                    "outcome": {
                        "strategy_reward": 0.8,
                        "hypervolume_gain": 0.002,
                        "trial_gain": 0.002,
                    },
                },
            ),
            available_skills=("InventMutationOperator",),
        )
        action = AgentAction(
            track="evolution",
            skill_id="InventMutationOperator",
            parameters={"exploration_weight": 0.3},
            innovation_id="new_operator_v2",
            innovation_type="operator_synthesis",
            operator_expression="parent + scale * diff",
            novelty_claim="new operator",
        ).validated()

        fused = UnifiedAgentController._fuse_quality_memory(action, request)

        self.assertEqual(fused.parameters["exploration_weight"], 0.3)
        self.assertEqual(fused.evidence_ids, ())

    def test_hierarchical_main_coordinator_and_three_subagents_innovate_algorithm_and_model(self) -> None:
        controller = UnifiedAgentController(
            backend=RuleBasedBackend(),
            rag=StateAwareRAG(),
            budget_equalization=True,
            specialist_tracks=("evolution", "population", "surrogate"),
            use_coordinator_agent=True,
        )
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.35,
            calibration_error=0.65,
            acquisition_error=0.60,
            stagnation=0.55,
            diversity_deficit=0.45,
            coverage_deficit=0.70,
            hv_improvement=0.01,
            remaining_budget=400,
        )

        decision, actions = controller.propose(snapshot)

        self.assertIsNotNone(decision.coordinator_plan)
        self.assertEqual(controller.coordinator_call_count, 1)
        self.assertEqual(controller.request_slot_count, 4)
        self.assertEqual(controller.memory_retrieval_opportunities if hasattr(controller, "memory_retrieval_opportunities") else controller.memory_retrieval_opportunity_count, 4)
        self.assertEqual({action.track for action in actions}, {"evolution", "population", "surrogate"})
        by_track = {action.track: action for action in actions}
        self.assertTrue(by_track["evolution"].operator_expression)
        self.assertIn("selection_strategy", by_track["population"].parameters)
        self.assertIn("surrogate_family", by_track["surrogate"].parameters)
        self.assertTrue(by_track["surrogate"].acquisition_expression)


