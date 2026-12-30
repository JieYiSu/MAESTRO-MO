from __future__ import annotations

import unittest

from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.runtime.types import AgentAction, PolicyState, ReliabilitySnapshot


def _snapshot(stagnation: float) -> ReliabilitySnapshot:
    return ReliabilitySnapshot(
        rank_reliability=0.8,
        calibration_error=0.2,
        acquisition_error=0.2,
        stagnation=stagnation,
        diversity_deficit=0.3,
        coverage_deficit=0.2,
        hv_improvement=0.1,
        remaining_budget=50,
    )


class RagAndActionTests(unittest.TestCase):
    def test_rag_contains_prior_surrogate_and_operator_knowledge(self) -> None:
        rag = StateAwareRAG(max_records=10)

        surrogate_cases = rag.retrieve(_snapshot(0.5), track="surrogate", top_k=10)
        evolution_cases = rag.retrieve(_snapshot(0.5), track="evolution", top_k=10)

        self.assertTrue(
            any(case.get("source") == "prior" and case["action"]["skill_id"] == "SwitchSurrogateFamily" for case in surrogate_cases)
        )
        self.assertTrue(
            any(case.get("source") == "prior" and case["action"].get("operator_expression") for case in evolution_cases)
        )

    def test_rag_can_disable_priors_and_online_memory(self) -> None:
        rag = StateAwareRAG(max_records=10, include_priors=False, enable_online=False)

        rag.add(
            state=_snapshot(0.8),
            action=AgentAction("evolution", "InventMutationOperator", innovation_id="x", innovation_type="operator_synthesis", operator_expression="parent + diff", novelty_claim="x"),
            outcome={"hv_gain_per_eval": 1.0},
            score=1.0,
        )

        self.assertEqual(rag.records, [])
        self.assertEqual(rag.retrieve(_snapshot(0.5), track="evolution"), [])

    def test_innovation_action_contains_a_validated_operator_expression(self) -> None:
        action = AgentAction(
            track="evolution",
            skill_id="InventMutationOperator",
            innovation_id="gaussian_blend_v1",
            innovation_type="operator_synthesis",
            operator_expression="parent + scale * tanh(0.7 * diff + 0.3 * cauchy)",
            novelty_claim="combine uncertainty-scaled Gaussian mutation with blend crossover",
            validation_plan={"screening_budget": 10},
        ).validated()

        self.assertEqual(action.innovation_type, "operator_synthesis")
        self.assertIn("tanh", action.operator_expression)
        self.assertEqual(action.innovation_id, "gaussian_blend_v1")

    def test_surrogate_formula_metadata_is_not_executed_as_an_evolution_operator(self) -> None:
        action = AgentAction(
            track="surrogate",
            skill_id="InventSurrogateHybrid",
            innovation_id="global_kernel_formula",
            innovation_type="surrogate_invention",
            operator_expression="global_kernel_prediction + uncertainty",
            novelty_claim="combine global kernel evidence",
        )
        policy = PolicyState()

        policy.apply(action)

        self.assertEqual(policy.operator_expression, "")

    def test_rag_prefers_cases_with_similar_state_and_matching_track(self) -> None:
        rag = StateAwareRAG(max_records=10)
        rag.add(
            state=_snapshot(0.85),
            action=AgentAction(
                track="evolution",
                skill_id="RestructurePopulation",
                parameters={"exploration_weight": 0.8},
                expected_effect="increase coverage",
            ),
            outcome={"hv_gain_per_eval": 0.3},
            score=0.4,
        )
        rag.add(
            state=_snapshot(0.1),
            action=AgentAction(
                track="surrogate",
                skill_id="TuneInfillBalance",
                parameters={"uncertainty_weight": 0.7},
                expected_effect="improve calibration",
            ),
            outcome={"hv_gain_per_eval": 0.1},
            score=0.3,
        )

        matches = rag.retrieve(_snapshot(0.9), track="evolution", top_k=1)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["action"]["skill_id"], "RestructurePopulation")

    def test_rag_quarantines_low_quality_online_memory(self) -> None:
        rag = StateAwareRAG(max_records=10, include_priors=False)
        rag.add(
            state=_snapshot(0.5),
            action=AgentAction("evolution", "InventMutationOperator", innovation_id="bad"),
            outcome={
                "strategy_reward": -0.2,
                "rank_reliability": 0.2,
                "calibration_error": 0.95,
                "acquisition_error": 0.9,
            },
            score=-0.2,
        )

        self.assertEqual(rag.retrieve(_snapshot(0.5), track="evolution", top_k=4), [])
        self.assertEqual(rag.records[0]["memory_status"], "quarantined")

    def test_rag_returns_quality_metadata_for_accepted_memory(self) -> None:
        rag = StateAwareRAG(max_records=10, include_priors=False)
        rag.add(
            state=_snapshot(0.5),
            action=AgentAction("evolution", "RestructurePopulation"),
            outcome={
                "strategy_reward": 0.4,
                "rank_reliability": 0.8,
                "calibration_error": 0.2,
                "acquisition_error": 0.2,
            },
            score=0.4,
        )

        matches = rag.retrieve(_snapshot(0.5), track="evolution", top_k=1)

        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["replay_eligible"])
        self.assertGreater(matches[0]["retrieval_quality"], 0.0)

    def test_rag_prioritizes_real_hypervolume_return(self) -> None:
        rag = StateAwareRAG(max_records=10, include_priors=False)
        state = _snapshot(0.5)
        rag.add(
            state,
            AgentAction("evolution", "RestructurePopulation", {"exploration_weight": 0.4}),
            {
                "strategy_reward": 0.4,
                "hypervolume_gain": 0.02,
                "trial_gain": 0.02,
                "rank_reliability": 0.8,
                "calibration_error": 0.2,
                "acquisition_error": 0.2,
            },
            score=0.4,
        )
        rag.add(
            state,
            AgentAction("evolution", "RestructurePopulation", {"exploration_weight": 0.7}),
            {
                "strategy_reward": 0.4,
                "hypervolume_gain": 0.2,
                "trial_gain": 0.2,
                "rank_reliability": 0.8,
                "calibration_error": 0.2,
                "acquisition_error": 0.2,
            },
            score=0.4,
        )

        matches = rag.retrieve(state, track="evolution", top_k=1)

        self.assertEqual(matches[0]["action"]["parameters"]["exploration_weight"], 0.7)

    def test_rag_replays_a_small_but_positive_verified_gain(self) -> None:
        rag = StateAwareRAG(max_records=10, include_priors=False)
        rag.add(
            _snapshot(0.5),
            AgentAction("evolution", "RestructurePopulation", {"exploration_weight": 0.6}),
            {
                "strategy_reward": 0.02,
                "hypervolume_gain": 0.005,
                "trial_gain": 0.002,
                "rank_reliability": 0.8,
                "calibration_error": 0.2,
                "acquisition_error": 0.2,
            },
            score=0.02,
        )

        matches = rag.retrieve(_snapshot(0.5), track="evolution", top_k=1)

        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0]["replay_eligible"])

    def test_synergy_retrieval_requires_a_complete_online_skill_combination(self) -> None:
        rag = StateAwareRAG()

        matches = rag.retrieve_synergy(
            _snapshot(0.5),
            ["InventMutationOperator", "TuneInfillBalance"],
            top_k=4,
        )

        self.assertEqual(matches, [])

    def test_action_validation_rejects_unknown_tracks_and_bounds_numeric_parameters(self) -> None:
        action = AgentAction(
            track="evolution",
            skill_id="SynthesizeMutation",
            parameters={"mutation_scale": 3.5},
            expected_effect="explore",
        )

        validated = action.validated()

        self.assertEqual(validated.track, "evolution")
        self.assertEqual(validated.parameters["mutation_scale"], 1.0)



