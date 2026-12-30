"""真实单轨证据与联合证据的检索隔离回归测试。"""

from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.optimization.evidence import TrialArm, compare_arms
from multiagent_saea.runtime.types import AgentAction, PolicyState, ReliabilitySnapshot


STATE = ReliabilitySnapshot(0.8, 0.2, 0.2, 0.3, 0.3, 0.3, 0.05, 400)


def add_case(
    rag: StateAwareRAG,
    track: str,
    trial_id: str,
    *,
    scope: str = "joint",
    coalition_id: str = "pair-0",
    surplus: float = 0.05,
    status: str = "accepted",
    members: int = 2,
    score: float = 0.1,
) -> None:
    skill = "SynthesizeMutation" if track == "evolution" else "TuneInfillBalance"
    rag.add(
        STATE,
        AgentAction(track, skill, innovation_id=f"{track}-{trial_id}"),
        {
            "evidence_scope": scope,
            "evidence_trial": True,
            "evidence_trial_id": trial_id,
            "coalition_id": coalition_id,
            "joint_member_count": members,
            "joint_trial_evaluations": 5,
            "joint_trial_status": status,
            "joint_surplus": surplus,
            "individual_advantage": score,
            "strategy_reward": score,
            "policy_trial_status": "accepted",
            "trial_gain": score,
            "hypervolume_gain": 0.04,
            "rank_reliability": 0.8,
            "calibration_error": 0.2,
            "acquisition_error": 0.2,
        },
        score=score,
        synergy_key="SynthesizeMutation+TuneInfillBalance",
    )


class EvidenceMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rag = StateAwareRAG(include_priors=False)

    def test_individual_records_never_form_joint_memory(self) -> None:
        add_case(self.rag, "evolution", "trial-a", scope="individual")
        add_case(self.rag, "surrogate", "trial-a", scope="individual")

        self.assertEqual(len(self.rag.retrieve(STATE, track="evolution")), 1)
        self.assertEqual(self.rag.retrieve_coordinated(STATE), [])
        self.assertEqual(self.rag.retrieve_synergy(STATE, ["SynthesizeMutation", "TuneInfillBalance"]), [])

    def test_different_trials_never_form_a_joint_group(self) -> None:
        add_case(self.rag, "evolution", "trial-a")
        add_case(self.rag, "surrogate", "trial-b")

        self.assertEqual(self.rag.retrieve_coordinated(STATE), [])
        self.assertEqual(self.rag.retrieve_synergy(STATE, ["SynthesizeMutation", "TuneInfillBalance"]), [])

    def test_different_coalitions_in_one_trial_are_separate(self) -> None:
        add_case(self.rag, "evolution", "trial-a", coalition_id="coalition-a")
        add_case(self.rag, "surrogate", "trial-a", coalition_id="coalition-b")

        self.assertEqual(self.rag.retrieve_coordinated(STATE), [])

    def test_verified_joint_group_is_retrieved_together(self) -> None:
        add_case(self.rag, "evolution", "trial-a")
        add_case(self.rag, "surrogate", "trial-a")

        records = self.rag.retrieve_coordinated(STATE)

        self.assertEqual(len(records), 2)
        self.assertEqual({record["trial_id"] for record in records}, {"trial-a"})
        self.assertTrue(all(record["retrieval_scope"] == "joint" for record in records))
        self.assertEqual(len(self.rag.retrieve_synergy(STATE, ["SynthesizeMutation", "TuneInfillBalance"])), 2)

    def test_negative_joint_surplus_cannot_be_replayed(self) -> None:
        for track in ("evolution", "surrogate"):
            add_case(self.rag, track, "trial-a", surplus=-0.01, score=0.2)

        self.assertEqual(self.rag.retrieve_coordinated(STATE), [])

    def test_rejected_coalition_cannot_use_positive_individual_status(self) -> None:
        for track in ("evolution", "surrogate"):
            add_case(self.rag, track, "trial-a", status="rejected")

        self.assertEqual(self.rag.retrieve_coordinated(STATE), [])

    def test_incomplete_high_quality_group_does_not_consume_top_k(self) -> None:
        add_case(self.rag, "evolution", "incomplete", score=0.8)
        add_case(self.rag, "evolution", "complete", score=0.1)
        add_case(self.rag, "surrogate", "complete", score=0.1)

        records = self.rag.retrieve_coordinated(STATE, top_k=1)

        self.assertEqual(len(records), 2)
        self.assertEqual({record["trial_id"] for record in records}, {"complete"})

    def test_memory_recency_depends_on_evaluations(self) -> None:
        add_case(self.rag, "evolution", "trial-a", scope="individual")
        record = self.rag.records[0]
        query = replace(STATE, remaining_budget=200).as_dict()
        with patch("multiagent_saea.agents.rag.time.time", return_value=1.0):
            early = self.rag._quality_score(record, query, "evolution")
        with patch("multiagent_saea.agents.rag.time.time", return_value=10**12):
            late = self.rag._quality_score(record, query, "evolution")

        self.assertEqual(early, late)

    def test_unknown_track_has_no_fallback_to_other_tracks(self) -> None:
        add_case(self.rag, "evolution", "trial-a", scope="individual")

        self.assertEqual(self.rag.retrieve(STATE, track="surrogate"), [])

    def test_compare_arms_uses_one_frozen_normalization_for_baseline_and_observations(self) -> None:
        arms = [
            TrialArm("control", (), PolicyState()),
            TrialArm("evolution", (0,), PolicyState()),
        ]
        previous = torch.tensor([[10.0, 10.0], [20.0, 20.0]])
        observations = torch.tensor([[20.0, 20.0], [19.0, 19.0], [9.0, 9.0], [8.0, 8.0]])

        result = compare_arms(arms, previous, observations, (2, 2))

        self.assertGreater(result.individual[0].advantage, 0.0)
        self.assertEqual(result.winner.name, "evolution")

    def test_compare_arms_reports_equal_prefixes_for_unequal_batch_splits(self) -> None:
        arms = [
            TrialArm("control", (), PolicyState()),
            TrialArm("evolution", (0,), PolicyState()),
        ]
        previous = torch.rand((8, 2))
        observations = torch.rand((7, 2))

        result = compare_arms(arms, previous, observations, (3, 4))

        self.assertTrue(all(item.evaluations == 3 for item in result.arms))


if __name__ == "__main__":
    unittest.main()
