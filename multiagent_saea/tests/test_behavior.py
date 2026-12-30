from __future__ import annotations

import unittest

import torch

from multiagent_saea.agents.behavior import BehaviorNoveltyFilter, ProposalBehavior


class BehaviorTests(unittest.TestCase):
    def test_behavior_filter_keeps_high_value_and_diverse_proposals(self) -> None:
        proposals = [
            ProposalBehavior("a", torch.tensor([0.0, 0.0]), expected_gain=0.9),
            ProposalBehavior("b", torch.tensor([0.01, 0.01]), expected_gain=0.8),
            ProposalBehavior("c", torch.tensor([1.0, 1.0]), expected_gain=0.7),
        ]

        selected = BehaviorNoveltyFilter(min_distance=0.2).select(proposals, limit=2)

        self.assertEqual([item.proposal_id for item in selected], ["a", "c"])


