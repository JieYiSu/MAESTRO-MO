from __future__ import annotations

import unittest

from multiagent_saea.runtime.types import ReliabilitySnapshot
from multiagent_saea.agents.controller import ReliabilityDispatcher


class DispatchTests(unittest.TestCase):
    def test_dispatches_search_track_when_surrogate_is_reliable_but_search_stagnates(self) -> None:
        dispatcher = ReliabilityDispatcher(search_threshold=0.6, surrogate_threshold=0.6)
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.92,
            calibration_error=0.05,
            acquisition_error=0.08,
            stagnation=0.9,
            diversity_deficit=0.8,
            coverage_deficit=0.7,
            hv_improvement=0.01,
            remaining_budget=80,
        )

        decision = dispatcher.decide(snapshot)

        self.assertEqual(decision.active_tracks, ("evolution",))
        self.assertEqual(decision.reason, "search_bottleneck")

    def test_dispatches_surrogate_track_when_acquisition_predictions_are_unreliable(self) -> None:
        dispatcher = ReliabilityDispatcher(search_threshold=0.6, surrogate_threshold=0.6)
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.25,
            calibration_error=0.8,
            acquisition_error=0.9,
            stagnation=0.1,
            diversity_deficit=0.1,
            coverage_deficit=0.1,
            hv_improvement=0.2,
            remaining_budget=80,
        )

        decision = dispatcher.decide(snapshot)

        self.assertEqual(decision.active_tracks, ("surrogate",))
        self.assertEqual(decision.reason, "surrogate_bottleneck")

    def test_dispatches_both_tracks_when_both_diagnostics_are_high(self) -> None:
        dispatcher = ReliabilityDispatcher(search_threshold=0.6, surrogate_threshold=0.6)
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.2,
            calibration_error=0.9,
            acquisition_error=0.9,
            stagnation=0.9,
            diversity_deficit=0.8,
            coverage_deficit=0.9,
            hv_improvement=0.0,
            remaining_budget=80,
        )

        decision = dispatcher.decide(snapshot)

        self.assertEqual(decision.active_tracks, ("evolution", "surrogate"))
        self.assertEqual(decision.reason, "joint_bottleneck")

    def test_uses_base_policy_when_the_search_is_healthy(self) -> None:
        dispatcher = ReliabilityDispatcher(search_threshold=0.6, surrogate_threshold=0.6)
        snapshot = ReliabilitySnapshot(
            rank_reliability=0.9,
            calibration_error=0.05,
            acquisition_error=0.05,
            stagnation=0.0,
            diversity_deficit=0.1,
            coverage_deficit=0.1,
            hv_improvement=0.4,
            remaining_budget=80,
        )

        decision = dispatcher.decide(snapshot)

        self.assertEqual(decision.active_tracks, ())
        self.assertEqual(decision.reason, "continue_base_policy")


