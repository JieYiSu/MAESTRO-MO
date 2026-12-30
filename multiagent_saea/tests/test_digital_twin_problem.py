from __future__ import annotations

import unittest

import torch

from multiagent_saea.optimization.digital_twin import DigitalTwinProblem


class DigitalTwinProblemTests(unittest.TestCase):
    def test_wraps_a_batched_or_single_candidate_simulator(self) -> None:
        def simulator(parameters):
            vector = torch.as_tensor(parameters, dtype=torch.float32)
            return torch.stack((vector.square().sum(), (vector - 0.5).square().sum()))

        problem = DigitalTwinProblem(simulator=simulator, device="cpu")
        result = problem.evaluate(torch.tensor([[0.0, 0.0], [0.5, 0.5]]))

        self.assertEqual(tuple(result.shape), (2, 2))
        self.assertTrue(torch.allclose(result[1], torch.tensor([0.5, 0.0])))


