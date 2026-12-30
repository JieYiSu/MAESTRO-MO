from __future__ import annotations

import unittest

import torch

from multiagent_saea.optimization.surrogate import KernelSurrogate


class SurrogateTests(unittest.TestCase):
    def test_kernel_surrogate_returns_predictions_and_uncertainty(self) -> None:
        surrogate = KernelSurrogate(length_scale=0.25)
        x = torch.tensor([[0.0], [1.0]])
        y = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        surrogate.update(x, y)

        mean, uncertainty = surrogate.predict(torch.tensor([[0.0], [0.5], [1.0]]))

        self.assertEqual(mean.shape, (3, 2))
        self.assertEqual(uncertainty.shape, (3,))
        self.assertTrue(torch.allclose(mean[0], y[0], atol=1e-4))
        self.assertTrue(torch.allclose(mean[-1], y[-1], atol=1e-4))
        self.assertGreater(float(uncertainty[1]), float(uncertainty[0]))

    def test_empty_kernel_surrogate_is_uncertain(self) -> None:
        surrogate = KernelSurrogate(length_scale=0.25)

        mean, uncertainty = surrogate.predict(torch.zeros(4, 2))

        self.assertEqual(mean.shape, (4, 1))
        self.assertTrue(torch.all(mean == 0))
        self.assertTrue(torch.all(uncertainty == 1))

    def test_kernel_distance_is_normalized_for_high_dimensional_inputs(self) -> None:
        surrogate = KernelSurrogate(length_scale=0.25)
        x = torch.zeros((2, 50))
        x[1, 0] = 1.0
        y = torch.tensor([[0.0], [1.0]])
        surrogate.update(x, y)

        mean, uncertainty = surrogate.predict(torch.tensor([[0.0] * 50, [0.5] + [0.0] * 49]))

        self.assertLess(float(mean[0, 0]), float(mean[1, 0]))
        self.assertGreater(float(uncertainty[1]), float(uncertainty[0]))

    def test_heterogeneous_surrogate_families_and_loo_cross_validation(self) -> None:
        torch.manual_seed(7)
        x = torch.rand((24, 10))
        y = torch.stack((x[:, :3].sum(dim=1), ((x[:, 3:] - 0.5) ** 2).sum(dim=1)), dim=1)
        query = torch.rand((6, 10))

        for family in ("local_nw", "matern52_gp", "rbf_trend", "ard_local_kernel", "hybrid_gp_trend"):
            surrogate = KernelSurrogate(
                length_scale=0.25,
                surrogate_family=family,
                ard_strength=0.6,
            )
            surrogate.update(x, y)
            mean, uncertainty, disagreement = surrogate.predict(query, return_disagreement=True)
            loo = surrogate.loo_predict()

            self.assertEqual(tuple(mean.shape), (6, 2))
            self.assertEqual(tuple(uncertainty.shape), (6,))
            self.assertEqual(tuple(disagreement.shape), (6,))
            self.assertTrue(torch.isfinite(mean).all())
            self.assertTrue(((uncertainty >= 0.0) & (uncertainty <= 1.0)).all())
            self.assertIsNotNone(loo)
            self.assertEqual(tuple(loo.shape), (24, 2))
            self.assertTrue(torch.isfinite(loo).all())


