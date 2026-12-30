from __future__ import annotations

import unittest

import torch

from multiagent_saea.optimization.operators import evaluate_operator_expression, validate_operator_expression


class OperatorInnovationTests(unittest.TestCase):
    def test_novel_expression_is_evaluated_on_tensor_variables(self) -> None:
        parent = torch.zeros((4, 3))
        values = evaluate_operator_expression(
            "parent + scale * tanh(0.7 * diff + 0.3 * cauchy)",
            {
                "parent": parent,
                "elite": torch.ones_like(parent),
                "best": torch.ones_like(parent),
                "diff": torch.ones_like(parent),
                "rand": torch.full_like(parent, 0.5),
                "randn": torch.zeros_like(parent),
                "cauchy": torch.zeros_like(parent),
                "levy": torch.zeros_like(parent),
                "scale": torch.tensor(0.5),
                "stagnation": torch.tensor(0.2),
                "step": torch.tensor(1.0),
            },
        )

        self.assertEqual(values.shape, parent.shape)
        self.assertTrue(torch.isfinite(values).all())

    def test_arbitrary_python_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_operator_expression("__import__('os').system('whoami')")

    def test_assignment_prefix_is_normalized_to_a_formula(self) -> None:
        expression = "acquisition = (1 - uncertainty_weight) * predicted_improvement + uncertainty_weight * uncertainty"

        normalized = validate_operator_expression(expression)

        self.assertTrue(normalized.startswith("(1 - uncertainty_weight)"))

    def test_diagnostic_variables_are_available_to_innovated_formulas(self) -> None:
        expression = "parent + scale * tanh(diff + coverage_deficit * randn)"
        variables = {
            "parent": torch.zeros((2, 2)),
            "diff": torch.ones((2, 2)),
            "randn": torch.zeros((2, 2)),
            "scale": torch.tensor(0.5),
            "coverage_deficit": torch.tensor(0.8),
        }

        result = evaluate_operator_expression(expression, variables)

        self.assertEqual(tuple(result.shape), (2, 2))

    def test_policy_variables_are_available_to_innovated_formulas(self) -> None:
        expression = "parent + exploration_weight * diff + uncertainty_weight * randn"
        variables = {
            "parent": torch.zeros((2, 2)),
            "diff": torch.ones((2, 2)),
            "randn": torch.zeros((2, 2)),
            "exploration_weight": torch.tensor(0.4),
            "uncertainty_weight": torch.tensor(0.6),
        }

        result = evaluate_operator_expression(expression, variables)

        self.assertEqual(tuple(result.shape), (2, 2))

    def test_scalar_diagnostics_can_be_used_by_tensor_math_functions(self) -> None:
        expression = "parent + tanh(1 - calibration_error) * sigmoid(uncertainty)"
        variables = {
            "parent": torch.zeros((2, 2)),
            "calibration_error": 0.2,
            "uncertainty": 0.4,
        }

        result = evaluate_operator_expression(expression, variables)

        self.assertEqual(tuple(result.shape), (2, 2))
        self.assertTrue(torch.isfinite(result).all())

    def test_formula_math_wrappers_accept_optional_scale_and_variadic_reduction(self) -> None:
        expression = "clip(tanh(parent, 0.5) + minimum(diff, randn, elite), 0.0, 1.0)"
        variables = {
            "parent": torch.zeros((2, 2)),
            "diff": torch.ones((2, 2)),
            "randn": torch.zeros((2, 2)),
            "elite": torch.ones((2, 2)),
        }

        result = evaluate_operator_expression(expression, variables)

        self.assertEqual(tuple(result.shape), (2, 2))
        self.assertTrue(torch.isfinite(result).all())
