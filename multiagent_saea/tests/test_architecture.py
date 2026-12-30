from __future__ import annotations

import unittest


class ArchitectureTests(unittest.TestCase):
    def test_new_subpackages_expose_the_existing_runtime_components(self) -> None:
        from multiagent_saea.agents.backend import RuleBasedBackend
        from multiagent_saea.optimization.nsga2 import BudgetedNSGA2
        from multiagent_saea.runtime.types import AgentAction

        self.assertTrue(callable(RuleBasedBackend))
        self.assertTrue(callable(BudgetedNSGA2))
        self.assertTrue(callable(AgentAction))


