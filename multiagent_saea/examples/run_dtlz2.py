"""在 EvoX 的 DTLZ2 上运行主-从多智能体异构代理辅助多目标进化优化示例。"""

from __future__ import annotations

import torch

from evox.problems.numerical import DTLZ2

from multiagent_saea.agents.backend import OpenAICompatibleBackend, RuleBasedBackend
from multiagent_saea.agents.controller import UnifiedAgentController
from multiagent_saea.agents.rag import StateAwareRAG
from multiagent_saea.optimization.nsga2 import BudgetedNSGA2
from multiagent_saea.runtime.config import load_project_env
from multiagent_saea.runtime.types import SPECIALIST_TRACKS
from multiagent_saea.runtime.workflow import AdaptiveEvoXRunner


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_default_device(device)

    problem = DTLZ2(d=12, m=3)
    lower = torch.zeros(12, device=device)
    upper = torch.ones(12, device=device)
    algorithm = BudgetedNSGA2(
        pop_size=48,
        n_objs=3,
        lb=lower,
        ub=upper,
        offspring_pool_size=144,
        exact_batch_size=12,
        max_true_evaluations=600,
        selection_mode="adaptive_nsga3",
    )

    env_values = load_project_env()
    if env_values.get("LLM_ENDPOINT") and env_values.get("LLM_MODEL") and env_values.get("LLM_API_KEY"):
        backend = OpenAICompatibleBackend.from_env(env_values)
    else:
        backend = RuleBasedBackend()
    controller = UnifiedAgentController(
        backend=backend,
        rag=StateAwareRAG(storage_path="outputs/dtlz2_rag.json"),
        specialist_tracks=SPECIALIST_TRACKS,
        use_coordinator_agent=True,
    )
    runner = AdaptiveEvoXRunner(
        algorithm=algorithm,
        problem=problem,
        controller=controller,
        dispatch_interval=48,
        device=device,
    )

    logs = runner.run(steps=40)
    print(f"device={device}")
    print(f"true_evaluations={int(algorithm.true_eval_count.item())}")
    print(f"dispatches={len(logs)}")
    print(f"final_policy={algorithm.policy_state.as_dict()}")


if __name__ == "__main__":
    main()
