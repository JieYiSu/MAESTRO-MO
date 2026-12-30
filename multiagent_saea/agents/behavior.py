"""策略提案的行为级多样性筛选。

这里借鉴了 SwarmEvolve 的多方向提案思想，但不依赖某个模型是否开放
hidden state。每个策略先在代理模型上廉价试跑，再用候选分布形成行为向量。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProposalBehavior:
    proposal_id: str
    behavior_vector: torch.Tensor
    expected_gain: float


class BehaviorNoveltyFilter:
    """保留预期收益高且行为差异足够大的策略提案。"""

    def __init__(self, min_distance: float = 0.15) -> None:
        if min_distance < 0:
            raise ValueError("min_distance must be non-negative")
        self.min_distance = float(min_distance)

    def select(self, proposals: list[ProposalBehavior], limit: int) -> list[ProposalBehavior]:
        if limit <= 0 or not proposals:
            return []

        ranked = sorted(proposals, key=lambda item: item.expected_gain, reverse=True)
        selected: list[ProposalBehavior] = []
        for proposal in ranked:
            if len(selected) >= limit:
                break
            if not selected:
                selected.append(proposal)
                continue
            distances = [
                torch.linalg.vector_norm(proposal.behavior_vector - kept.behavior_vector).item()
                for kept in selected
            ]
            if min(distances) >= self.min_distance:
                selected.append(proposal)

        # 当所有候选都很相似时，仍然返回达到上限所需的高分提案。
        if len(selected) < min(limit, len(ranked)):
            for proposal in ranked:
                if proposal not in selected:
                    selected.append(proposal)
                if len(selected) >= limit:
                    break
        return selected

