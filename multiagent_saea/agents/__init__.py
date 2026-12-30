"""Agent、Prompt、RAG 与策略协调层。"""

from .backend import (
    AgentBackend,
    AgentRequest,
    OpenAICompatibleBackend,
    RuleBasedBackend,
    normalize_chat_endpoint,
)
from .behavior import BehaviorNoveltyFilter, ProposalBehavior
from .controller import ReliabilityDispatcher, UnifiedAgentController
from .rag import StateAwareRAG

__all__ = [
    "AgentBackend",
    "AgentRequest",
    "BehaviorNoveltyFilter",
    "OpenAICompatibleBackend",
    "ProposalBehavior",
    "ReliabilityDispatcher",
    "RuleBasedBackend",
    "StateAwareRAG",
    "UnifiedAgentController",
    "normalize_chat_endpoint",
]

