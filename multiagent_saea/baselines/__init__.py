"""5 个近三年 SOTA 代理辅助多目标进化算法（Python + PyTorch + EvoX）统一入口。"""

from __future__ import annotations

from typing import Any

from .common import BaseSOTASAEA
from .dirhv_ego import DirHVEGOAlgorithm
from .em_saea import EMSAEAAlgorithm
from .llm_saea import LLMSAEAAlgorithm
from .rvmm import RVMMAlgorithm
from .samoea_tl2m import SAMOEATL2MAlgorithm

SOTA_ALGORITHMS = (
    "RVMM",
    "DirHV-EGO",
    "EM-SAEA",
    "SAMOEA-TL2M",
    "LLM-SAEA",
)

_REGISTRY: dict[str, type[BaseSOTASAEA]] = {
    "RVMM": RVMMAlgorithm,
    "DirHV-EGO": DirHVEGOAlgorithm,
    "EM-SAEA": EMSAEAAlgorithm,
    "SAMOEA-TL2M": SAMOEATL2MAlgorithm,
    "LLM-SAEA": LLMSAEAAlgorithm,
}


def create_sota_algorithm(name: str, **kwargs: Any) -> BaseSOTASAEA:
    """按论文标准名称实例化对应的 SOTA 代理辅助多目标算法。"""

    try:
        cls = _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown SOTA algorithm: {name}. Available: {SOTA_ALGORITHMS}") from exc
    return cls(**kwargs)


__all__ = [
    "BaseSOTASAEA",
    "SOTA_ALGORITHMS",
    "RVMMAlgorithm",
    "DirHVEGOAlgorithm",
    "EMSAEAAlgorithm",
    "SAMOEATL2MAlgorithm",
    "LLMSAEAAlgorithm",
    "create_sota_algorithm",
]
