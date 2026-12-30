"""实验协议、指标和运行器。"""

from .protocol import (
    ABLATION_VERSION,
    AblationConfig,
    BudgetPlan,
    CORE_ABLATION_VARIANTS,
    CORE_INNOVATIONS,
    DTLZ_PROBLEMS,
    VARIANTS,
    VariantSpec,
    variant_spec,
)
from .runner import run_experiment, run_suite

__all__ = [
    "AblationConfig",
    "ABLATION_VERSION",
    "BudgetPlan",
    "CORE_ABLATION_VARIANTS",
    "CORE_INNOVATIONS",
    "DTLZ_PROBLEMS",
    "VARIANTS",
    "VariantSpec",
    "variant_spec",
    "run_experiment",
    "run_suite",
]

