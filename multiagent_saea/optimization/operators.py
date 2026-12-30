"""可验证的演化算子创新与多目标代理采集创新双通道 DSL。

演化子 Agent 与代理子 Agent 均可以提出新的张量公式表达式，执行层只开放白名单变量、
运算符和数学函数，拒绝任意 Python 语句、属性访问、文件操作和未授权函数调用。
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from numbers import Real
import re

import torch


ALLOWED_VARIABLES = {
    "parent",
    "elite",
    "best",
    "pbest",
    "diff",
    "pbest_diff",
    "rand_diff",
    "centroid",
    "opposition",
    "lb",
    "ub",
    "span",
    "rand",
    "randn",
    "cauchy",
    "levy",
    "scale",
    "stagnation",
    "step",
    "coverage_deficit",
    "diversity_deficit",
    "rank_reliability",
    "calibration_error",
    "acquisition_error",
    "hv_improvement",
    "remaining_budget",
    "budget_ratio",
    "uncertainty",
    "predicted_improvement",
    "predicted_value",
    "surrogate_gain",
    "rank_error",
    "elite_direction",
    "mutation_scale",
    "noise",
    "gaussian",
    "uniform",
    "population_mean",
    "parent_diff",
    "exploration_weight",
    "uncertainty_weight",
    "novelty_weight",
    "reference_bias",
    "mutation_probability",
    "crossover_probability",
    "length_scale",
    "elite_fraction",
    "offspring_multiplier",
    "training_window",
    "population_spread",
    "front_pressure",
}

ALLOWED_ACQUISITION_VARIABLES = {
    "tchebycheff",
    "pbi",
    "pred_mean",
    "pred_min",
    "pred_max",
    "ehvi_proxy",
    "uncertainty",
    "disagreement",
    "novelty",
    "angle_diversity",
    "niche_sparsity",
    "rank_reliability",
    "calibration_error",
    "acquisition_error",
    "stagnation",
    "coverage_deficit",
    "diversity_deficit",
    "hv_improvement",
    "remaining_budget",
    "budget_ratio",
    "exploration_weight",
    "uncertainty_weight",
    "novelty_weight",
    "reference_bias",
    "predicted_improvement",
    "predicted_value",
    "rank_error",
}

ALLOWED_FUNCTIONS = {
    "abs",
    "tanh",
    "sin",
    "cos",
    "exp",
    "sqrt",
    "log",
    "clip",
    "blend",
    "minimum",
    "maximum",
    "sigmoid",
    "relu",
}
ALLOWED_BINARY_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
MAX_EXPRESSION_LENGTH = 512
_ASSIGNMENT_PREFIX = re.compile(
    r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*(?!=)(.+?)\s*$",
    re.DOTALL,
)


class _ExpressionValidator(ast.NodeVisitor):
    def __init__(
        self,
        allowed_variables: set[str] | frozenset[str] = ALLOWED_VARIABLES,
        label: str = "operator expression",
    ) -> None:
        self.allowed_variables = allowed_variables
        self.label = label

    def visit_Expression(self, node: ast.Expression) -> None:
        self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not isinstance(node.op, ALLOWED_BINARY_OPERATORS):
            raise ValueError(f"{self.label} contains an unsupported binary operator")
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError(f"{self.label} contains an unsupported unary operator")
        self.visit(node.operand)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise ValueError(f"{self.label} calls an unavailable function")
        if node.keywords:
            raise ValueError(f"{self.label} does not allow keyword arguments")
        for argument in node.args:
            self.visit(argument)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self.allowed_variables:
            raise ValueError(f"{self.label} uses an unavailable variable: {node.id}")

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise ValueError(f"{self.label} constants must be numeric")

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.Load,)):
            return
        raise ValueError(f"{self.label} contains an unsupported AST node: {type(node).__name__}")


def normalize_operator_expression(expression: str) -> str:
    """把模型常见的公式包装规范化为纯右值表达式。"""

    normalized = str(expression).strip()
    if normalized.startswith("```") and normalized.endswith("```"):
        lines = normalized.splitlines()
        if len(lines) >= 2:
            normalized = "\n".join(lines[1:-1]).strip()
    assignment = _ASSIGNMENT_PREFIX.match(normalized)
    if assignment:
        normalized = assignment.group(1).strip()
    return normalized


def _validate_expression(
    expression: str,
    allowed_variables: set[str] | frozenset[str],
    label: str,
) -> str:
    expression = normalize_operator_expression(expression)
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"{label} must be non-empty and at most 512 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"{label} has invalid syntax") from exc
    _ExpressionValidator(allowed_variables=allowed_variables, label=label).visit(tree)
    return expression


def validate_operator_expression(expression: str) -> str:
    """验证并返回一个可执行的演化算子公式表达式。"""

    return _validate_expression(expression, ALLOWED_VARIABLES, "operator expression")


def validate_acquisition_expression(expression: str) -> str:
    """验证并返回一个可执行的多目标代理采集函数表达式。"""

    return _validate_expression(expression, ALLOWED_ACQUISITION_VARIABLES, "acquisition expression")


def _to_tensor(value: object, reference: torch.Tensor) -> object:
    """将公式中的 Python 数值转换为与候选张量一致的 Tensor。"""

    if isinstance(value, torch.Tensor):
        return value.to(device=reference.device, dtype=reference.dtype)
    if isinstance(value, Real) and not isinstance(value, bool):
        return torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    return value


def _blend(
    first: object,
    second: object,
    weight: object,
    reference: torch.Tensor,
) -> torch.Tensor:
    first_tensor = _to_tensor(first, reference)
    second_tensor = _to_tensor(second, reference)
    weight_tensor = _to_tensor(weight, reference)
    return first_tensor * weight_tensor + second_tensor * (1.0 - weight_tensor)  # type: ignore[operator]


def _evaluate_expression(
    expression: str,
    variables: Mapping[str, object],
    allowed_variables: set[str] | frozenset[str],
    label: str,
) -> torch.Tensor:
    expression = _validate_expression(expression, allowed_variables, label)
    tree = ast.parse(expression, mode="eval")
    referenced = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in allowed_variables
    }
    missing = referenced.difference(variables)
    if missing:
        raise ValueError(f"{label} variables are missing: {sorted(missing)}")
    reference = next(
        (value for value in variables.values() if isinstance(value, torch.Tensor)),
        torch.tensor(0.0),
    )
    tensor_variables = {
        name: _to_tensor(value, reference)
        for name, value in variables.items()
    }
    tensorize = lambda value: _to_tensor(value, reference)

    def scaled_input(value: object, factors: tuple[object, ...]) -> torch.Tensor:
        result = tensorize(value)
        for factor in factors:
            result = result * tensorize(factor)  # type: ignore[operator]
        return result  # type: ignore[return-value]

    def clip_value(value: object, *bounds: object) -> torch.Tensor:
        value_tensor = tensorize(value)
        if not bounds:
            lower, upper = tensorize(-3.0), tensorize(3.0)
        elif len(bounds) == 1:
            bound = tensorize(bounds[0]).abs()  # type: ignore[union-attr]
            lower, upper = -bound, bound
        elif len(bounds) == 2:
            lower, upper = tensorize(bounds[0]), tensorize(bounds[1])
        else:
            raise ValueError("clip accepts value, bound or lower and upper bounds")
        return torch.minimum(torch.maximum(value_tensor, lower), upper)  # type: ignore[arg-type]

    def blend_values(first: object, second: object, weight: object = 0.5) -> torch.Tensor:
        return _blend(first, second, weight, reference)

    def reduce_minimum(first: object, *rest: object) -> torch.Tensor:
        result = tensorize(first)
        for value in rest:
            result = torch.minimum(result, tensorize(value))  # type: ignore[arg-type]
        return result  # type: ignore[return-value]

    def reduce_maximum(first: object, *rest: object) -> torch.Tensor:
        result = tensorize(first)
        for value in rest:
            result = torch.maximum(result, tensorize(value))  # type: ignore[arg-type]
        return result  # type: ignore[return-value]

    functions = {
        "abs": lambda value, *factors: torch.abs(scaled_input(value, factors)),
        "tanh": lambda value, *factors: torch.tanh(scaled_input(value, factors)),
        "sin": lambda value, *factors: torch.sin(scaled_input(value, factors)),
        "cos": lambda value, *factors: torch.cos(scaled_input(value, factors)),
        "exp": lambda value, *factors: torch.exp(scaled_input(value, factors).clamp(-15.0, 15.0)),
        "sqrt": lambda value, *factors: torch.sqrt(scaled_input(value, factors).clamp_min(1e-12)),
        "log": lambda value, *factors: torch.log(scaled_input(value, factors).abs().clamp_min(1e-12)),
        "clip": clip_value,
        "blend": blend_values,
        "minimum": reduce_minimum,
        "maximum": reduce_maximum,
        "sigmoid": lambda value, *factors: torch.sigmoid(scaled_input(value, factors)),
        "relu": lambda value, *factors: torch.relu(scaled_input(value, factors)),
    }
    environment = {**tensor_variables, **functions}
    try:
        result = eval(compile(tree, f"<{label.replace(' ', '-')}>", "eval"), {"__builtins__": {}}, environment)
    except Exception as exc:
        raise ValueError(f"{label} could not be evaluated") from exc
    result = _to_tensor(result, reference)
    if not isinstance(result, torch.Tensor):
        raise ValueError(f"{label} must return a tensor")
    return torch.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6)


def evaluate_operator_expression(expression: str, variables: Mapping[str, object]) -> torch.Tensor:
    """在张量变量上安全执行演化子 Agent 提出的算子公式。"""

    return _evaluate_expression(expression, variables, ALLOWED_VARIABLES, "operator expression")


def evaluate_acquisition_expression(expression: str, variables: Mapping[str, object]) -> torch.Tensor:
    """在张量变量上安全执行代理子 Agent 提出的多目标采集公式。"""

    return _evaluate_expression(
        expression,
        variables,
        ALLOWED_ACQUISITION_VARIABLES,
        "acquisition expression",
    )
