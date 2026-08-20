"""Safe, exact arithmetic for the `calculate` tool. No eval, ever.

The gold programs across the whole dataset use only add / subtract /
multiply / divide (plus a handful of comparisons and exponents), so numbers,
``+ - * / **`` and parentheses cover the task. Framework-free on purpose:
the PydanticAI tool registration lives in agent.py.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class CalculationError(ValueError):
    """The expression is not valid, not safe, or not computable."""


def _eval_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise CalculationError(f"non-numeric literal: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"operator not allowed: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    # Names, calls, subscripts, comprehensions — everything else is rejected.
    raise CalculationError(f"expression element not allowed: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Evaluate an arithmetic expression: numbers, ``+ - * / **``, parentheses.

    Raises CalculationError for anything else, including division by zero.
    The caller turns errors into a model retry, so they never abort a turn.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid expression: {exc.msg}") from exc
    try:
        return _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise CalculationError("division by zero") from exc
