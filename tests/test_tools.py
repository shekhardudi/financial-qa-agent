"""Calculator tool: correctness and safety."""

from __future__ import annotations

import pytest

from src.convfinqa.agent.tools import CalculationError, safe_calculate


def test_percentage_change_example() -> None:
    assert safe_calculate("(206588 - 181001) / 181001") == pytest.approx(0.14136, abs=1e-4)


def test_operators_and_precedence() -> None:
    assert safe_calculate("2 + 3 * 4") == 14.0
    assert safe_calculate("(2 + 3) * 4") == 20.0
    assert safe_calculate("2 ** 3") == 8.0
    assert safe_calculate("-5 + 3") == -2.0


def test_negative_financial_values() -> None:
    assert safe_calculate("-14068.0 + 21943") == pytest.approx(7875.0)


@pytest.mark.parametrize(
    "malicious",
    [
        "__import__('os').system('rm -rf /')",
        "open('/etc/passwd')",
        "x + 1",
        "[1,2][0]",
        "(lambda: 1)()",
        "1 if True else 0",
        "1 | 2",
    ],
)
def test_unsafe_expressions_rejected(malicious: str) -> None:
    with pytest.raises(CalculationError):
        safe_calculate(malicious)


def test_division_by_zero_is_calculation_error() -> None:
    with pytest.raises(CalculationError, match="division by zero"):
        safe_calculate("1 / 0")


def test_syntax_error_is_calculation_error() -> None:
    with pytest.raises(CalculationError):
        safe_calculate("2 +")
