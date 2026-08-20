"""Matcher edge cases — this module must be green before any eval run (docs/03 step 7)."""

from __future__ import annotations

import pytest

from src.convfinqa.evaluation.matcher import answers_match


class TestNumericTolerance:
    def test_exact_match(self) -> None:
        assert answers_match(25587.0, 25587.0).is_match

    def test_within_relative_tolerance(self) -> None:
        assert answers_match(0.1414, 0.14136).is_match

    def test_rounded_display_value(self) -> None:
        # gold 0.14136 vs a model answering the ratio rounded to 3dp
        assert answers_match(0.141, 0.14136).is_match

    def test_outside_tolerance_fails(self) -> None:
        assert not answers_match(0.15, 0.14136).is_match

    def test_wrong_cell_fails(self) -> None:
        assert not answers_match(181001.0, 206588.0).is_match

    def test_near_zero_gold_uses_abs_tol(self) -> None:
        assert answers_match(0.00005, 0.0).is_match


class TestScaleAcceptance:
    def test_percent_form_accepted_and_flagged(self) -> None:
        result = answers_match(14.136, 0.14136)
        assert result.is_match and result.scale_adjusted

    def test_decimal_form_accepted_when_gold_is_percent_scaled(self) -> None:
        result = answers_match(0.14136, 14.136)
        assert result.is_match and result.scale_adjusted

    def test_unscaled_match_not_flagged(self) -> None:
        assert not answers_match(0.14136, 0.14136).scale_adjusted

    def test_thousands_scale_error_never_forgiven(self) -> None:
        # A x1000 magnitude error on a large value must fail.
        assert not answers_match(25587000.0, 25587.0).is_match
        assert not answers_match(25.587, 25587.0).is_match

    def test_x100_on_large_values_never_forgiven(self) -> None:
        # Scale acceptance is restricted to ratio-like magnitudes.
        assert not answers_match(2558700.0, 25587.0).is_match


class TestBooleans:
    def test_bool_vs_yes_string(self) -> None:
        assert answers_match(True, "yes").is_match
        assert answers_match(False, "no").is_match

    def test_bool_mismatch(self) -> None:
        assert not answers_match(True, "no").is_match

    def test_bool_vs_number_fails(self) -> None:
        assert not answers_match(True, 1.0).is_match
        assert not answers_match(1.0, "yes").is_match


@pytest.mark.parametrize("rel_tol,expected", [(0.001, True), (0.005, True), (0.02, True)])
def test_tolerance_is_configurable(rel_tol: float, expected: bool) -> None:
    assert answers_match(0.1414, 0.14136, rel_tol=rel_tol).is_match is expected
