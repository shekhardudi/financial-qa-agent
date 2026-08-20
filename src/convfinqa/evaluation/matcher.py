"""Tolerance-aware answer matching — the metric's implementation.

- numeric: |pred - gold| <= max(rel_tol * |gold|, abs_tol), so rounded
  display answers pass while wrong-cell and magnitude errors fail
- percent/decimal duality: gold values mix ratio (0.14136) and percent
  (14.136) conventions, so pred*100 and pred/100 are also accepted — but
  only for ratio-like magnitudes, and every such match is flagged
- booleans and "yes"/"no" gold strings: exact match

Pure and heavily unit-tested before it judges anything: a bug here silently
invalidates every result downstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Scale acceptance only applies when gold could plausibly be a ratio or a
# percent (keeps genuine x100/x1000 errors on large values failing).
_RATIO_BOUND = 10.0


@dataclass(frozen=True)
class MatchResult:
    """Outcome of comparing one predicted answer with gold."""

    is_match: bool
    scale_adjusted: bool = False  # True when only pred*100 or pred/100 matched


def _close(pred: float, gold: float, rel_tol: float, abs_tol: float) -> bool:
    return abs(pred - gold) <= max(rel_tol * abs(gold), abs_tol)


def _as_bool(value: float | bool | str) -> bool | None:
    """Normalize booleans and yes/no strings; None if not boolean-like."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"yes", "true"}:
            return True
        if lowered in {"no", "false"}:
            return False
    return None


def answers_match(
    pred: float | bool,
    gold: float | str,
    rel_tol: float = 0.005,
    abs_tol: float = 1e-4,
) -> MatchResult:
    """Compare a predicted TurnAnswer.value with a gold executed answer."""
    gold_bool = _as_bool(gold)
    pred_bool = _as_bool(pred)
    if gold_bool is not None or pred_bool is not None:
        return MatchResult(is_match=gold_bool is not None and gold_bool == pred_bool)

    if not isinstance(gold, (int, float)) or not isinstance(pred, (int, float)):
        return MatchResult(is_match=False)
    gold_f, pred_f = float(gold), float(pred)
    if math.isnan(gold_f) or math.isnan(pred_f):
        return MatchResult(is_match=False)

    if _close(pred_f, gold_f, rel_tol, abs_tol):
        return MatchResult(is_match=True)

    if abs(gold_f) < _RATIO_BOUND * 100 and min(abs(gold_f), abs(pred_f)) < _RATIO_BOUND:
        for scaled in (pred_f * 100.0, pred_f / 100.0):
            if _close(scaled, gold_f, rel_tol, abs_tol):
                return MatchResult(is_match=True, scale_adjusted=True)

    return MatchResult(is_match=False)
