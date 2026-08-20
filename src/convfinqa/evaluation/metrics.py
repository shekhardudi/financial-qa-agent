"""Per-turn results, aggregate metrics, and the failure taxonomy."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum


class ErrorCategory(str, Enum):
    """Semi-automatic failure classification (verify a sample manually)."""

    EXTRACTION = "extraction"  # wrong source cell/value selected
    CALCULATION = "calculation"  # right operands, wrong arithmetic
    SCALE = "scale"  # off by x100 / x1000 family
    STATE = "state"  # wrong referent from conversation history
    REFUSAL_FORMAT = "refusal_format"  # no valid TurnAnswer produced
    INFRA = "infra"  # rate limit / transport failure after retries — not a model error
    HARNESS = "harness"  # unexpected exception in our own code — a bug to investigate
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TurnResult:
    """Scored outcome for one turn — the rows of a results artifact."""

    record_id: str
    turn_index: int  # 0-based
    question: str
    predicted: float | bool | None
    gold: float | str
    is_match: bool
    scale_adjusted: bool
    error_category: ErrorCategory | None
    gold_program: str
    reasoning: str | None = None  # the model's own justification, for error analysis
    latency_s: float | None = None
    usage: dict[str, int] | None = None  # tokens summed over the turn's LLM calls


def accuracy_by_turn_position(results: list[TurnResult]) -> dict[int, float]:
    """Turn position -> accuracy (later turns carry longer reference chains)."""
    hits: dict[int, list[bool]] = defaultdict(list)
    for r in results:
        hits[r.turn_index].append(r.is_match)
    return {pos: sum(v) / len(v) for pos, v in sorted(hits.items())}


def conversation_accuracy(results: list[TurnResult]) -> float:
    """Share of conversations with every turn correct."""
    by_record: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_record[r.record_id].append(r.is_match)
    if not by_record:
        return 0.0
    return sum(all(v) for v in by_record.values()) / len(by_record)


def is_lookup_turn(gold_program: str) -> bool:
    """True when the gold program is a bare number selection (no operator)."""
    return "(" not in gold_program


_GOLD_OPERAND_RE = re.compile(r"-?\d+\.?\d*")


def categorize_error(
    predicted: float | bool | None,
    gold: float | str,
    gold_program: str,
    tool_expressions: list[str],
) -> ErrorCategory:
    """Best-effort triage of a failed turn against the gold program.

    Heuristics: no prediction -> REFUSAL_FORMAT; ~x100/x1000 ratio -> SCALE;
    gold operands absent from the model's calculate calls -> EXTRACTION;
    present but wrong result -> CALCULATION. STATE is assigned during manual
    review — it is not reliably detectable automatically.
    """
    if predicted is None:
        return ErrorCategory.REFUSAL_FORMAT
    if isinstance(gold, (int, float)) and isinstance(predicted, (int, float)):
        gold_f, pred_f = float(gold), float(predicted)
        if gold_f != 0 and pred_f != 0:
            ratio = abs(pred_f / gold_f)
            if any(abs(ratio - s) / s < 0.01 for s in (100.0, 1000.0, 0.01, 0.001)):
                return ErrorCategory.SCALE
    gold_operands = set(_GOLD_OPERAND_RE.findall(gold_program))
    if gold_operands:
        used = " ".join(tool_expressions)
        if not any(op in used for op in gold_operands):
            return ErrorCategory.EXTRACTION
        return ErrorCategory.CALCULATION
    return ErrorCategory.UNKNOWN
