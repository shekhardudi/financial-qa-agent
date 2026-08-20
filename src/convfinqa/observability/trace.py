"""TurnTrace — the per-turn telemetry record.

Collected for every turn; consumed by eval artifacts (cost/latency), error
triage (the model's calculate() calls), and any future trace exporter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.convfinqa.models.outputs import TurnAnswer


@dataclass(frozen=True)
class TurnTrace:
    """Everything one answered turn produced, beyond the answer itself."""

    answer: TurnAnswer
    tool_expressions: list[str]  # every calculate() expression the model ran
    usage: dict[str, int] = field(default_factory=dict)  # tokens + request count
    latency_s: float | None = None
    model: str = ""
    prompt_version: str = ""
