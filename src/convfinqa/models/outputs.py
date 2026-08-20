"""Structured output schema for one answered turn."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TurnAnswer(BaseModel):
    """The validated answer to one conversation turn."""

    reasoning: str = Field(
        description="Brief justification naming the exact source values used and how."
    )
    value: float | bool = Field(
        description="The answer: a number in the same units/scale as the source "
        "values (a ratio like 0.141 for percentage-change questions), "
        "or a boolean for yes/no questions."
    )
    unit: str | None = Field(
        default=None,
        description="Optional unit/scale note, e.g. 'percent', 'thousands', '$'.",
    )
