"""Dataset record schemas, mirroring the dataset card (dataset.md)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A financial document: narrative text surrounding one data table."""

    pre_text: str = Field(description="Text before the table in the document")
    post_text: str = Field(description="Text after the table in the document")
    table: dict[str, dict[str, float | str | int]] = Field(
        description="Table as {column_header: {row_label: value}}; "
        "column headers are usually periods/years"
    )


class Dialogue(BaseModel):
    """The gold conversation over the document."""

    conv_questions: list[str] = Field(description="Question per turn")
    conv_answers: list[str] = Field(description="Human-formatted answer per turn (display only)")
    turn_program: list[str] = Field(description="Gold DSL program per turn (used for error analysis only)")
    executed_answers: list[float | str] = Field(
        description="Gold execution results per turn — the evaluation labels; "
        "strings only for yes/no answers"
    )
    qa_split: list[bool] = Field(
        description="Source FinQA question per turn (True = second question; all False for Type I)"
    )


class Features(BaseModel):
    """Precomputed record flags, used for stratified sampling and result slices."""

    num_dialogue_turns: int
    has_type2_question: bool
    has_duplicate_columns: bool
    has_non_numeric_values: bool


class ConvFinQARecord(BaseModel):
    """One conversation instance: a document plus its gold dialogue."""

    id: str
    doc: Document
    dialogue: Dialogue
    features: Features
