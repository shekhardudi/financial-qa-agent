"""Shared fixtures and PydanticAI test-model helpers.

No test in this suite needs an API key or network access: agents run against
PydanticAI's TestModel / FunctionModel (installed with pydantic-ai in
docs/03 step 0).

NOTE(impl): FunctionModel/ToolCallPart shapes below follow the PydanticAI
testing docs; verify against the installed version on the first pytest run.
"""

from __future__ import annotations

import pytest

from src.convfinqa.models.dataset import ConvFinQARecord


@pytest.fixture()
def record() -> ConvFinQARecord:
    """A miniature of the real Single_JKHY/2009/page_28.pdf-3 record."""
    return ConvFinQARecord.model_validate(
        {
            "id": "test/record-1",
            "doc": {
                "pre_text": "the following table summarizes net cash from operating activities .",
                "post_text": "cash provided by operations increased $ 25587 .",
                "table": {
                    "2009": {"net income": 103102.0, "net cash from operating activities": 206588.0},
                    "2008": {"net income": 104222.0, "net cash from operating activities": 181001.0},
                },
            },
            "dialogue": {
                "conv_questions": [
                    "what is the net cash from operating activities in 2009?",
                    "what is the difference between 2009 and 2008?",
                ],
                "conv_answers": ["206588", "25587"],
                "turn_program": ["206588", "subtract(206588, 181001)"],
                "executed_answers": [206588.0, 25587.0],
                "qa_split": [False, False],
            },
            "features": {
                "num_dialogue_turns": 2,
                "has_type2_question": False,
                "has_duplicate_columns": False,
                "has_non_numeric_values": False,
            },
        }
    )


def scripted_model(values: list[float | bool]):
    """A FunctionModel that returns the next scripted TurnAnswer per request,
    plus the list of raw request-message batches it saw (for state assertions).
    """
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    remaining = list(values)
    captured: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        captured.append(list(messages))
        value = remaining.pop(0)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="final_result",
                    args={"reasoning": "scripted", "value": value, "unit": None},
                )
            ]
        )

    return FunctionModel(respond), captured
