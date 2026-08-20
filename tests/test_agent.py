"""Agent factory and model resolution — key-free via PydanticAI test models.

Prompt *content* is covered framework-free in test_prompts.py; calculator
correctness/safety in test_tools.py; multi-turn state in test_runner.py.
Here: the agent wiring itself.
"""

from __future__ import annotations

import asyncio

from src.convfinqa.agent.agent import ConversationDeps, build_agent, resolve_model
from src.convfinqa.config import Settings
from src.convfinqa.models.dataset import ConvFinQARecord


def test_resolve_model_passes_provider_string_through() -> None:
    assert resolve_model(Settings(model="anthropic:claude-sonnet-5")) == "anthropic:claude-sonnet-5"
    assert resolve_model(Settings(model="test")) == "test"


def test_resolve_model_builds_openai_compatible_chat_endpoint() -> None:
    # Must be the CHAT COMPLETIONS model class — Responses API 404s on
    # DeepSeek/vLLM/Ollama (see resolve_model).
    try:
        from pydantic_ai.models.openai import OpenAIChatModel as ChatModel
    except ImportError:
        from pydantic_ai.models.openai import OpenAIModel as ChatModel

    model = resolve_model(Settings(model="qwen3:32b", base_url="http://localhost:11434/v1"))
    assert isinstance(model, ChatModel)


class TestOutputModeResolution:
    """DeepSeek thinking mode rejects forced tool_choice -> prompted output."""

    def test_auto_is_tool_for_openai_and_anthropic(self) -> None:
        from src.convfinqa.agent.agent import _resolve_output
        from src.convfinqa.models.outputs import TurnAnswer

        assert _resolve_output(Settings(model="anthropic:claude-sonnet-5")) is TurnAnswer
        assert _resolve_output(Settings(model="openai:gpt-4.1")) is TurnAnswer

    def test_auto_is_prompted_for_deepseek_via_base_url(self) -> None:
        from pydantic_ai import PromptedOutput

        from src.convfinqa.agent.agent import _resolve_output

        out = _resolve_output(Settings(model="deepseek-v4-flash", base_url="https://api.deepseek.com"))
        assert isinstance(out, PromptedOutput)

    def test_auto_is_prompted_for_deepseek_provider_string(self) -> None:
        from pydantic_ai import PromptedOutput

        from src.convfinqa.agent.agent import _resolve_output

        assert isinstance(_resolve_output(Settings(model="deepseek:deepseek-v4-flash")), PromptedOutput)

    def test_explicit_override_wins(self) -> None:
        from pydantic_ai import NativeOutput

        from src.convfinqa.agent.agent import _resolve_output

        out = _resolve_output(Settings(model="deepseek:deepseek-v4-flash", output_mode="native"))
        assert isinstance(out, NativeOutput)

    def test_unknown_mode_raises(self) -> None:
        import pytest

        from src.convfinqa.agent.agent import _resolve_output

        with pytest.raises(ValueError, match="output_mode"):
            _resolve_output(Settings(model="test", output_mode="bogus"))


def test_agent_produces_structured_answer(record: ConvFinQARecord) -> None:
    from pydantic_ai.models.test import TestModel

    from src.convfinqa.data.serialization import document_to_prompt

    agent = build_agent(Settings(model="test"))
    deps = ConversationDeps(document=document_to_prompt(record.doc))
    with agent.override(
        model=TestModel(call_tools=[], custom_output_args={"reasoning": "r", "value": 206588.0, "unit": None})
    ):
        result = asyncio.run(agent.run("net cash 2009?", deps=deps))
    assert result.output.value == 206588.0


def test_boolean_answer_supported(record: ConvFinQARecord) -> None:
    from pydantic_ai.models.test import TestModel

    agent = build_agent(Settings(model="test"))
    deps = ConversationDeps(document="doc text")
    with agent.override(
        model=TestModel(call_tools=[], custom_output_args={"reasoning": "r", "value": True, "unit": None})
    ):
        result = asyncio.run(agent.run("did it increase?", deps=deps))
    assert result.output.value is True
