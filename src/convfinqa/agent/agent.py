"""The PydanticAI agent: one agent, one calculator tool, structured output.

The agent is stateless and reusable across conversations, and deliberately
production-shaped: it depends only on the document *text* and a prompt
version — nothing dataset-specific. Everything per-conversation travels in
``ConversationDeps``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic_ai import Agent, ModelRetry, NativeOutput, PromptedOutput, RunContext
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

try:  # current pydantic-ai name
    from pydantic_ai.models.openai import OpenAIChatModel as _ChatModel
except ImportError:  # older releases
    from pydantic_ai.models.openai import OpenAIModel as _ChatModel  # type: ignore[no-redef]

from src.convfinqa.agent.tools import CalculationError, safe_calculate
from src.convfinqa.config import Settings
from src.convfinqa.models.outputs import TurnAnswer
from src.convfinqa.prompts import render_system_prompt


@dataclass
class ConversationDeps:
    """Per-conversation dependencies injected into instructions and tools."""

    document: str  # serialized document text (built once per conversation)
    prompt_version: str = "v1"
    # Per-turn scratch: the runner resets this before each ask() and reads
    # it into the TurnTrace afterwards.
    tool_expressions: list[str] = field(default_factory=list)


def resolve_model(settings: Settings) -> object:
    """Map settings to a PydanticAI model.

    Default: pass the ``provider:model`` string through ("anthropic:...",
    "openai:...", "test"). With ``base_url`` set: any OpenAI-compatible
    endpoint (vLLM, Ollama, DeepSeek) — these serve the Chat Completions
    API, so the Responses-API model class would 404 on them.
    """
    if settings.base_url is None:
        return settings.model
    return _ChatModel(
        settings.model,
        provider=OpenAIProvider(base_url=settings.base_url, api_key=settings.api_key or "unused"),
    )


def _targets_deepseek(settings: Settings) -> bool:
    """True when requests will land on DeepSeek (provider string or endpoint)."""
    return "deepseek" in settings.model.lower() or "deepseek" in (settings.base_url or "").lower()


def _resolve_output(settings: Settings) -> object:
    """Pick how the structured TurnAnswer is obtained from the model.

    - "tool": PydanticAI's tool-based output. Highest fidelity, but requires
      the provider to support a forced tool_choice — OpenAI and Anthropic do.
    - "prompted": schema in the prompt, reply parsed and validated. Works on
      any endpoint; the auto default for DeepSeek, whose thinking mode
      rejects forced tool_choice.
    - "native": provider-side json_schema response format (OpenAI, vLLM).
    """
    mode = settings.output_mode
    if mode == "auto":
        mode = "prompted" if _targets_deepseek(settings) else "tool"
    if mode == "tool":
        return TurnAnswer
    if mode == "native":
        return NativeOutput(TurnAnswer)
    if mode == "prompted":
        return PromptedOutput(TurnAnswer)
    raise ValueError(f"unknown output_mode: {settings.output_mode!r}")


def build_agent(settings: Settings) -> Agent[ConversationDeps, TurnAnswer]:
    """Construct the ConvFinQA agent. Build once, reuse across conversations."""
    agent: Agent[ConversationDeps, TurnAnswer] = Agent(
        resolve_model(settings),
        deps_type=ConversationDeps,
        output_type=_resolve_output(settings),
        retries=settings.output_retries,
        # A stalled request now raises instead of hanging forever, so the
        # turn-level retry/backoff in resilience.py actually gets a chance to run.
        model_settings=ModelSettings(timeout=settings.request_timeout_s),
    )

    @agent.instructions
    def system_prompt(ctx: RunContext[ConversationDeps]) -> str:
        """Versioned system prompt with the document injected."""
        return render_system_prompt(ctx.deps.document, version=ctx.deps.prompt_version)

    @agent.tool
    def calculate(ctx: RunContext[ConversationDeps], expression: str) -> str:
        """Evaluate an arithmetic expression exactly. Use this for ALL
        arithmetic — never compute numbers mentally.
        Example: (206588 - 181001) / 181001

        Args:
            expression: arithmetic using numbers, + - * / ** and parentheses.
        """
        ctx.deps.tool_expressions.append(expression)
        try:
            return str(safe_calculate(expression))
        except CalculationError as exc:
            # Send the error back so the model corrects its expression
            # instead of the turn dying.
            raise ModelRetry(f"calculation failed: {exc}") from exc

    return agent
