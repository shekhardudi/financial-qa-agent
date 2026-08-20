"""ConversationRunner — the single owner of multi-turn state.

One append-only message history per conversation: prior questions and answers
stay verbatim, nothing is summarized or rebuilt, so follow-ups like "that
value" or "the difference" always resolve against the full context. Each turn
passes the history to the agent and stores the updated history back.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from pydantic_ai.usage import UsageLimits

from src.convfinqa.agent.agent import ConversationDeps, build_agent
from src.convfinqa.agent.context import ContextProvider, FullDocumentProvider
from src.convfinqa.config import Settings
from src.convfinqa.models.dataset import Document
from src.convfinqa.models.outputs import TurnAnswer
from src.convfinqa.observability.logging import get_logger
from src.convfinqa.observability.trace import TurnTrace

if TYPE_CHECKING:
    from pydantic_ai import Agent
    from pydantic_ai.messages import ModelMessage

logger = get_logger(__name__)


class ConversationRunner:
    """Holds the message history for one conversation over one document.

    Takes a plain ``Document`` plus an id. The agent is
    stateless and shared (build once, pass to many runners); everything
    conversation-specific lives here and in the per-turn deps.
    """

    def __init__(
        self,
        doc: Document,
        doc_id: str,
        settings: Settings,
        agent: "Agent[ConversationDeps, TurnAnswer] | None" = None,
        context_provider: ContextProvider | None = None,
    ) -> None:
        self.doc_id = doc_id
        self._settings = settings
        self._agent = agent if agent is not None else build_agent(settings)
        # Serialize the document once per conversation, not once per turn.
        provider = context_provider or FullDocumentProvider()
        self._document = provider.context_for(doc)
        self._history: list[ModelMessage] = []
        self.answers: list[TurnAnswer] = []
        self.traces: list[TurnTrace] = []

    @property
    def history(self) -> "list[ModelMessage]":
        """Copy of the conversation history; only ``ask`` mutates the original."""
        return list(self._history)

    async def ask(self, question: str) -> TurnAnswer:
        """Answer one user turn, carrying the full prior context.

        A failed run leaves history/answers untouched, so callers may safely
        retry the same turn.
        """
        deps = ConversationDeps(
            document=self._document,
            prompt_version=self._settings.prompt_version,
        )
        started = time.perf_counter()
        result = await self._agent.run(
            question,
            deps=deps,
            message_history=self._history,
            # Hard cap on LLM round-trips per turn: a runaway tool loop
            # raises UsageLimitExceeded instead of burning budget.
            usage_limits=UsageLimits(request_limit=self._settings.request_limit),
        )
        latency = round(time.perf_counter() - started, 3)

        self._history = result.all_messages()
        answer: TurnAnswer = result.output
        trace = TurnTrace(
            answer=answer,
            tool_expressions=list(deps.tool_expressions),
            usage=_usage_dict(result.usage),
            latency_s=latency,
            model=self._settings.model,
            prompt_version=self._settings.prompt_version,
        )
        self.answers.append(answer)
        self.traces.append(trace)
        logger.debug(
            "turn answered doc=%s turn=%d value=%r latency=%.2fs",
            self.doc_id, len(self.answers) - 1, answer.value, latency,
        )
        return answer


def _usage_dict(usage: Any) -> dict[str, int]:
    """PydanticAI usage object -> plain dict of its integer fields."""
    raw = vars(usage) if not isinstance(usage, dict) else usage
    return {k: v for k, v in raw.items() if isinstance(v, int)}
