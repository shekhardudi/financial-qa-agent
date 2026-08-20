"""The PydanticAI agent: factory, calculator tool, and the context seam."""

from src.convfinqa.agent.agent import ConversationDeps, build_agent, resolve_model
from src.convfinqa.agent.context import ContextProvider, FullDocumentProvider
from src.convfinqa.agent.tools import CalculationError, safe_calculate

__all__ = [
    "ConversationDeps",
    "build_agent",
    "resolve_model",
    "ContextProvider",
    "FullDocumentProvider",
    "CalculationError",
    "safe_calculate",
]
