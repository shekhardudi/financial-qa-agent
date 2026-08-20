"""ContextProvider — the seam between documents and the prompt.

Takes a ``Document`` (pre_text, table, post_text) — the shape a production
system would receive — never the benchmark record with its gold dialogue.
Today the whole document is serialized into the prompt (documents are 1-3K
tokens, so retrieval could only lose information); a retrieval-backed
provider would implement this same protocol.
"""

from __future__ import annotations

from typing import Protocol

from src.convfinqa.data.serialization import document_to_prompt
from src.convfinqa.models.dataset import Document


class ContextProvider(Protocol):
    """Produces the document context injected into the system prompt."""

    def context_for(self, doc: Document) -> str:
        """Return the context text for a conversation over ``doc``."""
        ...


class FullDocumentProvider:
    """Serializes the entire document — the right choice at this scale."""

    def context_for(self, doc: Document) -> str:
        """Return pre_text + markdown table + post_text, labeled."""
        return document_to_prompt(doc)
