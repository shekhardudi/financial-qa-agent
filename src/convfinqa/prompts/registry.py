"""Versioned system-prompt templates.

One markdown file per version under ``prompts/system/`` (``v1.md``, ``v2.md``,
...). Versions are immutable once a result artifact references them: improving
a prompt means adding a new file, never editing an old one, so any historical
run stays reproducible.

Template contract: exactly one placeholder, ``{document}``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_SYSTEM_DIR = Path(__file__).parent / "system"


class UnknownPromptVersion(KeyError):
    """Requested prompt version has no template file."""


@lru_cache(maxsize=1)
def available_prompt_versions() -> tuple[str, ...]:
    """Sorted version names discovered from prompts/system/*.md."""
    return tuple(sorted(p.stem for p in _SYSTEM_DIR.glob("*.md")))


@lru_cache(maxsize=None)
def load_template(version: str) -> str:
    """Load one template, validating the placeholder contract."""
    path = _SYSTEM_DIR / f"{version}.md"
    if not path.is_file():
        raise UnknownPromptVersion(
            f"prompt version {version!r} not found; available: {available_prompt_versions()}"
        )
    template = path.read_text(encoding="utf-8")
    if "{document}" not in template:
        raise ValueError(f"prompt template {version} is missing the {{document}} placeholder")
    return template


def render_system_prompt(document: str, version: str = "v1") -> str:
    """Render the system prompt with the serialized document injected."""
    return load_template(version).format(document=document)
