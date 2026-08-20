"""Result persistence. JSON artifacts now; the protocol lets SQL drop in later.

Every artifact is self-describing: it embeds the settings snapshot that
produced it (model, prompt version, tolerances, seed), so any two artifacts
are directly comparable and every accuracy delta is attributable.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from src.convfinqa.config import Settings
from src.convfinqa.evaluation.metrics import (
    ErrorCategory,
    TurnResult,
    accuracy_by_turn_position,
    conversation_accuracy,
    is_lookup_turn,
)


class ResultStore(Protocol):
    """Persistence for one evaluation run."""

    def save(
        self,
        results: list[TurnResult],
        settings: Settings,
        metadata: dict[str, Any],
    ) -> str:
        """Persist a run; returns a locator (path / row id)."""
        ...


class JsonResultStore:
    """Writes ``results/<timestamp>_<model>_<prompt>_<scope>.json`` artifacts."""

    def __init__(self, results_dir: Path = Path("results")) -> None:
        self._dir = results_dir

    def save(
        self,
        results: list[TurnResult],
        settings: Settings,
        metadata: dict[str, Any],
    ) -> str:
        """Write one self-describing artifact and return its path."""
        self._dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        scope = metadata.get("golden_version") or metadata.get("split") or "unknown"
        model_slug = settings.model.replace(":", "_").replace("/", "_")
        path = self._dir / f"{timestamp}_{model_slug}_{settings.prompt_version}_{scope}.json"

        matches = [r.is_match for r in results]
        # Infra failures (rate limits after retries) depress accuracy for
        # non-model reasons — report both views so runs stay comparable.
        scored = [r.is_match for r in results if r.error_category is not ErrorCategory.INFRA]
        lookup = [r.is_match for r in results if is_lookup_turn(r.gold_program)]
        compute = [r.is_match for r in results if not is_lookup_turn(r.gold_program)]
        counts = Counter(
            r.error_category.value for r in results if not r.is_match and r.error_category
        )
        # Zero-fill so every artifact reports the full taxonomy — absent
        # categories are a result, not a missing key.
        categories = {c.value: counts.get(c.value, 0) for c in ErrorCategory}

        def ratio(hits: list[bool]) -> float | None:
            return (sum(hits) / len(hits)) if hits else None

        artifact = {
            "config": {
                "model": settings.model,
                "base_url": settings.base_url,
                "output_mode": settings.output_mode,
                "prompt_version": settings.prompt_version,
                "rel_tol": settings.rel_tol,
                "abs_tol": settings.abs_tol,
                "sample_seed": settings.sample_seed,
                "request_limit": settings.request_limit,
                "output_retries": settings.output_retries,
            },
            "metadata": metadata,
            "aggregates": {
                "n_turns": len(results),
                "turn_accuracy": ratio(matches),
                "turn_accuracy_excluding_infra": ratio(scored),
                "conversation_accuracy": conversation_accuracy(results),
                "accuracy_by_turn_position": accuracy_by_turn_position(results),
                "lookup_accuracy": ratio(lookup),
                "compute_accuracy": ratio(compute),
                "error_categories": categories,
                "infra_failures": categories[ErrorCategory.INFRA.value],
                "scale_adjusted_matches": sum(r.scale_adjusted for r in results),
            },
            "turns": [asdict(r) for r in results],
        }
        path.write_text(json.dumps(artifact, indent=2, default=str))
        return str(path)
