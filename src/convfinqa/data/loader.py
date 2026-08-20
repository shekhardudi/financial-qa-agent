"""Load and validate the ConvFinQA dataset JSON into typed records.

Strict on purpose: a record that doesn't match the schema raises instead of
being skipped — a silently dropped record would quietly change every
accuracy number downstream.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from src.convfinqa.models.dataset import ConvFinQARecord

Split = str  # "train" | "dev"


@lru_cache(maxsize=2)
def load_dataset(path: str | Path = "data/convfinqa_dataset.json") -> dict[Split, list[ConvFinQARecord]]:
    """Parse and validate the full dataset, cached by file path.

    Loading ~3.5k records takes a few seconds, so we cache results.
    `maxsize=2` keeps the default dataset path and one test path cached.
    """
    raw = json.loads(Path(path).read_text())
    return {
        split: [ConvFinQARecord.model_validate(rec) for rec in records]
        for split, records in raw.items()
    }


def load_record(record_id: str, path: str | Path = "data/convfinqa_dataset.json") -> ConvFinQARecord:
    """Find a single record by id across splits (used by the chat CLI)."""
    for records in load_dataset(path).values():
        for record in records:
            if record.id == record_id:
                return record
    raise KeyError(f"record id not found in dataset: {record_id!r}")
