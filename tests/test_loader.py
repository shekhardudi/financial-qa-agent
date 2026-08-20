"""Loader validation against a small fixture file (real dataset covered in docs/03 step 1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.convfinqa.data.loader import load_dataset, load_record
from src.convfinqa.models.dataset import ConvFinQARecord


@pytest.fixture()
def dataset_file(tmp_path: Path, record: ConvFinQARecord) -> Path:
    path = tmp_path / "mini.json"
    path.write_text(json.dumps({"train": [record.model_dump()], "dev": []}))
    return path


def test_load_dataset_validates_records(dataset_file: Path) -> None:
    load_dataset.cache_clear()
    dataset = load_dataset(dataset_file)
    assert set(dataset) == {"train", "dev"}
    assert dataset["train"][0].id == "test/record-1"
    assert isinstance(dataset["train"][0], ConvFinQARecord)


def test_load_record_by_id(dataset_file: Path) -> None:
    load_dataset.cache_clear()
    assert load_record("test/record-1", dataset_file).id == "test/record-1"


def test_load_record_missing_id_raises(dataset_file: Path) -> None:
    load_dataset.cache_clear()
    with pytest.raises(KeyError, match="nope"):
        load_record("nope", dataset_file)


def test_malformed_record_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"train": [{"id": "x"}]}))  # missing required fields
    load_dataset.cache_clear()
    with pytest.raises(Exception):
        load_dataset(path)
