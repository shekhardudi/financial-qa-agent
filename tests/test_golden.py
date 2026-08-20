"""Golden dataset: determinism, pinned gold, immutability, integrity check."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.convfinqa.evaluation.golden import (
    GoldenIntegrityError,
    build_golden_dataset,
    load_golden,
    save_golden,
)
from tests.test_evaluation import make_records


def build(n_records: int = 30, n: int = 10, seed: int = 42):
    records = make_records(n_records // 2, turns=2) + make_records(n_records // 2, turns=4, type2=True)
    return build_golden_dataset(records, n=n, seed=seed, golden_version="vtest", source_split="dev")


def test_deterministic_for_seed() -> None:
    a, b = build(seed=42), build(seed=42)
    assert [c.record_id for c in a.conversations] == [c.record_id for c in b.conversations]
    assert a.checksum == b.checksum  # created_at differs; content hash must not


def test_gold_values_are_pinned_copies() -> None:
    dataset = build()
    conv = dataset.conversations[0]
    assert conv.turns[0].gold_answer == 1.0
    assert conv.turns[0].gold_program == "1"
    assert conv.num_turns == len(conv.turns)


def test_round_trip_and_integrity(tmp_path: Path) -> None:
    dataset = build()
    path = tmp_path / "golden_dev_vtest.json"
    save_golden(dataset, path)
    loaded = load_golden(path)
    assert loaded.golden_version == "vtest"
    assert loaded.checksum == dataset.checksum


def test_versions_are_immutable(tmp_path: Path) -> None:
    dataset = build()
    path = tmp_path / "golden_dev_vtest.json"
    save_golden(dataset, path)
    with pytest.raises(FileExistsError, match="immutable"):
        save_golden(dataset, path)


def test_tampering_detected(tmp_path: Path) -> None:
    dataset = build()
    path = tmp_path / "golden_dev_vtest.json"
    save_golden(dataset, path)
    # Hand-edit a gold value — exactly the silent corruption the checksum exists for.
    tampered = path.read_text().replace('"gold_answer": 1.0', '"gold_answer": 2.0', 1)
    path.write_text(tampered)
    with pytest.raises(GoldenIntegrityError, match="checksum"):
        load_golden(path)
