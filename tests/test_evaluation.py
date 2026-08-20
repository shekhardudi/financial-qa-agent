"""Sampler determinism, metrics aggregation, and the JSON result store."""

from __future__ import annotations

from pathlib import Path

from src.convfinqa.config import Settings
from src.convfinqa.evaluation.metrics import (
    TurnResult,
    accuracy_by_turn_position,
    categorize_error,
    conversation_accuracy,
    is_lookup_turn,
)
from src.convfinqa.evaluation.metrics import ErrorCategory
from src.convfinqa.evaluation.sampler import stratified_sample
from src.convfinqa.evaluation.store import JsonResultStore
from src.convfinqa.models.dataset import ConvFinQARecord


def make_records(n: int, turns: int = 3, type2: bool = False) -> list[ConvFinQARecord]:
    return [
        ConvFinQARecord.model_validate(
            {
                "id": f"rec-{turns}t-{'t2' if type2 else 't1'}-{i}",
                "doc": {"pre_text": "", "post_text": "", "table": {"c": {"r": 1.0}}},
                "dialogue": {
                    "conv_questions": ["q"] * turns,
                    "conv_answers": ["1"] * turns,
                    "turn_program": ["1"] * turns,
                    "executed_answers": [1.0] * turns,
                    "qa_split": [type2] * turns,
                },
                "features": {
                    "num_dialogue_turns": turns,
                    "has_type2_question": type2,
                    "has_duplicate_columns": False,
                    "has_non_numeric_values": False,
                },
            }
        )
        for i in range(n)
    ]


class TestSampler:
    def test_deterministic_for_seed(self) -> None:
        records = make_records(40, turns=2) + make_records(60, turns=4)
        a = stratified_sample(records, 10, seed=42)
        b = stratified_sample(records, 10, seed=42)
        assert [r.id for r in a] == [r.id for r in b]

    def test_every_stratum_represented(self) -> None:
        records = make_records(95, turns=3) + make_records(5, turns=6, type2=True)
        sample = stratified_sample(records, 10, seed=1)
        assert any(r.features.has_type2_question for r in sample)

    def test_n_larger_than_population_returns_all(self) -> None:
        records = make_records(5)
        assert len(stratified_sample(records, 50)) == 5


def turn(record_id: str, idx: int, match: bool) -> TurnResult:
    return TurnResult(
        record_id=record_id,
        turn_index=idx,
        question="q",
        predicted=1.0,
        gold=1.0,
        is_match=match,
        scale_adjusted=False,
        error_category=None,
        gold_program="1",
    )


class TestMetrics:
    def test_accuracy_by_turn_position(self) -> None:
        results = [turn("a", 0, True), turn("b", 0, True), turn("a", 1, False), turn("b", 1, True)]
        acc = accuracy_by_turn_position(results)
        assert acc[0] == 1.0 and acc[1] == 0.5

    def test_conversation_accuracy_requires_all_turns(self) -> None:
        results = [turn("a", 0, True), turn("a", 1, False), turn("b", 0, True)]
        assert conversation_accuracy(results) == 0.5

    def test_is_lookup_turn(self) -> None:
        assert is_lookup_turn("206588")
        assert not is_lookup_turn("subtract(206588, 181001)")

    def test_categorize_no_prediction(self) -> None:
        assert categorize_error(None, 1.0, "1", []) is ErrorCategory.REFUSAL_FORMAT

    def test_categorize_scale_error(self) -> None:
        assert categorize_error(1413.6, 14.136, "divide(1,2)", ["1/2"]) is ErrorCategory.SCALE

    def test_categorize_extraction_error(self) -> None:
        category = categorize_error(
            9.0, 25587.0, "subtract(206588, 181001)", tool_expressions=["100 - 91"]
        )
        assert category is ErrorCategory.EXTRACTION


class TestJsonResultStore:
    def test_artifact_is_self_describing(self, tmp_path: Path) -> None:
        import json

        store = JsonResultStore(tmp_path)
        settings = Settings(api_key="test", model="test-model")
        path = store.save([turn("a", 0, True)], settings, metadata={"split": "dev"})

        artifact = json.loads(Path(path).read_text())
        assert artifact["config"]["model"] == "test-model"
        assert artifact["metadata"]["split"] == "dev"
        assert artifact["aggregates"]["turn_accuracy"] == 1.0
        assert len(artifact["turns"]) == 1
