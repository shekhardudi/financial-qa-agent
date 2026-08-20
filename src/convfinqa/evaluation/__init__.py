"""Evaluation: golden dataset, matching, metrics, sampling, runner, storage."""

from src.convfinqa.evaluation.golden import (
    GoldenConversation,
    GoldenDataset,
    GoldenIntegrityError,
    GoldenTurn,
    build_golden_dataset,
    load_golden,
    save_golden,
)
from src.convfinqa.evaluation.matcher import MatchResult, answers_match
from src.convfinqa.evaluation.metrics import (
    ErrorCategory,
    TurnResult,
    accuracy_by_turn_position,
    categorize_error,
    conversation_accuracy,
    is_lookup_turn,
)
from src.convfinqa.evaluation.runner import run_eval
from src.convfinqa.evaluation.sampler import stratified_sample
from src.convfinqa.evaluation.store import JsonResultStore, ResultStore

__all__ = [
    "GoldenConversation",
    "GoldenDataset",
    "GoldenIntegrityError",
    "GoldenTurn",
    "build_golden_dataset",
    "load_golden",
    "save_golden",
    "MatchResult",
    "answers_match",
    "ErrorCategory",
    "TurnResult",
    "accuracy_by_turn_position",
    "categorize_error",
    "conversation_accuracy",
    "is_lookup_turn",
    "run_eval",
    "stratified_sample",
    "JsonResultStore",
    "ResultStore",
]
