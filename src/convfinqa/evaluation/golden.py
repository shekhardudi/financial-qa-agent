"""Golden dataset: a frozen, versioned evaluation set with pinned ground truth.

Every (prompt version x model) comparison must run on byte-identical examples
with byte-identical gold values, so accuracy deltas are attributable to the
thing that changed. The golden file is therefore:

- stratified: drawn with the seeded sampler over (turn bucket, type-II);
- snapshotted: questions AND gold answers are copied in, so a later edit to
  the source dataset cannot silently shift ground truth;
- checksummed: load fails loudly if the file was hand-edited;
- versioned and committed: a new version is a new file, never an edit;
- drawn from TRAIN: train and dev share no source documents, so iterating
  here leaves the dev reporting set untouched.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from src.convfinqa.evaluation.sampler import stratified_sample
from src.convfinqa.models.dataset import ConvFinQARecord


class GoldenTurn(BaseModel):
    """One turn with its pinned ground truth."""

    question: str
    gold_answer: float | str = Field(description="Pinned copy of executed_answers[i]")
    gold_program: str = Field(description="Pinned copy of turn_program[i], for error triage")


class GoldenConversation(BaseModel):
    """One frozen conversation; tags drive result slicing."""

    record_id: str
    turns: list[GoldenTurn]
    has_type2_question: bool
    num_turns: int


class GoldenDataset(BaseModel):
    """The versioned artifact written to data/golden/."""

    golden_version: str
    source_split: str
    seed: int
    created_at: str
    checksum: str = ""  # sha256 over conversations; verified on load
    conversations: list[GoldenConversation]

    def compute_checksum(self) -> str:
        """Deterministic content hash of the conversations payload."""
        payload = json.dumps(
            [c.model_dump() for c in self.conversations], sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class GoldenIntegrityError(ValueError):
    """The golden file's checksum does not match its content."""


def build_golden_dataset(
    records: list[ConvFinQARecord],
    n: int,
    seed: int,
    golden_version: str,
    source_split: str = "train",
) -> GoldenDataset:
    """Freeze a stratified sample of ``records`` into a golden dataset."""
    sampled = stratified_sample(records, n, seed)
    conversations = [
        GoldenConversation(
            record_id=r.id,
            turns=[
                GoldenTurn(
                    question=r.dialogue.conv_questions[i],
                    gold_answer=r.dialogue.executed_answers[i],
                    gold_program=r.dialogue.turn_program[i],
                )
                for i in range(len(r.dialogue.conv_questions))
            ],
            has_type2_question=r.features.has_type2_question,
            num_turns=r.features.num_dialogue_turns,
        )
        for r in sampled
    ]
    dataset = GoldenDataset(
        golden_version=golden_version,
        source_split=source_split,
        seed=seed,
        created_at=datetime.now(timezone.utc).isoformat(),
        conversations=conversations,
    )
    dataset.checksum = dataset.compute_checksum()
    return dataset


def save_golden(dataset: GoldenDataset, path: Path) -> None:
    """Write the artifact; refuses to overwrite (versions are immutable)."""
    if path.exists():
        raise FileExistsError(
            f"{path} exists — golden versions are immutable; bump golden_version and write a new file"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dataset.model_dump_json(indent=2))


def load_golden(path: Path) -> GoldenDataset:
    """Load and integrity-check a golden dataset."""
    dataset = GoldenDataset.model_validate_json(Path(path).read_text())
    if dataset.checksum != dataset.compute_checksum():
        raise GoldenIntegrityError(
            f"{path}: checksum mismatch — the file was modified after creation; "
            "regenerate as a new version instead of editing"
        )
    return dataset
