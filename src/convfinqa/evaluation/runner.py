"""Eval runner: golden set (or split sample) -> run conversations -> score -> persist.

Prompt/model comparison is env-var driven — one artifact per cell:

    PROMPT_VERSION=v2 MODEL=... uv run main eval --golden

Full-split runs (``--full``) are for final reported numbers; never iterate
prompts against them.
"""

from __future__ import annotations

import asyncio
import time

from src.convfinqa.agent.agent import build_agent
from src.convfinqa.config import Settings
from src.convfinqa.conversation.runner import ConversationRunner
from src.convfinqa.data.loader import load_dataset
from src.convfinqa.evaluation.golden import GoldenDataset, GoldenTurn, load_golden
from src.convfinqa.evaluation.matcher import answers_match
from src.convfinqa.evaluation.metrics import ErrorCategory, TurnResult, categorize_error
from src.convfinqa.evaluation.sampler import stratified_sample
from src.convfinqa.evaluation.store import JsonResultStore, ResultStore
from src.convfinqa.models.dataset import ConvFinQARecord
from src.convfinqa.observability.logging import get_logger
from src.convfinqa.resilience import EXPECTED_FAILURES, is_retryable, with_backoff

logger = get_logger(__name__)


def _gold_turns(record: ConvFinQARecord) -> list[GoldenTurn]:
    """Gold turns straight from the dataset (split mode)."""
    return [
        GoldenTurn(
            question=record.dialogue.conv_questions[i],
            gold_answer=record.dialogue.executed_answers[i],
            gold_program=record.dialogue.turn_program[i],
        )
        for i in range(len(record.dialogue.conv_questions))
    ]


async def _run_conversation(
    record: ConvFinQARecord,
    turns: list[GoldenTurn],
    agent: object,
    settings: Settings,
) -> list[TurnResult]:
    """Run and score one conversation; a failed turn is a row, not a crash."""
    runner = ConversationRunner(record.doc, record.id, settings, agent=agent)  # type: ignore[arg-type]
    results: list[TurnResult] = []
    for i, turn in enumerate(turns):
        predicted: float | bool | None
        reasoning: str | None = None
        tool_expressions: list[str] = []
        latency: float | None = None
        usage: dict[str, int] | None = None
        failure_override: ErrorCategory | None = None
        started = time.perf_counter()
        logger.info("turn start record=%s turn=%d/%d", record.id, i + 1, len(turns))
        try:
            # Turn-level backoff is safe: a failed ask() leaves history untouched.
            answer = await with_backoff(
                lambda: runner.ask(turn.question),
                max_attempts=settings.retry_max_attempts,
                base_delay_s=settings.retry_base_delay_s,
                max_delay_s=settings.retry_max_delay_s,
                context=f"{record.id} turn {i}",
            )
            predicted = answer.value
            reasoning = answer.reasoning
            trace = runner.traces[-1]
            tool_expressions = trace.tool_expressions
            latency = trace.latency_s
            usage = trace.usage
        except EXPECTED_FAILURES as exc:
            # Known operational failures: infra (retries exhausted on a
            # transient error) vs model behavior (validation/limits).
            if is_retryable(exc):
                failure_override = ErrorCategory.INFRA
            logger.warning(
                "turn failed record=%s turn=%d (%s%s): %s",
                record.id, i, type(exc).__name__,
                ", infra" if failure_override else "", exc,
            )
            predicted = None
            latency = round(time.perf_counter() - started, 3)
        except Exception:
            # Anything else is a bug in OUR code, not a model error: record
            # it under its own category with a full traceback, keep the
            # (expensive) run alive.
            logger.exception("harness error record=%s turn=%d", record.id, i)
            predicted = None
            failure_override = ErrorCategory.HARNESS
            latency = round(time.perf_counter() - started, 3)

        match = (
            answers_match(predicted, turn.gold_answer, settings.rel_tol, settings.abs_tol)
            if predicted is not None
            else None
        )
        is_match = bool(match and match.is_match)
        category: ErrorCategory | None = None
        if not is_match:
            category = failure_override or categorize_error(
                predicted, turn.gold_answer, turn.gold_program, tool_expressions
            )
        results.append(
            TurnResult(
                record_id=record.id,
                turn_index=i,
                question=turn.question,
                predicted=predicted,
                gold=turn.gold_answer,
                is_match=is_match,
                scale_adjusted=bool(match and match.scale_adjusted),
                error_category=category,
                gold_program=turn.gold_program,
                reasoning=reasoning,
                latency_s=latency,
                usage=usage,
            )
        )
    return results


async def _run_all(
    conversations: list[tuple[ConvFinQARecord, list[GoldenTurn]]],
    settings: Settings,
) -> list[TurnResult]:
    """All conversations concurrently, bounded; one shared agent."""
    agent = build_agent(settings)
    semaphore = asyncio.Semaphore(settings.eval_concurrency)
    total = len(conversations)
    done = 0

    async def bounded(record: ConvFinQARecord, turns: list[GoldenTurn]) -> list[TurnResult]:
        nonlocal done
        async with semaphore:
            turn_results = await _run_conversation(record, turns, agent, settings)
        done += 1
        hits = sum(r.is_match for r in turn_results)
        logger.info(
            "progress %d/%d conversations record=%s turns=%d/%d correct",
            done, total, record.id, hits, len(turn_results),
        )
        return turn_results

    per_conversation = await asyncio.gather(*(bounded(r, t) for r, t in conversations))
    return [row for conv in per_conversation for row in conv]


def _golden_conversations(
    golden: GoldenDataset, settings: Settings
) -> list[tuple[ConvFinQARecord, list[GoldenTurn]]]:
    """Join golden conversations back to their documents; gold stays pinned."""
    by_id = {
        r.id: r
        for records in load_dataset(settings.dataset_path).values()
        for r in records
    }
    missing = [c.record_id for c in golden.conversations if c.record_id not in by_id]
    if missing:
        raise KeyError(f"golden records missing from dataset: {missing[:5]} ...")
    return [(by_id[c.record_id], c.turns) for c in golden.conversations]


def run_eval(
    settings: Settings,
    split: str = "dev",
    sample_size: int | None = 50,
    use_golden: bool = False,
    store: ResultStore | None = None,
) -> str:
    """Evaluate and write a results artifact; returns its path.

    ``use_golden=True`` runs the frozen golden dataset (prompt/model
    comparison mode); otherwise a stratified sample of ``split``
    (``sample_size=None`` = the whole split).
    """
    golden_version: str | None = None
    if use_golden:
        golden = load_golden(settings.golden_path)
        golden_version = golden.golden_version
        conversations = _golden_conversations(golden, settings)
    else:
        records = load_dataset(settings.dataset_path)[split]
        if sample_size is not None:
            records = stratified_sample(records, sample_size, settings.sample_seed)
        conversations = [(r, _gold_turns(r)) for r in records]

    logger.info(
        "eval start: %d conversations model=%s prompt=%s golden=%s",
        len(conversations), settings.model, settings.prompt_version, golden_version,
    )
    results = asyncio.run(_run_all(conversations, settings))

    n_turns = len(results)
    n_correct = sum(r.is_match for r in results)
    turn_accuracy = (n_correct / n_turns) if n_turns else 0.0
    logger.info(
        "eval finished: %d/%d turns correct (accuracy=%.3f), %d conversations scored",
        n_correct, n_turns, turn_accuracy, len(conversations),
    )

    store = store or JsonResultStore(settings.results_dir)
    path = store.save(
        results,
        settings,
        metadata={
            "split": split if not use_golden else None,
            "sample_size": sample_size if not use_golden else None,
            "golden_version": golden_version,
            "record_ids": [r.id for r, _ in conversations],
        },
    )
    logger.info("eval results written to %s", path)
    return path
