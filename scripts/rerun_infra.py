"""Re-run conversations that failed on infra in an existing artifact and patch it in place.

Infra failures (rate limits / transport errors after retries) are not model
errors; re-running just those conversations recovers a clean artifact without
paying for a full eval. Env (MODEL, PROMPT_VERSION, GOLDEN_PATH) must match
the artifact's config — the script asserts it.

Usage: uv run python scripts/rerun_infra.py results/<artifact>.json
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.convfinqa.agent.agent import build_agent
from src.convfinqa.config import get_settings
from src.convfinqa.evaluation.golden import load_golden
from src.convfinqa.evaluation.metrics import (
    ErrorCategory,
    TurnResult,
    accuracy_by_turn_position,
    conversation_accuracy,
    is_lookup_turn,
)
from src.convfinqa.data.loader import load_dataset
from src.convfinqa.evaluation.runner import _gold_turns, _golden_conversations, _run_conversation


def to_result(d: dict) -> TurnResult:
    d = dict(d)
    d["error_category"] = ErrorCategory(d["error_category"]) if d["error_category"] else None
    return TurnResult(**d)


def aggregates(results: list[TurnResult]) -> dict:
    matches = [r.is_match for r in results]
    scored = [r.is_match for r in results if r.error_category is not ErrorCategory.INFRA]
    lookup = [r.is_match for r in results if is_lookup_turn(r.gold_program)]
    compute = [r.is_match for r in results if not is_lookup_turn(r.gold_program)]
    counts = Counter(r.error_category.value for r in results if not r.is_match and r.error_category)
    categories = {c.value: counts.get(c.value, 0) for c in ErrorCategory}

    def ratio(hits: list[bool]) -> float | None:
        return (sum(hits) / len(hits)) if hits else None

    return {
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument(
        "--categories", default="infra",
        help="comma-separated failure categories to requeue (e.g. infra,refusal_format). "
             "refusal_format is safe to requeue only when the turns died on provider "
             "errors (instant failures, no reasoning recorded), not on real model refusals.",
    )
    args = parser.parse_args()
    artifact = json.loads(args.artifact.read_text())
    categories = set(args.categories.split(","))

    records = sorted({
        t["record_id"] for t in artifact["turns"]
        if t["error_category"] in categories and t.get("reasoning") is None
    })
    if not records:
        sys.exit(f"no failures with categories {sorted(categories)} in this artifact")
    print(f"re-running {len(records)} conversation(s)")

    settings = get_settings()
    assert settings.model == artifact["config"]["model"], "MODEL env != artifact config"
    assert settings.prompt_version == artifact["config"]["prompt_version"], (
        "PROMPT_VERSION env != artifact config"
    )

    if artifact["metadata"].get("golden_version"):
        golden = load_golden(settings.golden_path)
        assert golden.golden_version == artifact["metadata"]["golden_version"], (
            "GOLDEN_PATH env != artifact golden version"
        )
        conversations = {
            rec.id: (rec, turns)
            for rec, turns in _golden_conversations(golden, settings)
            if rec.id in records
        }
    else:  # split artifact: gold turns come straight from the dataset
        split = artifact["metadata"]["split"]
        by_id = {r.id: r for r in load_dataset(settings.dataset_path)[split]}
        conversations = {rid: (by_id[rid], _gold_turns(by_id[rid])) for rid in records}

    agent = build_agent(settings)
    for n, record_id in enumerate(records, 1):
        rec, turns = conversations[record_id]
        rows = asyncio.run(_run_conversation(rec, turns, agent, settings))
        by_turn = {r.turn_index: asdict(r) for r in rows}
        for i, t in enumerate(artifact["turns"]):
            if t["record_id"] == record_id:
                artifact["turns"][i] = by_turn[t["turn_index"]]
        hits = sum(r.is_match for r in rows)
        print(f"  [{n}/{len(records)}] {record_id}: {hits}/{len(rows)} turns correct", flush=True)
        # Fail fast if the provider is still rejecting everything (e.g. no credits).
        if n == 3 and all(
            t["error_category"] in categories
            for t in artifact["turns"] if t["record_id"] in records[:3] and not t["is_match"]
        ) and not any(
            t["is_match"] for t in artifact["turns"] if t["record_id"] in records[:3]
        ):
            sys.exit("first 3 conversations still failing entirely — provider issue persists, aborting")

    artifact["aggregates"] = aggregates([to_result(t) for t in artifact["turns"]])
    args.artifact.write_text(json.dumps(artifact, indent=2, default=str))
    print(f"updated {args.artifact}")
    print(json.dumps(artifact["aggregates"], indent=1))


if __name__ == "__main__":
    main()
