"""Error analysis over one or more results artifacts.

Usage:
    uv run python scripts/analyze_results.py                       # latest artifact
    uv run python scripts/analyze_results.py results/a.json        # specific artifact
    uv run python scripts/analyze_results.py results/a.json results/b.json   # compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def summarize(path: Path) -> None:
    artifact = load(path)
    config, agg = artifact["config"], artifact["aggregates"]
    print(f"\n=== {path.name}")
    print(f"model={config['model']}  prompt={config['prompt_version']}  output_mode={config.get('output_mode')}")
    print(
        f"turns={agg['n_turns']}  accuracy={agg['turn_accuracy']:.3f}"
        f"  (excl. infra: {agg.get('turn_accuracy_excluding_infra') or agg['turn_accuracy']:.3f},"
        f" infra={agg.get('infra_failures', 0)})"
    )
    print(f"conversation accuracy={agg.get('conversation_accuracy', 0):.3f}"
          f"  lookup={agg.get('lookup_accuracy')}  compute={agg.get('compute_accuracy')}")
    print(f"by turn position: {agg.get('accuracy_by_turn_position')}")
    print(f"failure categories: {agg.get('error_categories')}")
    print(f"scale-adjusted matches: {agg.get('scale_adjusted_matches')}")

    failures = [t for t in artifact["turns"] if not t["is_match"]]
    if failures:
        print(f"\nfailures ({len(failures)}):")
    for t in failures:
        print(f"  - {t['record_id']} turn {t['turn_index']} [{t['error_category']}]")
        print(f"      Q: {t['question']}")
        print(f"      gold={t['gold']} (program: {t['gold_program']})  pred={t['predicted']}")
        if t.get("reasoning"):
            print(f"      reasoning: {t['reasoning'][:180]}")


def compare(paths: list[Path]) -> None:
    fail_sets = {
        p.name: {(t["record_id"], t["turn_index"]) for t in load(p)["turns"] if not t["is_match"]}
        for p in paths
    }
    common = set.intersection(*fail_sets.values())
    print("\n=== comparison")
    for name, s in fail_sets.items():
        print(f"{name}: {len(s)} failures")
    print(f"failing in ALL runs: {len(common)}")
    for record_id, turn in sorted(common):
        print(f"  - {record_id} turn {turn}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="*", type=Path, help="artifact paths (default: latest)")
    args = parser.parse_args()

    paths = args.artifacts or sorted(Path("results").glob("*.json"))[-1:]
    if not paths:
        sys.exit("no artifacts found in results/")
    for path in paths:
        summarize(path)
    if len(paths) > 1:
        compare(paths)


if __name__ == "__main__":
    main()
