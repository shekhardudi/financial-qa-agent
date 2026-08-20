"""Freeze a golden evaluation set (one-off; commit the output file).

Usage:
    uv run python scripts/build_golden.py --n 80 --version v1
    uv run python scripts/build_golden.py --n 20 --version smoke_v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.convfinqa.config import get_settings  # noqa: E402
from src.convfinqa.data.loader import load_dataset  # noqa: E402
from src.convfinqa.evaluation.golden import build_golden_dataset, save_golden  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=80, help="conversations to freeze")
    parser.add_argument("--version", default="v1", help="golden version tag (immutable)")
    parser.add_argument(
        "--split", default="train",
        help="source split (train keeps dev untouched for reporting)",
    )
    args = parser.parse_args()

    settings = get_settings()
    records = load_dataset(settings.dataset_path)[args.split]
    dataset = build_golden_dataset(
        records, n=args.n, seed=settings.sample_seed,
        golden_version=args.version, source_split=args.split,
    )
    path = Path("data/golden") / f"golden_{args.split}_{args.version}.json"
    save_golden(dataset, path)
    print(
        f"golden dataset written to {path} "
        f"({len(dataset.conversations)} conversations, checksum {dataset.checksum[:12]}...) — commit it."
    )


if __name__ == "__main__":
    main()
