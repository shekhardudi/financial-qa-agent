"""Stratified, seeded sampling of conversations.

Strata: (turn-count bucket, has_type2_question) — the two axes known to
drive difficulty. A fixed seed makes the sample deterministic, so
comparisons across runs and models are paired.
"""

from __future__ import annotations

import random
from collections import defaultdict

from src.convfinqa.models.dataset import ConvFinQARecord


def _stratum(record: ConvFinQARecord) -> tuple[str, bool]:
    turns = record.features.num_dialogue_turns
    bucket = "6+" if turns >= 6 else str(turns)
    return (bucket, record.features.has_type2_question)


def stratified_sample(
    records: list[ConvFinQARecord],
    n: int,
    seed: int = 42,
) -> list[ConvFinQARecord]:
    """Proportional stratified sample of ``n`` conversations (deterministic).

    Every non-empty stratum keeps at least one record; remaining slots are
    allocated by largest remainder. Returns records sorted by id for
    reproducible artifacts.
    """
    if n >= len(records):
        return sorted(records, key=lambda r: r.id)

    rng = random.Random(seed)
    strata: dict[tuple[str, bool], list[ConvFinQARecord]] = defaultdict(list)
    for record in sorted(records, key=lambda r: r.id):
        strata[_stratum(record)].append(record)

    total = len(records)
    quotas: dict[tuple[str, bool], int] = {}
    remainders: list[tuple[float, tuple[str, bool]]] = []
    for key, members in strata.items():
        exact = n * len(members) / total
        quotas[key] = max(1, int(exact))
        remainders.append((exact - int(exact), key))

    def allocated() -> int:
        return sum(quotas.values())

    remainders.sort(reverse=True)
    idx = 0
    while allocated() < n and idx < len(remainders):
        key = remainders[idx][1]
        if quotas[key] < len(strata[key]):
            quotas[key] += 1
        idx += 1
    for key in sorted(quotas, key=lambda k: quotas[k], reverse=True):
        if allocated() <= n:
            break
        if quotas[key] > 1:
            quotas[key] -= 1

    sample: list[ConvFinQARecord] = []
    for key, members in strata.items():
        sample.extend(rng.sample(members, min(quotas[key], len(members))))
    return sorted(sample, key=lambda r: r.id)
