"""Cross-version rate comparison that refuses unequal unit mixes.

Two encoder versions run by the production queue see different units: the
queue draws from different pools over time. Their raw pass rates are not
comparable (a "19% vs 10%" pair can come from mix alone). This module never
returns a raw cross-version rate. It standardizes each version's per-cell
rates to one pinned reference mix. A reference cell counts as covered only
when both versions have at least the minimum attempts in it. The comparison
is refused ("not comparable: mix differs") when the covered cells hold less
than the minimum share of the mix; otherwise both rates are standardized over
the same covered cells, so the uncovered part never favors one version.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

REFERENCE_MIX_SCHEMA = "axiom-encode/reference-mix/v1"


@dataclass(frozen=True)
class AttemptOutcome:
    version: str
    cell: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class ReferenceMix:
    id: str
    weights: Mapping[tuple[str, ...], float]


def load_reference_mix(path: str | Path) -> ReferenceMix:
    """A pinned reference mix file: {"schema", "id", "cells": [{"cell": [...], "weight": w}]}."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != REFERENCE_MIX_SCHEMA:
        raise ValueError(f"reference mix: schema must be {REFERENCE_MIX_SCHEMA}")
    weights: dict[tuple[str, ...], float] = {}
    for item in document["cells"]:
        weights[tuple(item["cell"])] = float(item["weight"])
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("reference mix: weights must sum to more than 0")
    return ReferenceMix(str(document["id"]), {k: v / total for k, v in weights.items()})


def mix_from_outcomes(mix_id: str, outcomes: Iterable[AttemptOutcome]) -> ReferenceMix:
    """A reference mix from the cell shares of a set of attempts (to pin as a file)."""
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for outcome in outcomes:
        counts[outcome.cell] += 1
    total = sum(counts.values())
    return ReferenceMix(mix_id, {cell: n / total for cell, n in counts.items()})


def compare_versions(
    outcomes: Iterable[AttemptOutcome],
    version_a: str,
    version_b: str,
    mix: ReferenceMix,
    *,
    min_attempts: int,
    min_coverage: float,
) -> dict:
    tallies: dict[str, dict[tuple[str, ...], list[int]]] = {
        version_a: defaultdict(lambda: [0, 0]),
        version_b: defaultdict(lambda: [0, 0]),
    }
    for outcome in outcomes:
        if outcome.version in tallies:
            cell = tallies[outcome.version][outcome.cell]
            cell[0] += int(outcome.passed)
            cell[1] += 1
    covered = {
        cell
        for cell in mix.weights
        if tallies[version_a][cell][1] >= min_attempts
        and tallies[version_b][cell][1] >= min_attempts
    }
    coverage = sum(mix.weights[cell] for cell in covered)
    result: dict = {
        "reference_mix": mix.id,
        "versions": [version_a, version_b],
        "min_attempts": min_attempts,
        "coverage": round(coverage, 3),
        "cells": [
            {
                "cell": list(cell),
                "weight": round(weight, 4),
                version_a: tallies[version_a][cell][:],
                version_b: tallies[version_b][cell][:],
                "covered": cell in covered,
            }
            for cell, weight in sorted(mix.weights.items(), key=lambda kv: -kv[1])
        ],
    }
    if coverage < min_coverage or not covered:
        result["comparable"] = False
        result["reason"] = (
            f"not comparable: mix differs (cells with at least {min_attempts} attempts on both"
            f" versions hold {coverage:.0%} of the reference mix, minimum {min_coverage:.0%})"
        )
        return result
    rates = {}
    for version in (version_a, version_b):
        rates[version] = (
            sum(
                mix.weights[cell]
                * tallies[version][cell][0]
                / tallies[version][cell][1]
                for cell in covered
            )
            / coverage
        )
    result["comparable"] = True
    result["use"] = (
        "descriptive only: the queue's selection inside a cell is not controlled;"
        " a merge decision needs a paired run on the frozen benchmark"
    )
    result["standardized_pass_rate"] = {v: round(r, 4) for v, r in rates.items()}
    result["difference"] = round(rates[version_b] - rates[version_a], 4)
    return result
