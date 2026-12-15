"""Sliced EncodeBench reports over the fact table, with honest statistics.

Rules every table follows:

* every rate prints its numerator, ``n`` and a Wilson 95% interval;
* a cell with ``n < min_n`` prints ``insufficient data`` and no rate;
* rows are printed in a fixed order (by key), never ranked; the report lists
  only the pairs of cells whose intervals do not overlap, because only those
  differ beyond noise at this size;
* every metric names the truth source behind it (``METRIC_TRUTH``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from axiom_encode.harness.encodebench_facts import BLOCKING_STAGE_ORDER, UNLOCATED
from axiom_encode.harness.encodebench_stats import wilson_interval

DEFAULT_MIN_N = 20
MAX_LISTED_PAIRS = 12
#: Column name for a refused row with no finding the stage table can place.
NO_FINDING = "no_finding_recorded"
INSUFFICIENT = "insufficient data"

#: Truth source behind each metric, strongest first:
#: (a) landed comparable modules that agree with PolicyEngine,
#: (b) planted traps with known answers, (c) hand-checked gold set,
#: (d) reviewer / record-review verdicts (advisory).
METRIC_TRUTH: Mapping[str, str] = {
    "gate_pass": (
        "validator acceptance; backed by (a)/(b) only on truth units, "
        "elsewhere it says 'the validator accepted it', not 'correct'"
    ),
    "reviewer_pass": "(d) one pinned LLM reviewer, advisory",
    "record_review_pass": "(d) record review of landing candidates, advisory",
    "oracle_agree": "(a) PolicyEngine agreement on decided comparable outputs",
    "first_failed_stage": "validator findings, located by the committed stage table",
}

Row = Mapping[str, Any]
Predicate = Callable[[Row], bool | None]


@dataclass(frozen=True)
class RateCell:
    key: tuple[str, ...]
    successes: int
    n: int
    low: float | None
    high: float | None
    sufficient: bool

    def render(self) -> str:
        if not self.sufficient:
            return f"{INSUFFICIENT} (n={self.n})"
        rate = self.successes / self.n
        return (
            f"{rate:.1%} ({self.successes}/{self.n}; "
            f"95% CI {self.low:.1%}-{self.high:.1%})"
        )


def rate_cell(
    key: tuple[str, ...], successes: int, n: int, *, min_n: int = DEFAULT_MIN_N
) -> RateCell:
    if n <= 0:
        return RateCell(key, successes, n, None, None, False)
    low, high = wilson_interval(successes, n)
    return RateCell(key, successes, n, low, high, n >= min_n)


def metric_gate_pass(row: Row) -> bool | None:
    if row.get("stage_infra") == "fail":
        return None  # infra rows are excluded from encoder rates
    if row.get("non_computational") or row.get("deferred_module"):
        # A module with no rule is never a rule pass: an empty module with a
        # proof (``non_computational``) and a deferral-only module
        # (``deferred_module``) are counted apart, outside the rate.
        return None
    return bool(row.get("gate_pass"))


def metric_reviewer_pass(row: Row) -> bool | None:
    if row.get("reviewer") == "pass":
        return True
    if row.get("reviewer") == "fail":
        return False
    return None


def metric_record_review_pass(row: Row) -> bool | None:
    if row.get("record_review") == "passed":
        return True
    if row.get("record_review") == "failed":
        return False
    return None


METRICS: Mapping[str, Predicate] = {
    "gate_pass": metric_gate_pass,
    "reviewer_pass": metric_reviewer_pass,
    "record_review_pass": metric_record_review_pass,
}


def slice_rates(
    rows: Iterable[Row],
    keys: Sequence[str],
    metric: str,
    *,
    min_n: int = DEFAULT_MIN_N,
) -> list[RateCell]:
    predicate = METRICS[metric]
    counts: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        value = predicate(row)
        if value is None:
            continue
        key = tuple(str(row.get(k)) for k in keys)
        counts[key][1] += 1
        if value:
            counts[key][0] += 1
    return [
        rate_cell(key, ok, n, min_n=min_n) for key, (ok, n) in sorted(counts.items())
    ]


def separable_pairs(cells: Sequence[RateCell]) -> list[tuple[RateCell, RateCell]]:
    """Pairs of sufficient cells whose 95% intervals do not overlap."""
    usable = [cell for cell in cells if cell.sufficient]
    pairs: list[tuple[RateCell, RateCell]] = []
    for i, left in enumerate(usable):
        for right in usable[i + 1 :]:
            assert left.low is not None and left.high is not None
            assert right.low is not None and right.high is not None
            if left.high < right.low or right.high < left.low:
                pairs.append((left, right))
    return pairs


def stage_shares(
    rows: Iterable[Row], keys: Sequence[str]
) -> dict[tuple[str, ...], Counter[str]]:
    """First failed stage counts per slice (non-infra rows that did not pass)."""
    shares: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for row in rows:
        if (
            row.get("stage_infra") == "fail"
            or row.get("gate_pass")
            or row.get("non_computational")
            or row.get("deferred_module")
        ):
            continue
        key = tuple(str(row.get(k)) for k in keys)
        shares[key][str(row.get("first_failed_stage") or NO_FINDING)] += 1
    return dict(sorted(shares.items()))


def stage_fail_rates(
    rows: Iterable[Row], *, min_n: int = DEFAULT_MIN_N
) -> list[RateCell]:
    """Share of measured rows that fail each blocking stage (any finding)."""
    materialized = list(rows)
    cells: list[RateCell] = []
    # out_of_encoder checks never run in an encode: they have no pass state,
    # so a rate over them would count only failures.
    for stage in [s for s in BLOCKING_STAGE_ORDER if s != "out_of_encoder"]:
        column = f"stage_{stage}"
        measured = [r for r in materialized if r.get(column) in {"pass", "fail"}]
        failed = sum(1 for r in measured if r.get(column) == "fail")
        cells.append(rate_cell((stage,), failed, len(measured), min_n=min_n))
    return cells


def _table(header: Sequence[str], body: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(cells) + " |" for cells in body)
    return lines


def render_rate_table(
    title: str,
    keys: Sequence[str],
    cells: Sequence[RateCell],
    *,
    metric: str,
) -> list[str]:
    lines = [f"### {title}", "", f"Truth source: {METRIC_TRUTH.get(metric, '?')}.", ""]
    lines += _table(
        [*keys, metric, "n"],
        ([*cell.key, cell.render(), str(cell.n)] for cell in cells),
    )
    pairs = separable_pairs(cells)
    lines.append("")
    if pairs:
        lines.append(
            f"{len(pairs)} pair(s) of cells have non-overlapping intervals "
            "(only these differ beyond noise):"
        )
        for left, right in pairs[:MAX_LISTED_PAIRS]:
            lines.append(f"- {'/'.join(left.key)} vs {'/'.join(right.key)}")
        if len(pairs) > MAX_LISTED_PAIRS:
            lines.append(f"- ... and {len(pairs) - MAX_LISTED_PAIRS} more")
    else:
        lines.append("No two cells have non-overlapping intervals: no ranking.")
    lines.append("")
    return lines


def render_stage_table(
    title: str, keys: Sequence[str], shares: Mapping[tuple[str, ...], Counter[str]]
) -> list[str]:
    stages = [*BLOCKING_STAGE_ORDER, "unmapped", UNLOCATED, NO_FINDING]
    lines = [f"### {title}", "", "First failed stage of refused (non-infra) rows.", ""]
    body = []
    for key, counter in shares.items():
        total = sum(counter.values())
        body.append([*key, str(total), *(str(counter.get(s, 0)) for s in stages)])
    lines += _table([*keys, "refused", *stages], body)
    lines.append("")
    return lines


#: Evidence level of rows that carry no ``evidence`` column, by input.
INPUT_EVIDENCE = {
    "eval-suite": "signed-eval-suite",
    "queue": "queue records (unsigned)",
}


def evidence_levels(rows: Sequence[Row]) -> list[str]:
    """The distinct evidence levels of the rows (shown on every report)."""
    return sorted(
        {
            str(
                r.get("evidence")
                or INPUT_EVIDENCE.get(str(r.get("input")), r.get("input"))
            )
            for r in rows
        }
    )


def require_unpooled_evidence(rows: Sequence[Row]) -> list[str]:
    """Refuse rows that would pool local-unsigned with other evidence.

    Unsigned local measurements never share a rate with signed or queue
    rows; build and report them separately.
    """
    levels = evidence_levels(rows)
    if "local-unsigned" in levels and len(levels) > 1:
        raise ValueError(
            f"Rows mix evidence levels {levels}; local-unsigned rows are never "
            "pooled with other evidence. Report each level separately"
        )
    return levels


def ops_summary_row(
    rows: Sequence[Row],
    *,
    suite: str,
    arm: str,
    min_n: int = DEFAULT_MIN_N,
) -> dict[str, Any]:
    """One summary row for axiom.org /ops (no new dashboard)."""
    require_unpooled_evidence(rows)
    gate = slice_rates(rows, (), "gate_pass", min_n=min_n)
    review = slice_rates(rows, (), "record_review_pass", min_n=min_n)
    stages = stage_shares(rows, ())
    top_stage = None
    if stages:
        counter = next(iter(stages.values()))
        if counter:
            top_stage = counter.most_common(1)[0][0]
    landed = len({r.get("unit") for r in rows if r.get("record_review") == "passed"})
    # Rule passes only: a deferral-only module is not one.
    gate_passes = sum(
        1 for r in rows if r.get("gate_pass") and not r.get("deferred_module")
    )  # rows (attempts)
    calls = [
        r.get("encode_invocations")
        for r in rows
        if isinstance(r.get("encode_invocations"), int)
    ]
    tokens = [
        (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
        for r in rows
        if isinstance(r.get("input_tokens"), int)
    ]
    wall = [r.get("wall_s") for r in rows if isinstance(r.get("wall_s"), (int, float))]

    def cell_json(cells: list[RateCell]) -> dict[str, Any] | None:
        if not cells:
            return None
        cell = cells[0]
        return {
            "successes": cell.successes,
            "n": cell.n,
            "rate": round(cell.successes / cell.n, 4) if cell.sufficient else None,
            "ci95": [round(cell.low, 4), round(cell.high, 4)]
            if cell.sufficient and cell.low is not None and cell.high is not None
            else None,
            "status": "ok" if cell.sufficient else INSUFFICIENT,
        }

    return {
        "schema": "axiom-encode/encodebench-ops-row/v1",
        "suite": suite,
        "evidence": evidence_levels(rows),
        "arm": arm,
        "rows": len(rows),
        "units": len({r.get("unit") for r in rows}),
        "gate_pass": cell_json(gate),
        "record_review_pass": cell_json(review),
        "top_first_failed_stage": top_stage,
        "encode_invocations_total": sum(calls) if calls else None,
        "tokens_total": sum(tokens) if tokens else None,
        "wall_hours_total": round(sum(wall) / 3600.0, 2) if wall else None,
        "gate_passes": gate_passes,
        # Units with nothing to compute: their own bucket, outside the
        # gate-pass rate (neither its successes nor its n).
        "non_computational": sum(1 for r in rows if r.get("non_computational")),
        "deferred_only": sum(1 for r in rows if r.get("deferred_module")),
        "tokens_per_gate_pass": round(sum(tokens) / gate_passes)
        if tokens and gate_passes
        else None,
        "landed_units": landed,
        "landed_basis": "record-review passed; the record review covers only "
        "the landing candidates that were reviewed",
        "tokens_per_landed_unit": round(sum(tokens) / landed)
        if tokens and landed
        else None,
        "wall_minutes_per_landed_unit": round(sum(wall) / 60.0 / landed, 1)
        if wall and landed
        else None,
    }
