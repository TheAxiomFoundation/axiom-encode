"""Throughput projection of landed units, with "no date" rules.

Model (design section 4, throughput model): the weekly landed counts of a
program's scope in the current regime are resampled in blocks of two weeks,
zero weeks included, and summed forward until the remaining units are done.
Capacity is inside that history, so no capacity value is applied on top.

A date is shown only when the scope is known and the current regime has the
configured minimum of weeks and of non-zero weeks. Otherwise the result is
"no date" with the reason. Compiled, served and parity have no measured rate
in this model, so they are always "no date" here, with the reason.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Iterable, Sequence

from .config import DeliveryConfig, Milestone
from .landings import DoneEvent
from .scope import FEDERAL, ProgramScope

WEEK = timedelta(days=7)
BLOCK_WEEKS = 2
DEFAULT_SIMULATIONS = 2000
LATER_STAGES = ("compiled", "served", "parity")
FULL_TIER_REASON = (
    "full bundle tier: no measured scope (the scope reads the screener tier only)"
)
LATER_STAGE_REASON = (
    "no measured rate: the stage model and its events are not built yet"
)


@dataclass(frozen=True)
class Regime:
    start: datetime | None
    break_id: str | None
    weekly: tuple[int, ...]  # oldest first, complete weeks ending at the cutoff

    @property
    def weeks(self) -> int:
        return len(self.weekly)

    @property
    def nonzero_weeks(self) -> int:
        return sum(1 for value in self.weekly if value != 0)


def done_count(events: Sequence[DoneEvent], units: set[str], when: datetime) -> int:
    total = 0
    for event in events:
        if event.at > when:
            break
        if event.citation in units:
            total += event.delta
    return total


def weekly_landed(
    events: Sequence[DoneEvent], units: set[str], start: datetime, end: datetime
) -> tuple[int, ...]:
    """Net units done per complete week in (start, end], weeks ending at ``end``."""
    weeks = int((end - start) / WEEK)
    if weeks <= 0:
        return ()
    first = end - weeks * WEEK
    counts = [0] * weeks
    for event in events:
        if event.at <= first:
            continue
        if event.at > end:
            break
        if event.citation in units:
            # Week k covers (first + k*WEEK, first + (k+1)*WEEK].
            index = min(weeks - 1, math.ceil((event.at - first) / WEEK) - 1)
            counts[index] += event.delta
    return tuple(counts)


def regime_at(
    config: DeliveryConfig,
    events: Sequence[DoneEvent],
    units: set[str],
    cutoff: datetime,
    history_start: datetime,
) -> Regime:
    found = config.last_break_before(cutoff.date())
    if found is None:
        start, break_id = history_start, None
    else:
        start = datetime(found.date.year, found.date.month, found.date.day, tzinfo=UTC)
        break_id = found.id
    return Regime(start, break_id, weekly_landed(events, units, start, cutoff))


def simulate_totals(
    weekly: Sequence[int], weeks: int, rng: random.Random, simulations: int
) -> list[int]:
    """Sum of ``weeks`` resampled weeks, ``simulations`` times (block bootstrap)."""
    blocks = _blocks(weekly)
    totals: list[int] = []
    for _ in range(simulations):
        total = 0
        drawn = 0
        while drawn < weeks:
            block = rng.choice(blocks)
            for value in block:
                if drawn >= weeks:
                    break
                total += value
                drawn += 1
        totals.append(total)
    return totals


def simulate_finish_weeks(
    weekly: Sequence[int],
    remaining: int,
    horizon: int,
    rng: random.Random,
    simulations: int,
) -> list[int | None]:
    """Weeks until ``remaining`` units are done, per simulation (None = past horizon)."""
    if remaining <= 0:
        return [0] * simulations
    blocks = _blocks(weekly)
    finishes: list[int | None] = []
    for _ in range(simulations):
        total = 0
        week = 0
        finished: int | None = None
        while week < horizon and finished is None:
            for value in rng.choice(blocks):
                week += 1
                total += value
                if total >= remaining:
                    finished = week
                    break
                if week >= horizon:
                    break
        finishes.append(finished)
    return finishes


def _blocks(weekly: Sequence[int]) -> list[tuple[int, ...]]:
    """Circular blocks, so every week of the regime has the same weight."""
    values = list(weekly)
    if not values:
        return [(0,)]
    if len(values) < BLOCK_WEEKS:
        return [tuple(values)]
    n = len(values)
    return [tuple(values[(i + j) % n] for j in range(BLOCK_WEEKS)) for i in range(n)]


def quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _finish_quantile(finishes: Sequence[int | None], q: float) -> int | None:
    """The q-quantile of finish weeks; None when it lies past the horizon."""
    ordered = sorted(
        finishes, key=lambda value: float("inf") if value is None else value
    )
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def gate_reason(config: DeliveryConfig, scope_units: int, regime: Regime) -> str | None:
    """Why no date may be shown, or None when the minimums hold."""
    minimums = config.minimums
    if scope_units == 0:
        return "no scope: no in-scope document has text in the corpus"
    if regime.weeks < minimums["regime_weeks"]:
        return (
            f"current regime has {regime.weeks} complete weeks"
            f" (minimum {int(minimums['regime_weeks'])})"
        )
    if regime.nonzero_weeks < minimums["regime_nonzero_weeks"]:
        return (
            f"current regime has {regime.nonzero_weeks} weeks with landings"
            f" (minimum {int(minimums['regime_nonzero_weeks'])})"
        )
    if sum(regime.weekly) <= 0:
        return "no net landings in the current regime"
    return None


def _date_result(
    finishes: Sequence[int | None], cutoff: datetime, horizon: int
) -> dict:
    p50 = _finish_quantile(finishes, 0.5)
    p80 = _finish_quantile(finishes, 0.8)

    def as_date(weeks: int | None) -> str:
        if weeks is None:
            return f"after {(cutoff + horizon * WEEK).date().isoformat()}"
        return (cutoff + weeks * WEEK).date().isoformat()

    return {
        "status": "date",
        "p50": as_date(p50),
        "p80": as_date(p80),
        "p50_weeks": p50,
        "p80_weeks": p80,
    }


def project_scope(
    config: DeliveryConfig,
    scope: ProgramScope,
    events: Sequence[DoneEvent],
    cutoff: datetime,
    history_start: datetime,
    *,
    rng: random.Random,
    simulations: int = DEFAULT_SIMULATIONS,
    enforce_minimums: bool = True,
) -> dict:
    """Projection of one program's landed units, plus later-stage placeholders."""
    units = scope.units
    done = done_count(events, units, cutoff)
    remaining = len(units) - done
    regime = regime_at(config, events, units, cutoff, history_start)
    horizon = int(config.minimums["horizon_weeks"])
    result: dict = {
        "program": scope.program,
        "scope": {
            "basis": scope.basis,
            "version": scope.scope_version,
            "units": len(units),
            "done": done,
            "remaining": remaining,
            "documents_not_ingested": scope.not_ingested,
            "layers": len(scope.layers),
        },
        "regime": {
            "start": regime.start.date().isoformat() if regime.start else None,
            "break": regime.break_id,
            "weekly": list(regime.weekly),
        },
    }
    if scope.basis == "unknown":
        landed = {"status": "no_date", "reason": "no scope: no program bundle"}
    else:
        reason = gate_reason(config, len(units), regime)
        if reason and (enforce_minimums or not units):
            landed = {"status": "no_date", "reason": reason}
        elif sum(regime.weekly) <= 0:
            landed = {
                "status": "no_date",
                "reason": "no net landings in the current regime",
            }
        else:
            finishes = simulate_finish_weeks(
                regime.weekly, remaining, horizon, rng, simulations
            )
            landed = _date_result(finishes, cutoff, horizon)
            if reason:
                landed["gate"] = reason
            if scope.not_ingested:
                landed = {
                    "status": "no_date",
                    "reason": f"{scope.not_ingested} in-scope documents not ingested",
                    "ingested_part": landed,
                }
    result["landed"] = landed
    for stage in LATER_STAGES:
        result[stage] = {"status": "no_date", "reason": LATER_STAGE_REASON}
    return result


def layer_finish_samples(
    config: DeliveryConfig,
    scope: ProgramScope,
    events: Sequence[DoneEvent],
    cutoff: datetime,
    history_start: datetime,
    *,
    rng: random.Random,
    simulations: int,
    enforce_minimums: bool = True,
) -> dict[str, tuple[list[int | None] | None, str | None]]:
    """Per layer: finish-week samples, or None with the reason it cannot be dated.

    With minimums on, a layer that is not done and whose own regime is below
    the minimums cannot be dated, as for a program.
    """
    horizon = int(config.minimums["horizon_weeks"])
    samples: dict[str, tuple[list[int | None] | None, str | None]] = {}
    for code, layer in scope.layers.items():
        units = layer.units
        if layer.not_ingested or not units:
            samples[code] = (None, "documents not ingested")
            continue
        remaining = len(units) - done_count(events, units, cutoff)
        regime = regime_at(config, events, units, cutoff, history_start)
        if remaining <= 0:
            samples[code] = ([0] * simulations, None)
            continue
        reason = gate_reason(config, len(units), regime)
        if reason and enforce_minimums:
            samples[code] = (None, reason)
        elif sum(regime.weekly) <= 0:
            samples[code] = (None, "no landings in the current regime")
        else:
            samples[code] = (
                simulate_finish_weeks(
                    regime.weekly, remaining, horizon, rng, simulations
                ),
                None,
            )
    return samples


def project_milestone(
    config: DeliveryConfig,
    milestone: Milestone,
    scopes: dict[str, ProgramScope],
    events: Sequence[DoneEvent],
    cutoff: datetime,
    history_start: datetime,
    *,
    rng: random.Random,
    simulations: int = DEFAULT_SIMULATIONS,
    enforce_minimums: bool = True,
) -> dict:
    """A milestone: its stage date (none yet) and the landed part, when it can be dated."""
    result: dict = {
        "milestone": milestone.id,
        "programs": list(milestone.programs),
        "states": milestone.states if milestone.states is not None else "all",
        "stage": milestone.stage,
        "due": milestone.due.isoformat(),
        "firmness": milestone.firmness,
        "tier": milestone.tier,
    }
    reasons: list[str] = []
    if milestone.tier == "full":
        reasons.append(FULL_TIER_REASON)
    if milestone.stage != "landed":
        reasons.append(f"{milestone.stage}: {LATER_STAGE_REASON}")
    for program in milestone.programs:
        covered = config.oracle_coverage.get(program)
        if milestone.stage == "parity" and covered is not None:
            if milestone.states is None:
                reasons.append(
                    f"{program}: no oracle for parity outside {len(covered)} jurisdictions"
                )
            elif len(covered) < milestone.states:
                reasons.append(
                    f"{program}: only {len(covered)} jurisdictions have an oracle"
                )
    result["stage_date"] = (
        {"status": "no_date", "reason": "; ".join(reasons)} if reasons else None
    )

    if milestone.tier == "full":
        result["landed_part"] = {"status": "no_date", "reason": FULL_TIER_REASON}
        return result

    landed_reason: str | None = None
    gates: list[str] = []
    for program in milestone.programs:
        scope = scopes.get(program)
        if scope is None or scope.basis == "unknown":
            landed_reason = f"{program}: no scope (no program bundle)"
            break
        if not scope.units:
            landed_reason = (
                f"{program}: no scope: no in-scope document has text in the corpus"
            )
            break
        regime = regime_at(config, events, scope.units, cutoff, history_start)
        reason = gate_reason(config, len(scope.units), regime)
        if reason and enforce_minimums:
            landed_reason = f"{program}: {reason}"
            break
        if reason:
            gates.append(f"{program}: {reason}")
    if landed_reason:
        result["landed_part"] = {"status": "no_date", "reason": landed_reason}
        return result

    per_sim: list[int | None] = [0] * simulations
    for program in milestone.programs:
        scope = scopes[program]
        samples = layer_finish_samples(
            config,
            scope,
            events,
            cutoff,
            history_start,
            rng=rng,
            simulations=simulations,
            enforce_minimums=enforce_minimums,
        )
        federal, federal_reason = samples.pop(FEDERAL, ([0] * simulations, None))
        if federal is None:
            result["landed_part"] = {
                "status": "no_date",
                "reason": f"{program}: federal layer: {federal_reason}",
            }
            return result
        datable = [s for s, _ in samples.values() if s is not None]
        needed = len(samples) if milestone.states is None else milestone.states
        if needed > len(datable):
            why: dict[str, int] = {}
            for s, reason in samples.values():
                if s is None:
                    why[reason or "unknown"] = why.get(reason or "unknown", 0) + 1
            detail = ", ".join(f"{n} {r}" for r, n in sorted(why.items()))
            result["landed_part"] = {
                "status": "no_date",
                "reason": (
                    f"{program}: {len(datable)} of {len(samples)} state layers can be dated,"
                    f" {needed} needed ({detail})"
                ),
            }
            return result
        states = datable
        for index in range(simulations):
            column = sorted(
                (s[index] for s in states),
                key=lambda v: float("inf") if v is None else v,
            )
            kth = column[needed - 1] if needed else 0
            program_finish = _later(federal[index], kth)
            per_sim[index] = _later(per_sim[index], program_finish)
    horizon = int(config.minimums["horizon_weeks"])
    landed = _date_result(per_sim, cutoff, horizon)
    landed["on_time_share"] = round(
        sum(
            1
            for value in per_sim
            if value is not None and (cutoff + value * WEEK).date() <= milestone.due
        )
        / simulations,
        3,
    )
    if gates:
        landed["gate"] = "; ".join(gates)
    elif not enforce_minimums:
        landed["gate"] = "minimums off"
    result["landed_part"] = landed
    return result


def _later(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return None
    return max(a, b)


def first_event_time(events: Iterable[DoneEvent]) -> datetime:
    for event in events:
        return event.at
    return datetime(1970, 1, 1, tzinfo=UTC)
