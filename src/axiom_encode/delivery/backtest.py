"""Backtest: fit at a past cutoff, score against what happened.

For each cutoff and each cell (a program, and each layer of it with units),
the scope is the bundle membership of the cutoff day, the history is the
landings before the cutoff, and the target is the number of those scope
units done at the horizon, cut to whole weeks after the cutoff. The model gives a distribution (throughput
resampling); the baseline gives one number (the linear 4-week pace, the
formula of the /ops tier table). Scores per cell: inside the P10-P90 band,
P50 absolute error, band width, CRPS; for the baseline its absolute error
(the CRPS of a point forecast). The report says plainly whether the model
beats the baseline.

Minimums are not enforced here (every cell is scored); the report counts how
many cells the minimums would have shown as "no date". Cells are grouped only
by what was known at the cutoff, never by what happened after it. The band
share is also given for cells whose band has width, because a cell with no
history and no landings is trivially "inside" a zero-width band.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

from .config import DeliveryConfig
from .landings import DoneEvent
from .projection import (
    WEEK,
    done_count,
    gate_reason,
    quantile,
    regime_at,
    simulate_totals,
)
from .scope import ProgramScope

BASELINE_WEEKS = 4


def crps(samples: Sequence[float], actual: float) -> float:
    """Continuous ranked probability score of a sample forecast (lower is better)."""
    n = len(samples)
    ordered = sorted(samples)
    mean_abs = sum(abs(x - actual) for x in ordered) / n
    # E|X - X'| from the sorted samples in O(n).
    spread = 0.0
    for index, value in enumerate(ordered):
        spread += value * (2 * index - n + 1)
    spread = 2 * spread / (n * n)
    return mean_abs - 0.5 * spread


@dataclass(frozen=True)
class CellScore:
    cutoff: str
    program: str
    layer: str
    units: int
    done_at_cutoff: int
    actual: int
    p10: float
    p50: float
    p90: float
    in_band: bool
    model_crps: float
    model_abs_error: float
    baseline: float
    baseline_abs_error: float
    gate: str | None
    regime_weeks: int
    regime_landed: int
    horizon: str

    @property
    def band_has_width(self) -> bool:
        return self.p90 > self.p10


def score_cell(
    config: DeliveryConfig,
    *,
    cutoff: datetime,
    horizon: datetime,
    program: str,
    layer: str,
    units: set[str],
    events: Sequence[DoneEvent],
    history_start: datetime,
    rng: random.Random,
    simulations: int,
) -> CellScore:
    done_cutoff = done_count(events, units, cutoff)
    regime = regime_at(config, events, units, cutoff, history_start)
    weeks = max(1, int((horizon - cutoff) / WEEK))
    horizon = cutoff + weeks * WEEK  # score exactly the forecast span
    actual = done_count(events, units, horizon)
    if regime.weekly:
        totals = simulate_totals(regime.weekly, weeks, rng, simulations)
    else:
        totals = [0] * simulations
    cap = len(units)
    forecasts = [min(cap, max(0, done_cutoff + total)) for total in totals]
    before = done_count(events, units, cutoff - timedelta(weeks=BASELINE_WEEKS))
    pace = (done_cutoff - before) / BASELINE_WEEKS
    baseline = min(cap, max(0.0, done_cutoff + pace * weeks))
    p10, p50, p90 = (quantile(forecasts, q) for q in (0.1, 0.5, 0.9))
    return CellScore(
        cutoff=cutoff.date().isoformat(),
        program=program,
        layer=layer,
        units=cap,
        done_at_cutoff=done_cutoff,
        actual=actual,
        p10=p10,
        p50=p50,
        p90=p90,
        in_band=p10 <= actual <= p90,
        model_crps=crps(forecasts, actual),
        model_abs_error=abs(p50 - actual),
        baseline=baseline,
        baseline_abs_error=abs(baseline - actual),
        gate=gate_reason(config, cap, regime),
        regime_weeks=regime.weeks,
        regime_landed=sum(regime.weekly),
        horizon=horizon.isoformat(),
    )


def backtest(
    config: DeliveryConfig,
    scopes_by_cutoff: dict[datetime, dict[str, ProgramScope]],
    events: Sequence[DoneEvent],
    horizon: datetime,
    history_start: datetime,
    *,
    seed: int = 0,
    simulations: int = 2000,
    layers: bool = True,
) -> dict:
    rng = random.Random(seed)
    cells: list[CellScore] = []
    for cutoff, scopes in sorted(scopes_by_cutoff.items()):
        for program, scope in scopes.items():
            if scope.basis == "unknown" or not scope.units:
                continue
            groups = [("all", scope.units)]
            if layers:
                groups += [
                    (code, layer.units)
                    for code, layer in sorted(scope.layers.items())
                    if layer.units
                ]
            for layer, units in groups:
                cells.append(
                    score_cell(
                        config,
                        cutoff=cutoff,
                        horizon=horizon,
                        program=program,
                        layer=layer,
                        units=set(units),
                        events=events,
                        history_start=history_start,
                        rng=rng,
                        simulations=simulations,
                    )
                )
    return {
        "horizon": horizon.isoformat(),
        "cells": [{**c.__dict__, "band_has_width": c.band_has_width} for c in cells],
        "summary": summarize(cells),
    }


def summarize(cells: Sequence[CellScore]) -> list[dict]:
    """Per cutoff: program cells, and layer cells with landings in the regime.

    Both groups are chosen from what was known at the cutoff.
    """
    out: list[dict] = []
    for cutoff in sorted({c.cutoff for c in cells}):
        at_cutoff = [c for c in cells if c.cutoff == cutoff]
        for kind, chosen in (
            ("program", [c for c in at_cutoff if c.layer == "all"]),
            (
                "layer-active",
                [c for c in at_cutoff if c.layer != "all" and c.regime_landed > 0],
            ),
        ):
            if not chosen:
                continue
            n = len(chosen)
            model = sum(c.model_crps for c in chosen) / n
            base = sum(c.baseline_abs_error for c in chosen) / n
            wide = [c for c in chosen if c.band_has_width]
            out.append(
                {
                    "cutoff": cutoff,
                    "scored_to": chosen[0].horizon[:10],
                    "cells": kind,
                    "n": n,
                    "in_band_share": round(sum(c.in_band for c in chosen) / n, 3),
                    "band_with_width": len(wide),
                    "in_band_share_with_width": (
                        round(sum(c.in_band for c in wide) / len(wide), 3)
                        if wide
                        else None
                    ),
                    "moved": sum(c.actual != c.done_at_cutoff for c in chosen),
                    "moved_in_band": sum(
                        c.in_band for c in chosen if c.actual != c.done_at_cutoff
                    ),
                    "model_mean_crps": round(model, 2),
                    "baseline_mean_abs_error": round(base, 2),
                    "model_beats_baseline": model < base,
                    "model_wins": sum(
                        c.model_crps < c.baseline_abs_error for c in chosen
                    ),
                    "gated_no_date": sum(c.gate is not None for c in chosen),
                    "actual_landed": sum(c.actual - c.done_at_cutoff for c in chosen),
                    "model_p50_landed": round(
                        sum(c.p50 - c.done_at_cutoff for c in chosen), 1
                    ),
                    "baseline_landed": round(
                        sum(c.baseline - c.done_at_cutoff for c in chosen), 1
                    ),
                }
            )
    return out
