"""The delivery-targets config: programs, milestones, regime breaks, minimums.

The schema is closed. Unknown keys are refused, every identifier must be a
slug and every date an ISO day or month. There is no free-text field, so the
file cannot carry a person, partner or funder name.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

SCHEMA = "axiom-encode/delivery-targets/v1"
SLUG = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")
JURISDICTION = re.compile(r"^us(?:-[a-z]{2})?$")
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MONTH = re.compile(r"^\d{4}-\d{2}$")
LAYERS = ("federal", "state", "all")
STAGES = ("landed", "compiled", "served", "parity")
FIRMNESS = ("hard", "soft")
# Bundle tier a milestone is about: the screener tier (the scope that is
# measured) or the full document bundle (no measured scope yet).
TIERS = ("screener", "full")
MINIMUM_KEYS = {
    "regime_weeks": int,
    "regime_nonzero_weeks": int,
    "cell_attempts": int,
    "reference_mix_coverage": float,
    "horizon_weeks": int,
}


class ConfigError(ValueError):
    """The config does not match the closed schema."""


@dataclass(frozen=True)
class Program:
    id: str
    bundle: str | None
    layers: str


@dataclass(frozen=True)
class Milestone:
    id: str
    programs: tuple[str, ...]
    states: int | None  # None = all states of the scope
    stage: str
    due: date
    firmness: str
    tier: str = "screener"


@dataclass(frozen=True)
class RegimeBreak:
    id: str
    date: date


@dataclass(frozen=True)
class DeliveryConfig:
    programs: tuple[Program, ...]
    milestones: tuple[Milestone, ...]
    oracle_coverage: dict[str, frozenset[str]]
    regime_breaks: tuple[RegimeBreak, ...]
    minimums: dict[str, float]

    def program(self, program_id: str) -> Program:
        for program in self.programs:
            if program.id == program_id:
                return program
        raise KeyError(program_id)

    def last_break_before(self, cutoff: date) -> RegimeBreak | None:
        found = [b for b in self.regime_breaks if b.date <= cutoff]
        return max(found, key=lambda b: b.date) if found else None


def _keys(
    where: str, value: Any, required: set[str], optional: set[str] = set()
) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping")
    unknown = set(value) - required - optional
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    missing = required - set(value)
    if missing:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}")
    return value


def _slug(where: str, value: Any) -> str:
    if not isinstance(value, str) or not SLUG.match(value):
        raise ConfigError(f"{where}: {value!r} is not a slug")
    return value


def _date(where: str, value: Any, *, month_ok: bool = False) -> date:
    if isinstance(value, date):
        return value
    text = str(value)
    if DAY.match(text):
        return date.fromisoformat(text)
    if month_ok and MONTH.match(text):
        year, month = (int(part) for part in text.split("-"))
        return date(year, month, calendar.monthrange(year, month)[1])
    raise ConfigError(f"{where}: {value!r} is not an ISO date")


def parse_config(document: Any) -> DeliveryConfig:
    top = _keys(
        "config",
        document,
        {"schema", "programs", "milestones", "regime_breaks", "minimums"},
        {"oracle_coverage"},
    )
    if top["schema"] != SCHEMA:
        raise ConfigError(f"config: schema must be {SCHEMA}")

    programs: list[Program] = []
    for index, raw in enumerate(top["programs"] or []):
        where = f"programs[{index}]"
        item = _keys(where, raw, {"id", "bundle", "layers"})
        bundle = item["bundle"]
        if bundle is not None:
            bundle = _slug(f"{where}.bundle", bundle)
        if item["layers"] not in LAYERS:
            raise ConfigError(f"{where}.layers: one of {LAYERS}")
        programs.append(
            Program(_slug(f"{where}.id", item["id"]), bundle, item["layers"])
        )
    ids = [p.id for p in programs]
    if len(set(ids)) != len(ids):
        raise ConfigError("programs: duplicate id")

    milestones: list[Milestone] = []
    for index, raw in enumerate(top["milestones"] or []):
        where = f"milestones[{index}]"
        item = _keys(
            where,
            raw,
            {"id", "programs", "states", "stage", "due", "firmness"},
            {"tier"},
        )
        names = tuple(_slug(f"{where}.programs", p) for p in item["programs"] or [])
        if not names or any(p not in ids for p in names):
            raise ConfigError(f"{where}.programs: every program must be declared")
        states = item["states"]
        if states == "all":
            states = None
        elif not isinstance(states, int) or isinstance(states, bool) or states < 1:
            raise ConfigError(f"{where}.states: a positive integer or 'all'")
        if item["stage"] not in STAGES:
            raise ConfigError(f"{where}.stage: one of {STAGES}")
        if item["firmness"] not in FIRMNESS:
            raise ConfigError(f"{where}.firmness: one of {FIRMNESS}")
        tier = item.get("tier", "screener")
        if tier not in TIERS:
            raise ConfigError(f"{where}.tier: one of {TIERS}")
        milestones.append(
            Milestone(
                _slug(f"{where}.id", item["id"]),
                names,
                states,
                item["stage"],
                _date(f"{where}.due", item["due"], month_ok=True),
                item["firmness"],
                tier,
            )
        )

    coverage: dict[str, frozenset[str]] = {}
    for index, raw in enumerate(top.get("oracle_coverage") or []):
        where = f"oracle_coverage[{index}]"
        item = _keys(where, raw, {"program", "covered"})
        program = _slug(f"{where}.program", item["program"])
        if program not in ids:
            raise ConfigError(f"{where}.program: not declared")
        covered = item["covered"] or []
        for jurisdiction in covered:
            if not isinstance(jurisdiction, str) or not JURISDICTION.match(
                jurisdiction
            ):
                raise ConfigError(
                    f"{where}.covered: {jurisdiction!r} is not a jurisdiction"
                )
        coverage[program] = frozenset(covered)

    breaks: list[RegimeBreak] = []
    for index, raw in enumerate(top["regime_breaks"] or []):
        where = f"regime_breaks[{index}]"
        item = _keys(where, raw, {"id", "date"})
        breaks.append(
            RegimeBreak(_slug(f"{where}.id", item["id"]), _date(where, item["date"]))
        )

    minimums_raw = _keys("minimums", top["minimums"], set(MINIMUM_KEYS))
    minimums: dict[str, float] = {}
    for key, kind in MINIMUM_KEYS.items():
        value = minimums_raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ConfigError(f"minimums.{key}: a non-negative number")
        minimums[key] = kind(value)
    if minimums["cell_attempts"] < 1:
        raise ConfigError("minimums.cell_attempts: at least 1")

    return DeliveryConfig(
        tuple(programs), tuple(milestones), coverage, tuple(breaks), minimums
    )


def load_config(path: str | Path | None = None) -> DeliveryConfig:
    """Load the config file; the packaged one when ``path`` is None."""
    if path is None:
        text = (
            resources.files("axiom_encode")
            .joinpath("data/delivery_targets.yaml")
            .read_text(encoding="utf-8")
        )
    else:
        text = Path(path).read_text(encoding="utf-8")
    return parse_config(yaml.safe_load(text))
