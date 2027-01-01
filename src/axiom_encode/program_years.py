"""Which years of a document an assembled program loads, and as which rules.

A table that is published every year is encoded as one module for each year, and
the modules use the same rule names. ``.axiom/dated-rule-series.json`` declares
the years of one document. An assembled program that loads a module of one year
loads the later declared years too, and their rules of one name are one rule
with dated versions.

The join and each of its refusals are ``program_year_join``, which the build and
the validator use as well. Nothing here decides whether two rules are one.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axiom_encode.dated_rule_join import (
    SERIES_PATH,
    DatedRuleJoinError,
    Join,
    Series,
    load_series,
)
from axiom_encode.program_year_join import join_program_years

#: What to do about two homes of one name that are two years of one document.
HOW_TO_DECLARE = (
    f"If they are years of one document, declare it in {SERIES_PATH}: for each year "
    "its first and last day, the page that states them, and every module of that year"
)


@dataclass(frozen=True)
class Years:
    """The yearly series that a checkout declares."""

    root: Path | None = None
    series: tuple[Series, ...] = ()

    def modules(self) -> tuple[str, ...]:
        return tuple(
            module
            for item in self.series
            for period in item.periods
            for module in period.modules
        )

    def missing(self, scope: Collection[str]) -> list[str]:
        """The modules that ``scope`` lacks of the years that it has to load.

        Those are every year from the first one that it loads. A program that
        loads the last declared year alone lacks nothing.
        """

        loaded = set(scope)
        found: set[str] = set()
        for item in self.series:
            years = [set(period.modules) for period in item.periods]
            first = next((i for i, year in enumerate(years) if year & loaded), None)
            if first is not None and first < len(years) - 1:
                found |= set().union(*years[first:]) - loaded
        return sorted(found)

    def declared_until(self, scope: Collection[str]) -> list[tuple[str, str]]:
        """Each series of which ``scope`` holds a year, and its last declared day."""

        return [
            (item.id, str(item.periods[-1].end))
            for item in self.series
            if any(set(period.modules) & set(scope) for period in item.periods)
        ]

    def one_rule(self, homes: Iterable[str]) -> bool:
        """True when each module of ``homes`` is another year of one series."""

        wanted = list(homes)
        for item in self.series:
            years = [
                [i for i, period in enumerate(item.periods) if home in period.modules]
                for home in wanted
            ]
            if all(years) and len({year[0] for year in years}) == len(wanted):
                return True
        return False

    def copies(self, rule: str) -> set[str]:
        """The addresses of ``rule`` in its own year and in the other declared ones."""

        file, sign, name = rule.partition("#")
        found = {rule}
        for item in self.series:
            years = [set(period.modules) for period in item.periods]
            if any(file in year for year in years):
                others = set().union(*(year for year in years if file not in year))
                found |= {f"{other}{sign}{name}" for other in others}
        return found

    def join(self, scope: Sequence[str]) -> Join | None:
        """The rules of the years that ``scope`` loads; ``None`` for one year."""

        if self.root is None:
            return None
        return join_program_years(self.root, self.series, scope)


def load_years(root: Path) -> Years:
    """The declared series; raises ``DatedRuleJoinError`` for a bad declaration."""

    path = root / SERIES_PATH
    if path.is_symlink():
        raise DatedRuleJoinError(f"{SERIES_PATH} is a symbolic link")
    try:
        return Years(root=root, series=load_series(root))
    except (OSError, ValueError) as error:
        raise DatedRuleJoinError(f"{SERIES_PATH}: {error}") from error


def joined_homes(
    join: Join, rules: Mapping[str, Collection[str]]
) -> dict[str, set[str]]:
    """Each joined name -> the modules whose rules became the one rule.

    ``rules`` gives the rule names of each module as its file states them.
    """

    homes: dict[str, set[str]] = {}
    for entry in join.report:
        members: list[Any] = [
            module for period in entry["periods"] for module in period["modules"]
        ]
        for name in entry["joined_rules"]:
            homes[name] = {m for m in members if name in rules.get(m, ())}
    return homes
