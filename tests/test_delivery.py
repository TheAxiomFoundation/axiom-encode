"""Tests of the read-only delivery measurement (axiom_encode.delivery)."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from axiom_encode.delivery.backtest import CellScore, crps, score_cell, summarize
from axiom_encode.delivery.compare import AttemptOutcome, ReferenceMix, compare_versions
from axiom_encode.delivery.config import ConfigError, Program, load_config, parse_config
from axiom_encode.delivery.dimensions import jurisdiction_level, unit_dimensions
from axiom_encode.delivery.landings import (
    DoneEvent,
    module_citations,
    replay_done_events,
)
from axiom_encode.delivery.projection import (
    FULL_TIER_REASON,
    project_milestone,
    project_scope,
    weekly_landed,
)
from axiom_encode.delivery.scope import (
    CorpusUnits,
    LayerScope,
    ProgramScope,
    bundle_scope,
)

T0 = datetime(2026, 9, 1, tzinfo=UTC)
WEEK = timedelta(days=7)


def _config(**minimums):
    document = yaml.safe_load(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("src/axiom_encode/data/delivery_targets.yaml")
        .read_text()
    )
    document["regime_breaks"] = []
    document["minimums"].update(minimums)
    return parse_config(document)


# --- config ---------------------------------------------------------------


def test_packaged_config_holds_the_decided_programs_and_milestones():
    config = load_config()
    assert len(config.programs) == 15
    ids = {p.id for p in config.programs}
    assert {"head-start", "housing-assistance", "ui", "snap", "ssi", "ssp"} <= ids
    bundles = {p.id: (p.bundle, p.layers) for p in config.programs}
    assert bundles["head-start"] == ("head_start", "all")
    assert bundles["housing-assistance"] == ("housing_assistance", "all")
    # the ssi bundle's `us` layer is SSI, its state layers are SSP
    assert bundles["ssi"] == ("ssi", "federal")
    assert bundles["ssp"] == ("ssi", "state")
    assert all(p.bundle is not None for p in config.programs)
    dated = {
        m.id: (m.programs, m.states, m.stage, m.due.isoformat(), m.firmness, m.tier)
        for m in config.milestones
    }
    assert dated["ssi-all-states"] == (
        ("ssi",),
        None,
        "parity",
        "2027-10-31",
        "hard",
        "screener",
    )
    assert dated["ssi-full-bundle"] == (
        ("ssi",),
        None,
        "parity",
        "2027-11-30",
        "hard",
        "full",
    )
    assert dated["ssp-all-states"] == (
        ("ssp",),
        None,
        "parity",
        "2028-03-31",
        "hard",
        "screener",
    )
    assert dated["ssp-full-bundle"] == (
        ("ssp",),
        None,
        "parity",
        "2028-04-30",
        "hard",
        "full",
    )
    assert dated["core-programs-all-states"][-1] == "screener"
    first = next(m for m in config.milestones if m.id == "snap-first-states")
    assert (first.states, first.due.isoformat(), first.firmness) == (
        2,
        "2027-01-31",
        "hard",
    )
    second = next(m for m in config.milestones if m.id == "snap-second-line")
    assert (second.states, second.due.isoformat(), second.firmness) == (
        5,
        "2027-02-28",
        "soft",
    )


def test_config_has_no_free_text_so_no_names():
    """Every string value is a slug, a jurisdiction, a date or the schema id."""
    document = yaml.safe_load(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("src/axiom_encode/data/delivery_targets.yaml")
        .read_text()
    )
    allowed = re.compile(r"^(?:[a-z0-9]+(?:[-_/.][a-z0-9]+)*|\d{4}-\d{2}(?:-\d{2})?)$")

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                assert allowed.match(str(key)), key
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            assert allowed.match(value), value

    walk(document)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["programs"][0].update(note="x"), "unknown keys"),
        (lambda d: d["milestones"][0].update(id="SNAP First"), "not a slug"),
        (lambda d: d.update(owner="someone"), "unknown keys"),
        (lambda d: d["milestones"][0].update(programs=["nope"]), "declared"),
        (lambda d: d["milestones"][0].update(due="end of January"), "ISO date"),
        (lambda d: d["milestones"][0].update(tier="tier2"), "tier: one of"),
    ],
)
def test_config_schema_is_closed(mutate, message):
    document = yaml.safe_load(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("src/axiom_encode/data/delivery_targets.yaml")
        .read_text()
    )
    mutate(document)
    with pytest.raises(ConfigError, match=message):
        parse_config(document)


# --- landings -------------------------------------------------------------


def test_empty_module_counts_nothing_and_rules_count_their_citations():
    empty = "module:\n  source_verification:\n    corpus_citation_paths: [us/a]\nrules: []\n"
    assert module_citations(empty) == frozenset()
    full = (
        "module:\n  source_verification:\n    corpus_citation_paths: [us/a]\n"
        "rules:\n  - name: x\n    metadata:\n      corpus_citation_path: us/b\n"
    )
    assert module_citations(full) == {"us/a", "us/b"}
    deferred = "module:\n  deferred_outputs: [y]\n  source_verification:\n    corpus_citation_paths: [us/c]\n"
    assert module_citations(deferred) == {"us/c"}


def _git(repo: Path, *args: str, when: datetime | None = None) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": os.environ.get("PATH", ""),
    }
    if when is not None:
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = when.isoformat()
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, env=env
    )


def _module(*paths: str) -> str:
    listed = ", ".join(paths)
    return f"module:\n  source_verification:\n    corpus_citation_paths: [{listed}]\nrules:\n  - name: r\n"


def test_replay_takes_units_back_when_a_module_stops_citing_them(tmp_path):
    repo = tmp_path / "rs"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    target = repo / "us" / "statutes" / "m.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(_module("us/a", "us/b"))
    (repo / "us" / "statutes" / "m.test.yaml").write_text(_module("us/z"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "add", when=T0)
    target.write_text(_module("us/a"))
    _git(repo, "commit", "-qam", "narrow", when=T0 + WEEK)
    target.unlink()
    _git(repo, "commit", "-qam", "remove", when=T0 + 2 * WEEK)

    events = replay_done_events(repo, "main")
    assert [(e.citation, e.delta) for e in events] == [
        ("us/a", 1),
        ("us/b", 1),
        ("us/b", -1),
        ("us/a", -1),
    ]
    assert events[0].at == T0
    assert all(e.citation != "us/z" for e in events)  # test files never count


# --- scope ----------------------------------------------------------------


def _corpus(*paths: str) -> CorpusUnits:
    return CorpusUnits(tuple(sorted(paths)), {p: 100 for p in paths}, "test")


def test_bundle_scope_reads_units_under_in_scope_documents_and_flags_missing_text():
    bundle = {
        "layers": [
            {
                "jurisdiction": "us",
                "screener": [
                    {"key": "a", "citation_path": "us/statute/1", "scope": "in"},
                    {"key": "b", "citation_path": "us/statute/2", "scope": "excluded"},
                ],
            },
            {
                "jurisdiction": "us-az",
                "screener": [
                    {"key": "c", "citation_path": "us-az/manual/x", "scope": "in"},
                    {
                        "key": "https://example.invalid/doc",
                        "citation_path": None,
                        "scope": "in",
                    },
                ],
            },
        ]
    }
    corpus = _corpus(
        "us/statute/1/a",
        "us/statute/1/b",
        "us/statute/10/a",
        "us/statute/2/a",
        "us-az/manual/x/1",
    )
    everything = bundle_scope(Program("p", "p", "all"), bundle, corpus, "v")
    assert everything.layers["us"].units == {
        "us/statute/1/a",
        "us/statute/1/b",
    }  # not us/statute/10
    assert everything.layers["us-az"].not_ingested == ["https://example.invalid/doc"]
    assert bundle_scope(
        Program("p", "p", "state"), bundle, corpus, "v"
    ).layers.keys() == {"us-az"}
    assert bundle_scope(
        Program("p", "p", "federal"), bundle, corpus, "v"
    ).layers.keys() == {"us"}
    assert (
        bundle_scope(Program("p", None, "all"), None, corpus, None).basis == "unknown"
    )


# --- projection: no fake dates --------------------------------------------


def _scope(
    units: set[str], not_ingested: list[str] | None = None, code: str = "us"
) -> ProgramScope:
    scope = ProgramScope("p", "p", "bundle-tier1", "v")
    scope.layers[code] = LayerScope(code, set(units), list(not_ingested or []))
    return scope


def _weekly_events(
    units: list[str], per_week: list[int], start: datetime = T0
) -> list[DoneEvent]:
    events: list[DoneEvent] = []
    it = iter(units)
    for week, count in enumerate(per_week):
        for _ in range(count):
            events.append(
                DoneEvent(start + week * WEEK + timedelta(hours=1), next(it), 1, "c")
            )
    return events


def test_unknown_scope_gets_no_date():
    config = _config()
    result = project_scope(
        config,
        ProgramScope("head-start", None, "unknown", None),
        [],
        T0,
        T0,
        rng=random.Random(0),
    )
    assert result["landed"] == {
        "status": "no_date",
        "reason": "no scope: no program bundle",
    }
    assert all(
        result[stage]["status"] == "no_date"
        for stage in ("compiled", "served", "parity")
    )


def test_too_short_a_regime_gets_no_date_and_says_why():
    config = _config(regime_weeks=6, regime_nonzero_weeks=3)
    units = [f"us/u{i}" for i in range(100)]
    events = _weekly_events(units, [5, 5, 5])
    cutoff = T0 + 3 * WEEK
    result = project_scope(
        config, _scope(set(units)), events, cutoff, T0, rng=random.Random(0)
    )
    assert result["landed"]["status"] == "no_date"
    assert "3 complete weeks (minimum 6)" in result["landed"]["reason"]


def test_missing_text_blocks_the_date_and_keeps_the_ingested_part():
    config = _config(regime_weeks=2, regime_nonzero_weeks=2)
    units = [f"us/u{i}" for i in range(40)]
    events = _weekly_events(units, [5] * 6)
    cutoff = T0 + 6 * WEEK
    result = project_scope(
        config,
        _scope(set(units), ["us/missing"]),
        events,
        cutoff,
        T0,
        rng=random.Random(0),
    )
    assert result["landed"]["status"] == "no_date"
    assert result["landed"]["reason"] == "1 in-scope documents not ingested"
    part = result["landed"]["ingested_part"]
    assert part["status"] == "date" and part["p50_weeks"] == 2  # 10 left at 5 a week


def test_milestone_parity_has_no_date_and_landed_part_waits_for_federal():
    config = _config(regime_weeks=2, regime_nonzero_weeks=2)
    from datetime import date

    from axiom_encode.delivery.config import Milestone

    federal = [f"us/f{i}" for i in range(20)]
    az = [f"us-az/a{i}" for i in range(4)]
    events = _weekly_events(federal, [2] * 6) + _weekly_events(az, [1, 1, 1, 1, 0, 0])
    events.sort(key=lambda e: e.at)
    scope = ProgramScope("p", "p", "bundle-tier1", "v")
    scope.layers["us"] = LayerScope("us", set(federal))
    scope.layers["us-az"] = LayerScope("us-az", set(az))
    milestone = Milestone("m", ("p",), 1, "parity", date(2026, 12, 31), "hard")
    result = project_milestone(
        config,
        milestone,
        {"p": scope},
        events,
        T0 + 6 * WEEK,
        T0,
        rng=random.Random(0),
        simulations=200,
    )
    assert result["stage_date"]["status"] == "no_date"
    # Arizona is done; the federal layer (8 left at 2 a week) sets the landed part.
    assert result["landed_part"]["p50_weeks"] == 4
    assert result["tier"] == "screener"

    # The same milestone on the full bundle tier has no measured scope: the
    # screener-tier date must not be shown for it.
    full = project_milestone(
        config,
        replace(milestone, tier="full"),
        {"p": scope},
        events,
        T0 + 6 * WEEK,
        T0,
        rng=random.Random(0),
        simulations=200,
    )
    assert full["tier"] == "full"
    assert full["landed_part"] == {"status": "no_date", "reason": FULL_TIER_REASON}
    assert FULL_TIER_REASON in full["stage_date"]["reason"]


# --- backtest: it must be able to fail -------------------------------------


def test_crps_of_a_point_forecast_is_its_absolute_error():
    assert crps([10.0] * 5, 13.0) == pytest.approx(3.0)


def test_backtest_flags_a_regime_change_outside_the_band():
    """10 a week before the cutoff, 50 a week after: the band must miss."""
    config = _config()
    units = [f"us/u{i}" for i in range(1000)]
    events = _weekly_events(units, [10] * 8 + [50] * 4)
    cutoff = T0 + 8 * WEEK
    cell = score_cell(
        config,
        cutoff=cutoff,
        horizon=cutoff + 4 * WEEK,
        program="p",
        layer="all",
        units=set(units),
        events=events,
        history_start=T0,
        rng=random.Random(0),
        simulations=500,
    )
    assert cell.actual == 280 and cell.done_at_cutoff == 80
    assert not cell.in_band
    assert cell.model_crps > 100


def test_backtest_inside_the_band_when_the_pace_holds():
    config = _config()
    units = [f"us/u{i}" for i in range(1000)]
    events = _weekly_events(units, [10, 12, 8, 10, 11, 9, 10, 10, 10, 11, 9, 10])
    cutoff = T0 + 8 * WEEK
    cell = score_cell(
        config,
        cutoff=cutoff,
        horizon=cutoff + 4 * WEEK,
        program="p",
        layer="all",
        units=set(units),
        events=events,
        history_start=T0,
        rng=random.Random(0),
        simulations=500,
    )
    assert cell.in_band


# --- cross-version comparison: the mix problem -----------------------------


def _attempts(
    version: str, cell: tuple[str, ...], passed: int, total: int
) -> list[AttemptOutcome]:
    return [AttemptOutcome(version, cell, i < passed) for i in range(total)]


EASY = ("state", "manual", "s")
HARD = ("federal", "regulation", "l")


def test_raw_rates_differ_by_mix_alone_and_standardization_removes_it():
    # Same per-cell rates (25% easy, 5% hard); version A drew mostly easy units,
    # version B mostly hard ones: raw 19% vs 10%.
    a = _attempts("A", EASY, 70, 280) + _attempts("A", HARD, 6, 120)
    b = _attempts("B", EASY, 25, 100) + _attempts("B", HARD, 15, 300)
    raw_a = sum(o.passed for o in a) / len(a)
    raw_b = sum(o.passed for o in b) / len(b)
    assert round(raw_a, 2) == 0.19 and round(raw_b, 2) == 0.10
    mix = ReferenceMix("ref", {EASY: 0.5, HARD: 0.5})
    result = compare_versions(a + b, "A", "B", mix, min_attempts=20, min_coverage=0.8)
    assert result["comparable"] is True
    assert result["difference"] == pytest.approx(0.0)


def test_comparison_is_refused_when_one_version_never_saw_part_of_the_mix():
    a = _attempts("A", EASY, 50, 200) + _attempts("A", HARD, 5, 100)
    b = _attempts("B", HARD, 15, 300)  # B never ran an easy unit
    mix = ReferenceMix("ref", {EASY: 0.5, HARD: 0.5})
    result = compare_versions(a + b, "A", "B", mix, min_attempts=20, min_coverage=0.8)
    assert result["comparable"] is False
    assert result["reason"].startswith("not comparable: mix differs")
    assert "standardized_pass_rate" not in result


# --- dimensions -----------------------------------------------------------


def test_dimensions_from_path_size_and_text():
    assert jurisdiction_level("us/regulation/7/273/9") == ("federal", "us")
    assert jurisdiction_level("us-az/manual/des/faa5/x") == ("state", "us-az")
    assert jurisdiction_level("us-co-denver/policy/x") == ("local", "us-co-denver")
    block = unit_dimensions(
        "us-az/manual/des/faa5/x", chars=900, scope_version="snap@abc"
    )
    assert (block["level"], block["source_kind"], block["size_band"]) == (
        "state",
        "manual",
        "m",
    )
    assert block["xrefs"] == "unknown"  # no text, no guess
    table = "Size  Amount\n1  $291\n2  $535\n3  $766\n"
    assert unit_dimensions("us/guidance/usda/x", text=table)["source_kind"] == "table"


def test_milestone_names_the_state_layers_that_cannot_be_dated():
    from datetime import date

    from axiom_encode.delivery.config import Milestone

    config = _config(regime_weeks=2, regime_nonzero_weeks=2)
    federal = [f"us/f{i}" for i in range(20)]
    events = _weekly_events(federal, [2] * 6)
    scope = ProgramScope("p", "p", "bundle-tier1", "v")
    scope.layers["us"] = LayerScope("us", set(federal))
    scope.layers["us-az"] = LayerScope("us-az", {"us-az/a"}, ["us-az/missing"])
    scope.layers["us-ny"] = LayerScope("us-ny", {"us-ny/a"})  # nothing ever landed
    milestone = Milestone("m", ("p",), 1, "landed", date(2026, 12, 31), "hard")
    result = project_milestone(
        config,
        milestone,
        {"p": scope},
        events,
        T0 + 6 * WEEK,
        T0,
        rng=random.Random(0),
        simulations=50,
        enforce_minimums=False,
    )
    assert result["landed_part"] == {
        "status": "no_date",
        "reason": (
            "p: 0 of 2 state layers can be dated, 1 needed"
            " (1 documents not ingested, 1 no landings in the current regime)"
        ),
    }


def test_minimums_apply_to_each_state_layer_of_a_milestone():
    """Federal passes the gate; a state with one landing ever must not get a date."""
    from datetime import date

    from axiom_encode.delivery.config import Milestone

    config = _config(regime_weeks=6, regime_nonzero_weeks=3)
    federal = [f"us/f{i}" for i in range(40)]
    az = [f"us-az/a{i}" for i in range(5)]
    events = _weekly_events(federal, [2] * 6) + _weekly_events(az, [0, 0, 0, 0, 0, 1])
    events.sort(key=lambda e: e.at)
    scope = ProgramScope("p", "p", "bundle-tier1", "v")
    scope.layers["us"] = LayerScope("us", set(federal))
    scope.layers["us-az"] = LayerScope("us-az", set(az))
    milestone = Milestone("m", ("p",), 1, "landed", date(2027, 12, 31), "hard")
    args = (config, milestone, {"p": scope}, events, T0 + 6 * WEEK, T0)
    result = project_milestone(*args, rng=random.Random(0), simulations=50)
    assert result["landed_part"]["status"] == "no_date"
    assert "weeks with landings (minimum 3)" in result["landed_part"]["reason"]
    diagnostic = project_milestone(
        *args, rng=random.Random(0), simulations=50, enforce_minimums=False
    )
    assert diagnostic["landed_part"]["status"] == "date"
    assert diagnostic["landed_part"]["gate"]  # a diagnostic date is always marked


def test_week_boundary_event_belongs_to_the_week_it_ends():
    events = [
        DoneEvent(T0 + WEEK, "us/a", 1, "c"),
        DoneEvent(T0 + 2 * WEEK, "us/b", 1, "c"),
    ]
    assert weekly_landed(events, {"us/a", "us/b"}, T0, T0 + 2 * WEEK) == (1, 1)


def _cell(**overrides) -> CellScore:
    values = dict(
        cutoff="2026-12-01",
        program="p",
        layer="all",
        units=10,
        done_at_cutoff=0,
        actual=0,
        p10=0.0,
        p50=0.0,
        p90=0.0,
        in_band=True,
        model_crps=0.0,
        model_abs_error=0.0,
        baseline=0.0,
        baseline_abs_error=0.0,
        gate=None,
        regime_weeks=6,
        regime_landed=0,
        horizon="2026-12-15T00:00:00+00:00",
    )
    values.update(overrides)
    return CellScore(**values)


def test_summary_can_say_the_model_loses_and_does_not_count_flat_cells_as_skill():
    cells = [
        _cell(program="a"),  # nothing before, nothing after: zero-width band
        _cell(
            program="b",
            actual=9,
            p10=1,
            p50=2,
            p90=4,
            in_band=False,
            model_crps=6.0,
            baseline=8.0,
            baseline_abs_error=1.0,
            regime_landed=3,
        ),
        _cell(program="c", layer="us-az", actual=5, regime_landed=0),  # not active
    ]
    (program,) = summarize(cells)
    assert program["cells"] == "program"
    assert program["model_beats_baseline"] is False
    assert program["in_band_share"] == 0.5
    assert (program["band_with_width"], program["in_band_share_with_width"]) == (1, 0.0)
    assert (program["moved"], program["moved_in_band"]) == (1, 0)


def test_replay_nets_a_moved_module_and_counts_a_unit_while_any_module_cites_it(
    tmp_path,
):
    repo = tmp_path / "rs"
    (repo / "us" / "x").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "us" / "x" / "a.yaml").write_text(_module("us/u"))
    (repo / "us" / "x" / "b.yaml").write_text(_module("us/u", "us/v"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "two citers", when=T0)
    # A move inside one commit: no take-back and give-again pair.
    (repo / "us" / "x" / "b.yaml").rename(repo / "us" / "x" / "c.yaml")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "move", when=T0 + WEEK)
    # A side branch merged into main: its change lands at the merge commit.
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "us" / "x" / "c.yaml").unlink()
    _git(repo, "commit", "-qam", "drop c", when=T0 + 2 * WEEK)
    _git(repo, "checkout", "-q", "main")
    (repo / "README").write_text("x")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main moves on", when=T0 + 3 * WEEK)
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side", when=T0 + 4 * WEEK)

    events = replay_done_events(repo, "main")
    assert [(e.citation, e.delta, e.at) for e in events] == [
        ("us/u", 1, T0),
        ("us/v", 1, T0),
        ("us/v", -1, T0 + 4 * WEEK),  # us/u stays done: a.yaml still cites it
    ]


def test_config_refuses_zero_cell_attempts():
    document = yaml.safe_load(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("src/axiom_encode/data/delivery_targets.yaml")
        .read_text()
    )
    document["minimums"]["cell_attempts"] = 0
    with pytest.raises(ConfigError, match="cell_attempts"):
        parse_config(document)


def test_backtest_counts_the_actual_over_the_same_whole_weeks_as_the_forecast():
    config = _config()
    units = [f"us/u{i}" for i in range(100)]
    events = _weekly_events(units, [3] * 8)
    cutoff = T0 + 6 * WEEK
    late = DoneEvent(cutoff + 2 * WEEK + timedelta(days=3), "us/u99", 1, "c")
    cell = score_cell(
        config,
        cutoff=cutoff,
        horizon=cutoff + 2 * WEEK + timedelta(days=4),
        program="p",
        layer="all",
        units=set(units),
        events=events + [late],
        history_start=T0,
        rng=random.Random(0),
        simulations=50,
    )
    assert cell.horizon == (cutoff + 2 * WEEK).isoformat()
    assert cell.actual == 24  # the event in the leftover days is not counted


def test_replay_keeps_commit_order_when_a_committer_time_goes_back(tmp_path):
    repo = tmp_path / "rs"
    (repo / "us" / "x").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "us" / "x" / "m.yaml").write_text(_module("us/a"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "add", when=T0 + WEEK)
    (repo / "us" / "x" / "m.yaml").unlink()
    _git(repo, "commit", "-qam", "remove", when=T0)  # earlier than its parent
    events = replay_done_events(repo, "main")
    assert [(e.delta, e.at) for e in events] == [(1, T0 + WEEK), (-1, T0 + WEEK)]


def test_read_attempts_drops_runner_note_records(tmp_path):
    from axiom_encode.delivery.attempts import ATTEMPT_SCHEMA, read_attempts

    rows = [
        {
            "schema": ATTEMPT_SCHEMA,
            "citation": "us/a",
            "outcome": "already_cited_on_main",
        },
        {
            "schema": ATTEMPT_SCHEMA,
            "citation": "us/a",
            "outcome": "review_retry_not_run",
        },
        {"schema": ATTEMPT_SCHEMA, "citation": "us/a", "outcome": "refused"},
        {"schema": ATTEMPT_SCHEMA, "citation": "us/a", "outcome": "rate_limited"},
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    facts = list(read_attempts([path]))
    assert [f["outcome"] for f in facts] == ["refused"]
