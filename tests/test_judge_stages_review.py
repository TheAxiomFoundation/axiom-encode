"""Keep the screen's documented policy claims consistent with their evidence."""

import csv
import json
import math
from pathlib import Path

import pytest

from axiom_encode.judges import SystemOneClient, disposition, preclassifier

ROOT = Path(__file__).parents[1]
JUDGE_STAGES = ROOT / "docs" / "judge-stages.md"
METHODS_LOG = ROOT / "docs" / "axiom-encode-methods-log.md"
VERIFIER_RUNBOOK = ROOT / "docs" / "encodebench-verifier.md"
VERIFIER = ROOT / "benchmarks" / "verifier"
BOARD = VERIFIER / "boards" / "synthetic_us_v1"
REAL_DEFECTS = VERIFIER / "real_defects_v0"


def _section(text, heading, next_heading):
    return text.split(heading, 1)[1].split(next_heading, 1)[0]


def _page_section(heading):
    """One section of the judge-stages page, with every line break a space."""

    section = _section(JUDGE_STAGES.read_text(), f"### {heading}\n", "\n### ")
    return " ".join(section.split())


def _board():
    return json.loads((BOARD / "board.json").read_text())


def _screen_model_on_the_board():
    return next(row for row in _board()["runners"] if row["runner"] == "jev")


def test_page_gives_no_figure_from_the_unpublished_pilot():
    text = " ".join(JUDGE_STAGES.read_text().split())
    assert "scores were not published" in text
    assert "No published result supports 0.25" in text
    # Figures of the pilot, its calibration run and its live check.
    for figure in (
        "1.000",
        "0.953",
        "0.603",
        "0.546",
        "+0.75",
        "+0.41",
        "+0.09",
        " of 90",
        " of 30",
        "4.5 seconds",
        "535,243",
        "15,196",
    ):
        assert figure not in text


@pytest.mark.parametrize("path", [VERIFIER_RUNBOOK, REAL_DEFECTS / "README.md"])
def test_benchmark_pages_do_not_rest_on_the_unpublished_pilot(path):
    assert "pilot" not in path.read_text().lower()


def test_page_quotes_the_published_board():
    section = _page_section("Placeholder threshold and the evidence behind it")
    with (BOARD / "board.csv").open(newline="") as handle:
        board = {
            row["kind"]: row for row in csv.DictReader(handle) if row["judge"] == "jev"
        }
    ceiling = _board()["false_alarm_ceiling"]
    assert f"Found when at most {ceiling:.0%} of clean modules are flagged" in section
    for label, screen_kind, kind in (
        ("Amount changed", "amount_mismatch", "amount_changed"),
        (
            "Boundary flipped, such as `>=` to `>`",
            "boundary_direction",
            "boundary_flipped",
        ),
        ("Condition dropped", "unrepresented_clause", "conjunct_dropped"),
    ):
        row = board[kind]
        assert (
            f"| {label} | `{screen_kind}` | {float(row['kind_auc']):.3f} "
            f"| {float(row['detection_at_ceiling']):.0%} |"
        ) in section
        pairs = int(row["pairs"])
        assert f"with {pairs} pairs of modules each" in section
        flagged = math.floor(ceiling * pairs + 1e-9)
        assert (
            f"at most {flagged} of that row's {pairs} clean modules are flagged"
            in section
        )
        assert f"tests `{row['model']}`" in section


def test_page_quotes_the_verdict_time_and_cost_from_the_board():
    row = _screen_model_on_the_board()
    assert (
        f"that verdict flagged {row['native_false_alarm_rate']:.0%} of the clean modules"
        in _page_section("Limits")
    )
    cost = _page_section("Cost and latency")
    assert (
        f"`{row['model']}` took a median of {row['median_latency_seconds']:.2f} "
        "seconds per case"
    ) in cost
    assert f"about {100 * row['mean_cost_usd']:.3f} cents" in cost


def test_page_counts_the_recorded_real_defects():
    kinds = json.loads((REAL_DEFECTS / "index.json").read_text())["counts"]["by_kind"]
    assert (
        f"only {kinds['amount_mismatch']} wrong amounts and "
        f"{kinds['boundary_direction']} wrong boundary"
    ) in _page_section("Placeholder threshold and the evidence behind it")


def test_page_does_not_equate_the_screen_with_the_model_on_the_board(monkeypatch):
    monkeypatch.delenv("AXIOM_JUDGE_SCREEN_MODEL", raising=False)
    # The screen names no model, so the SDK picks its default.
    assert SystemOneClient(api_key="unused").model is None
    section = _page_section("Placeholder threshold and the evidence behind it")
    assert "The screen uses `jev-latest` unless a model is set" in section


def test_runbook_claim_that_every_judge_is_over_the_ceiling_matches_the_board():
    board = _board()
    assert (
        "every judge on the committed board flags more clean controls than the "
        "ceiling allows"
    ) in " ".join(VERIFIER_RUNBOOK.read_text().split())
    for row in board["runners"]:
        assert row["native_false_alarm_rate"] > board["false_alarm_ceiling"]


@pytest.mark.parametrize("path", [JUDGE_STAGES, METHODS_LOG])
def test_pilot_documentation_uses_no_local_evidence_pointers(path):
    text = path.read_text()
    if path == METHODS_LOG:
        text = _section(text, "### 2026-09-17:", "\n## ")
    assert "_axiom-runs/jev-" not in text
    assert "foundation mirror" not in text.lower()


def test_methods_log_qualifies_pilot_based_capabilities():
    entry = _section(METHODS_LOG.read_text(), "### 2026-09-17:", "\n## ")
    text = " ".join(entry.lower().split())
    assert "scores were not published" in text
    assert "no published result supports it" in text
    assert "detects reliably" not in text


@pytest.mark.parametrize("stage", ["preclassifier", "disposition"])
def test_successful_deterministic_events_do_not_require_a_judge_model(stage):
    if stage == "preclassifier":
        event = preclassifier.classify(
            {
                "citation": "Act 1134",
                "source_text": "Section 1 is amended by inserting after paragraph (2) the following new subsection.",
            },
            use_llm=False,
        ).event
    else:
        event = disposition.run(
            disposition.Disposition(
                "d",
                "claim",
                residual=1.0,
                records=[{"engine_value": 1, "oracle_value": 2}],
            )
        )
    assert event.model is None
    assert event.verdict.value != "error"
    assert (
        "Every successful event records the judge model" not in JUDGE_STAGES.read_text()
    )


def test_invalid_policy_documentation_distinguishes_cli_from_library():
    text = " ".join(JUDGE_STAGES.read_text().split())
    assert "exit status 2" in text
    assert "before running either judge" in text
    assert "library" in text
    assert "invalid policy" in text.lower()
