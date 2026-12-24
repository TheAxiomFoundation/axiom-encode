"""Keep the screen's documented policy claims consistent with their evidence."""

import csv
from pathlib import Path

import pytest

from axiom_encode.judges import disposition, preclassifier

JUDGE_STAGES = Path(__file__).parents[1] / "docs" / "judge-stages.md"
METHODS_LOG = Path(__file__).parents[1] / "docs" / "axiom-encode-methods-log.md"
BOARD = (
    Path(__file__).parents[1]
    / "benchmarks"
    / "verifier"
    / "boards"
    / "synthetic_us_v1"
    / "board.csv"
)


def _section(text, heading, next_heading):
    return text.split(heading, 1)[1].split(next_heading, 1)[0]


def test_page_gives_no_figure_from_the_unpublished_pilot():
    text = " ".join(JUDGE_STAGES.read_text().split())
    assert "scores were not published" in text
    assert "No published result supports 0.25" in text
    # Figures of the pilot, its calibration run and its live check.
    for figure in ("0.953", "0.603", "0.546", " of 90", " of 30", "535,243", "15,196"):
        assert figure not in text


def test_page_quotes_the_published_board():
    section = _section(
        JUDGE_STAGES.read_text(),
        "### Placeholder threshold and the evidence behind it",
        "### ",
    )
    with BOARD.open(newline="") as handle:
        board = {
            row["kind"]: row for row in csv.DictReader(handle) if row["judge"] == "jev"
        }
    for label, kind in (
        ("Amount changed", "amount_changed"),
        ("Boundary flipped", "boundary_flipped"),
        ("Condition dropped", "conjunct_dropped"),
    ):
        row = board[kind]
        assert row["pairs"] == "30"
        assert (
            f"| {label} | {float(row['kind_auc']):.3f} "
            f"| {float(row['detection_at_ceiling']):.0%} |"
        ) in section
    assert row["model"] in section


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
