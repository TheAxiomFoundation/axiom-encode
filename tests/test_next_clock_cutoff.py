"""Next whole-hour effectiveness after indexing, from local run b7044004."""

from __future__ import annotations

import functools
from datetime import datetime, timedelta

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

UNIT = "us-nd/statute/57/57-38-49"
SOURCE = "The notice of lien is effective as of eight a.m. next following the indexing of the notice."


def _prompt(tmp_path, text, complete):
    path = tmp_path / "source.txt"
    path.write_text(text)
    workspace = evals.EvalWorkspace(
        root=tmp_path,
        source_text_file=path,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": UNIT}
        },
    )
    return evals._build_eval_prompt(
        citation=UNIT,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="57-38-49.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


def test_clock_guidance_reaches_complete_source_prompt(tmp_path):
    prompt = " ".join(_prompt(tmp_path, SOURCE, True).split())
    assert "declare the source hour as a named Integer parameter" in prompt
    assert "date_add_days(event_date, 1)" in prompt
    assert "before, at and after the stated hour" in prompt
    assert "For a clock time next following" not in _prompt(tmp_path, SOURCE, False)


@pytest.mark.parametrize(
    "text",
    [
        "The notice is effective on filing.",
        "The office opens at eight a.m. next following a holiday.",
        "File within eight hours.",
        "The notice is effective at 8:30 a.m. next following receipt.",
        "The change is effective at 13 p.m. next following receipt.",
        "The notice is effective as of eight a.m. on the specified date.",
    ],
)
def test_other_time_expressions_leave_the_prompt_unchanged(text):
    assert not evals._next_clock_cutoff_guidance(text)


def test_numeric_clock_with_line_wrap():
    assert evals._next_clock_cutoff_guidance(
        "The order takes effect at 12:00 PM next\nfollowing service."
    )


def test_numeric_gate_still_requires_the_hour():
    occurrences = sc.complete_source_numeric_recall_occurrences(
        SOURCE,
        corpus_citation_path=UNIT,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text,
            profile=vp._numeric_profile_for_citation_path(UNIT),
        ),
    )
    assert [item.value for item in occurrences] == [8]


# Independent executable example for the timing sentence only. "Next following"
# is interpreted here as strictly after indexing, including exact equality.
FORMULA = """indexed and (
    (index_hour < effective_hour and
     (check_date > index_date or (check_date == index_date and check_hour >= effective_hour)))
    or (index_hour >= effective_hour and
        (check_date > date_add_days(index_date, 1)
         or (check_date == date_add_days(index_date, 1) and check_hour >= effective_hour)))
)"""
FACTS = {
    "indexed": "Boolean",
    "index_date": "Date",
    "index_hour": "Integer",
    "check_date": "Date",
    "check_hour": "Integer",
}


def _timing_example():
    def rule(name, kind, dtype, formula):
        return {
            "name": name,
            "kind": kind,
            "dtype": dtype,
            "period": "Day",
            "source": UNIT,
            "versions": [{"effective_from": "0001-01-01", "formula": formula}],
        }

    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": UNIT}},
        "inputs": [
            {"name": k, "entity": "LienNotice", "period": "Day", "dtype": v}
            for k, v in FACTS.items()
        ],
        "rules": [
            rule("effective_hour", "parameter", "Integer", "8"),
            {
                **rule("effective", "derived", "Judgment", FORMULA),
                "entity": "LienNotice",
            },
        ],
    }


def _timing_cases():
    prefix = "us-nd:statutes/57/57-38-49#"
    for number, (start, check, indexed) in enumerate(
        [
            ("2026-07-16 07:59", "2026-07-16 07:59", True),
            ("2026-07-16 07:59", "2026-07-16 08:00", True),
            ("2026-07-16 07:59", "2026-07-17 03:00", True),
            ("2026-07-16 08:00", "2026-07-16 08:00", True),
            ("2026-07-16 08:00", "2026-07-17 07:59", True),
            ("2026-07-16 08:00", "2026-07-17 08:00", True),
            ("2026-07-16 08:01", "2026-07-16 12:00", True),
            ("2026-07-16 09:01", "2026-07-17 07:59", True),
            ("2026-07-16 09:01", "2026-07-17 08:00", True),
            ("2026-07-16 22:15", "2026-07-18 02:01", True),
            ("2026-12-31 23:59", "2027-01-01 08:00", True),
            ("2026-07-16 06:30", "2026-07-17 08:01", False),
            ("2026-07-16 06:30", "2026-07-15 08:01", True),
        ]
    ):
        event = datetime.fromisoformat(start)
        now = datetime.fromisoformat(check)
        threshold = event.replace(hour=8, minute=0)
        if threshold <= event:
            threshold += timedelta(days=1)
        expected = indexed and now >= threshold
        values = (indexed, start[:10], event.hour, check[:10], now.hour)
        yield {
            "name": f"cutoff_{number}",
            "period": {
                "period_kind": "custom",
                "name": "day",
                "start": check[:10],
                "end": check[:10],
            },
            "input": {
                prefix + "input." + k: v for k, v in zip(FACTS, values, strict=True)
            },
            "output": {prefix + "effective": "holds" if expected else "not_holds"},
        }


def test_cutoff_example_runs_on_engine(tmp_path, real_engine):
    from axiom_encode.cli import _rulespec_companion_test_failures

    root = tmp_path / "rulespec-us" / "us-nd"
    module = root / "statutes/57/57-38-49.yaml"
    module.parent.mkdir(parents=True)
    tests = module.with_suffix(".test.yaml")
    module.write_text(yaml.safe_dump(_timing_example(), sort_keys=False))
    tests.write_text(yaml.safe_dump(list(_timing_cases()), sort_keys=False))
    assert not _rulespec_companion_test_failures(
        tests, root=root, axiom_rules_path=real_engine.root
    )
