"""The State-law input bullets reach only federal units that read State law."""

from __future__ import annotations

import dataclasses

import pytest

from axiom_encode.harness.evals import (
    EvalContextFile,
    _build_eval_prompt,
    _state_law_input_instruction,
)
from tests.test_repair_overlay_failure_is_retryable import _make_workspace

UNIT = "us/regulation/7/999/4"


@pytest.mark.parametrize(
    "source",
    [
        "The maximum amount is the maximum amount under the applicable State law.",
        "suitable work (as defined under the State law) is available",
        "The State must determine the area under its State UC law.",
        "as provided in the State unemployment compensation law",
        "the time limits of the State's laws",
        "the State’s law",
        "a period set by the laws of the State",
    ],
)
def test_a_federal_unit_that_reads_state_law_gets_the_bullets(source):
    text = _state_law_input_instruction(source, UNIT)
    assert "_under_state_law" in text
    assert text.startswith("\n- ") and text.endswith("\n")


@pytest.mark.parametrize(
    ("source", "unit"),
    [
        ("The State agency shall send a notice.", UNIT),
        ("A State lawfully pays the amount.", UNIT),
        ("The State plan sets the amount.", UNIT),
        ("Interstate law applies.", UNIT),
        ("The amount under the State law.", "us-az/statute/46/207"),
        ("The amount under the State law.", None),
    ],
)
def test_other_units_get_no_text(source, unit):
    assert _state_law_input_instruction(source, unit) == ""


def _prompt(tmp_path, source: str) -> str:
    workspace = _make_workspace(tmp_path)
    workspace.source_text_file.write_text(source)
    workspace = dataclasses.replace(
        workspace,
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": UNIT}
        },
    )
    context: list[EvalContextFile] = []
    return _build_eval_prompt(
        "7 CFR 999.4",
        "cold",
        workspace,
        context,
        target_file_name="4.yaml",
        include_tests=True,
        runner_backend="openai",
    )


def test_the_prompt_changes_only_by_the_bullets(tmp_path):
    source = "The limit is the limit under the State law.\n"
    prompt = _prompt(tmp_path / "a", source)
    bullets = _state_law_input_instruction(source, UNIT)
    assert prompt.count(bullets) == 1
    other = _prompt(tmp_path / "b", "The limit is $50.\n")
    assert "_under_state_law" not in other
