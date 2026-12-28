"""Modules of the text shown beside a unit, in the encoder's context.

A module refers to a limit that another paragraph states: it imports the outcome
when that paragraph is encoded. The encoder can import only what its context has.
"""

import json
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.context_budget import (
    ContextBudgetEntry,
    ContextPriority,
    plan_context_budget,
)
from tests.test_cfr_cited_section_context import _DEFERRED, _live, _write
from tests.test_evals import _canonical_rulespec_content_root

UNIT = "us/regulation/7/273/24/a/1"
TARGET = Path("regulations/7-cfr/273/24/a/1.yaml")
SECTION = "us/regulation/7/273/24"


def _shown(*paths: str) -> sc.SurroundingContext:
    return sc.SurroundingContext(
        limiting=tuple(sc.LimitingText(path, "", ("Text.",)) for path in paths)
    )


@pytest.fixture
def part(tmp_path):
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
    return root / "regulations" / "7-cfr" / "273"


def _select(part, context, base=()):
    root = part.parents[2]
    files = evals._select_limiting_context_files(
        UNIT, context, root, base_selected=list(base), target_rel=TARGET
    )
    return [path.relative_to(part).as_posix() for path, _kind in files]


def test_the_module_of_a_shown_paragraph_is_given_without_its_test(part):
    _write(part / "24/b/2.yaml", _live("good_cause"))
    _write(part / "24/b/2.test.yaml", "[]\n")
    assert _select(part, _shown(f"{SECTION}/b/2")) == ["24/b/2.yaml"]
    assert _select(part, None) == _select(part, _shown()) == []


def test_a_shown_paragraph_without_a_module_uses_the_nearest_one(part):
    _write(part / "24/b.yaml", _live("exemptions"))
    _write(part / "24/c/1.yaml", _live("waiver"))
    # (b)(2) stands in (b); (c) is encoded by its paragraph.
    shown = _shown(f"{SECTION}/b/2", f"{SECTION}/c")
    assert _select(part, shown) == ["24/b.yaml", "24/c/1.yaml"]


def test_a_module_that_also_encodes_the_unit_is_not_given(part):
    # Known bad: 273/24.yaml encodes the whole section, with this unit.
    _write(part / "24.yaml", _live("whole_section"))
    _write(part / "24/a/1.yaml", _live("old_module_of_the_unit"))
    assert _select(part, _shown(f"{SECTION}/b/2", UNIT)) == []


def test_a_module_that_imports_the_unit_or_has_no_rule_is_not_given(part):
    _write(part / "24/a/1.yaml", _live("work_hours"))
    step = "us:regulations/7-cfr/273/24/d"
    _write(part / "24/d.yaml", _live("d", imports=("us:regulations/7-cfr/273/24/a/1",)))
    _write(part / "24/b/2.yaml", _live("good_cause", imports=(step,)))
    _write(part / "24/c.yaml", _DEFERRED)
    assert _select(part, _shown(f"{SECTION}/b/2", f"{SECTION}/c")) == []


def test_the_bounds_hold_and_a_present_module_is_not_given_again(part):
    paths = []
    for letter in "bcdefgh":
        paths.append(_write(part / f"24/{letter}.yaml", _live(f"rule_{letter}")))
    shown = _shown(*(f"{SECTION}/{letter}" for letter in "bcdefgh"))
    assert _select(part, shown) == [f"24/{letter}.yaml" for letter in "bcdef"]
    assert _select(part, shown, base=paths[:2]) == [
        f"24/{letter}.yaml" for letter in "defgh"
    ]
    # A module that is too long does not stop the next one.
    paths[0].write_text(_live("rule_b") + "# " + "x" * 30_000 + "\n")
    assert _select(part, shown)[0] == "24/c.yaml"


def test_no_present_context_drops_out_for_these_modules():
    entries = [
        ContextBudgetEntry(chars=60, priority=ContextPriority.LIMITING),
        ContextBudgetEntry(chars=60, priority=ContextPriority.PRECEDENT),
        ContextBudgetEntry(chars=30, priority=ContextPriority.TEST, module_index=1),
    ]
    plan = plan_context_budget(
        entries, interface_chars=lambda _: 1, max_total_chars=100
    )
    assert [item.action for item in plan] == ["dropped", "full", "full"]


def test_the_workspace_has_the_module_and_all_files_from_before(part, tmp_path):
    root = part.parents[2]
    _write(part / "24/b/2.yaml", _live("good_cause"))
    cited = _write(part / "10.yaml", _live("net_income"))

    def files(name, context):
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("openai:gpt-5.5"),
            output_root=tmp_path / name,
            source_text="A person works 80 hours, as in § 273.10.",
            axiom_rules_path=root,
            mode="repo-augmented",
            source_metadata_payload={
                "source_attestation": {"requested_corpus_citation_path": UNIT}
            },
            extra_context_paths=[],
            surrounding_context=context,
        )
        payload = json.loads(workspace.manifest_file.read_text())
        return {item["source_path"] for item in payload["context_files"]}

    before = files("before", None)
    after = files("after", _shown(f"{SECTION}/b/2"))
    assert str(cited) in before
    assert after - before == {str(part / "24/b/2.yaml")}
    assert before <= after
