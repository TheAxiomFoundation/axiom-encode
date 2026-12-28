"""Modules of the text shown beside a unit, in the encoder's context.

A module refers to a limit that another paragraph states: it imports the outcome
when that paragraph is encoded. The encoder can import only what its context has.
"""

import json
from functools import partial
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.context_budget import (
    ContextBudgetEntry,
    ContextPriority,
    plan_context_budget,
)
from axiom_encode.harness.validator_pipeline import (
    find_missing_same_section_subsection_import_issues,
)
from tests.test_cfr_cited_section_context import _DEFERRED, _live, _write
from tests.test_cfr_own_section_deferral_guidance import _case, _exception_unit_issues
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
    # (b)(5) encodes other text than (b)(2), so it is not given.
    _write(part / "24/b/5.yaml", _live("other_exemption"))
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


def test_a_module_that_imports_the_whole_section_is_not_given(part):
    _write(part / "24.yaml", _live("whole_section"))
    section = "us:regulations/7-cfr/273/24"
    _write(part / "24/b/2.yaml", _live("good_cause", imports=(section,)))
    assert _select(part, _shown(f"{SECTION}/b/2")) == []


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
    # The bound is for all together: of two with 20,000 characters, one is given.
    for path in paths[:2]:
        path.write_text(_live("rule_long") + "# " + "x" * 20_000 + "\n")
    assert _select(part, _shown(f"{SECTION}/b", f"{SECTION}/c")) == ["24/b.yaml"]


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


@pytest.fixture
def workspace(part, tmp_path):
    """The context files of one workspace, and the characters of its budget."""

    def build(name, context):
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("openai:gpt-5.5"),
            output_root=tmp_path / name,
            source_text="A person works 80 hours, as in § 273.10.",
            axiom_rules_path=part.parents[2],
            mode="repo-augmented",
            source_metadata_payload={
                "source_attestation": {"requested_corpus_citation_path": UNIT}
            },
            extra_context_paths=[],
            surrounding_context=context,
        )
        payload = json.loads(workspace.manifest_file.read_text())
        listed = {item["source_path"] for item in payload["context_files"]}
        # The budget counts every file but the source text.
        sizes = [
            len(path.read_text())
            for path in workspace.root.rglob("*")
            if path.is_file() and path.name != "source.txt"
        ]
        copied = (workspace.root / "context").rglob("24/b/2.yaml")
        return listed, sum(sizes), any(copied)

    return build


def test_the_workspace_has_the_module_and_all_files_from_before(part, workspace):
    limiting = _write(part / "24/b/2.yaml", _live("good_cause"))
    cited = _write(part / "10.yaml", _live("net_income"))
    before, _size, copied = workspace("before", None)
    assert str(cited) in before and not copied
    after, _size, copied = workspace("after", _shown(f"{SECTION}/b/2"))
    assert after == before | {str(limiting)} and copied


@pytest.mark.parametrize("room", [0, 200, 3_000])
def test_a_present_file_never_changes_for_these_modules(
    part, workspace, monkeypatch, room
):
    """Known bad: the longer manifest took the room of a file that fitted before."""

    present = _write(part / "24/a/5.yaml", _live("near") + "# " + "x" * 5_000 + "\n")
    limiting = _write(part / "24/b/2.yaml", _live("good_cause"))
    shown = _shown(f"{SECTION}/b/2")
    monkeypatch.setattr(evals, "_MAX_LIMITING_CONTEXT_MODULES", 0)
    before, size, _copied = workspace("before", shown)
    assert before == {str(present)}
    monkeypatch.setattr(evals, "_MAX_LIMITING_CONTEXT_MODULES", 5)
    monkeypatch.setattr(evals, "MAX_EVAL_CONTEXT_TOTAL_CHARS", size + room)
    monkeypatch.setattr(
        evals,
        "plan_context_budget",
        partial(plan_context_budget, max_total_chars=size + room),
    )
    after, _size, copied = workspace("after", shown)
    given = {str(limiting)} if room == 3_000 else set()
    assert (after, copied) == (before | given, bool(given))


@pytest.mark.parametrize(
    ("outputs", "accepted"),
    [
        (("credit_allowed_before_subsection_c_limit", "credit_allowed"), True),
        (("credit_allowed",), False),
    ],
)
def test_the_form_of_the_prompt_passes_the_check_on_sibling_imports(
    tmp_path, outputs, accepted
):
    """The cited subsection is encoded, but has no output for the limit."""

    root = _canonical_rulespec_content_root(tmp_path, "us")
    _write(root / "statutes/26/21/c.yaml", _live("unrelated_output"))
    content = (
        "format: rulespec/v1\nmodule:\n  summary: |-\n    Except as provided in "
        "subsection (c), there shall be allowed a credit.\nrules:\n"
    )
    for name in outputs:
        content += (
            f"  - name: {name}\n    kind: derived\n    dtype: Judgment\n"
            "    versions:\n      - effective_from: '2026-01-01'\n"
            "        formula: expenses_paid and not "
            "credit_excepted_as_provided_in_subsection_c\n"
        )
    unit = _write(root / "statutes/26/21/a.yaml", content)
    issues = find_missing_same_section_subsection_import_issues(
        content, rules_file=unit, policy_repo_path=root
    )
    assert (issues == []) is accepted


@pytest.mark.parametrize(
    ("source", "guard", "accepted"),
    [
        (
            "(2) Except as provided in paragraph (h) of this section, a household may appeal.",
            "household_excepted_as_provided_in_paragraph_h",
            True,
        ),
        (
            "(2) Except as provided in paragraph (h) of this section, a household may appeal.",
            "household_barred_under_paragraph_h",
            False,
        ),
        (
            "(2) A household may appeal unless paragraph (h) of this section applies.",
            "paragraph_h_applies",
            True,
        ),
        (
            "(2) A household may appeal unless paragraph (h) of this section applies.",
            "household_barred_under_paragraph_h",
            False,
        ),
        (
            "(2) A household may appeal, except as specified in paragraph (h) of this section.",
            "paragraph_h_applies",
            True,
        ),
        (
            "(2) Except for a household described in paragraph (h) of this section, a household may appeal.",
            "paragraph_h_applies",
            True,
        ),
    ],
)
def test_an_input_for_a_cited_exception_needs_the_words_of_the_citation(
    tmp_path, source, guard, accepted
):
    """Why the prompt asks for these words: the test check compares the names."""

    fact = "household_requested_appeal"
    limit = "household_may_appeal_before_paragraph_h_limit"
    result = "household_may_appeal"
    rules = [(limit, fact), (result, f"{limit} and not {guard}")]
    cases = [
        _case(
            name,
            {fact: asked, guard: barred},
            {
                limit: "holds" if asked else "not_holds",
                result: "holds" if asked and not barred else "not_holds",
            },
        )
        for name, asked, barred in (
            ("not barred", True, False),
            ("barred", True, True),
            ("no request", False, False),
        )
    ]
    complete, same_section = _exception_unit_issues(
        tmp_path, rules, cases, source=source
    )
    assert same_section == []
    assert (complete == []) is accepted


def test_the_prompt_teaches_names_that_the_check_accepts():
    text = " ".join(sc._REFER_TO_LIMITS.split())
    assert (
        "One case goes before both, also when that note or a later rule gives "
        "another name: when this unit's own text cites the paragraph in an exception"
    ) in text
    assert (
        'For "except as provided in subsection (c)" it is '
        "`credit_excepted_as_provided_in_subsection_c`."
    ) in text
    assert (
        'For another wording, such as "unless paragraph (h) applies" or "except as '
        'specified in paragraph (h)", it is `paragraph_h_applies`;'
    ) in text
    assert (
        "use that form; it is a reference too. Only the name of an input for a cited "
        "exception comes from the naming rule above."
    ) in text
