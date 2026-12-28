"""The rule names of a landed section, offered to one paragraph's encode."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from axiom_encode.harness import evals, split_offer
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.split_offer import (
    CONTEXT_FILE_NAME,
    _place,
    check_split_section_request,
    load_split_section,
    render_split_offer,
)
from axiom_encode.rulespec_citation_paths import _resolve_eval_output_path
from tests.test_evals import _write_test_source_unit
from tests.test_start_date_basis import SILENT, evidence

SECTION = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/regulation/7/273/5
imports:
- us:regulations/7-cfr/273/1#household_member
rules:
- name: age_limit
  kind: parameter
  dtype: Count
  description: Old words of the section.
  source: 7 CFR 273.5(b)(1)
  versions:
  - effective_from: '2019-06-14'
    formula: '17'
- name: age_exemption
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5(b)(1)
  versions:
  - effective_from: '2019-06-14'
    formula: |-
      # the student's own age
      household_member and max(student_age, 0) <= age_limit
      and not tenth and kind != 'x_y'
- name: age_detail
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5(b)(1)(ii)
  versions:
  - effective_from: '2019-06-14'
    formula: student_age >= 50
- name: tenth
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5(b)(10)
  versions:
  - effective_from: '2019-06-14'
    formula: single_parent
- name: student_exempt
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5(b)
  versions:
  - effective_from: '2019-06-14'
    formula: age_exemption or tenth
- name: two_places
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5(b)(10) and (c)
  versions:
  - effective_from: '2019-06-14'
    formula: tenth
- name: student_eligible
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: 7 CFR 273.5
  versions:
  - effective_from: '2019-06-14'
    formula: student_exempt
"""


PATH = "us/regulations/7-cfr/273/5.yaml"
UNIT = "us/regulation/7/273/5/b/1"


def _load(tmp_path: Path, unit: str = UNIT, text: str = SECTION, path: str = PATH):
    section = tmp_path / "section.yaml"
    section.write_text(text, encoding="utf-8")
    root = tmp_path / "rulespec-us" / "us"
    root.mkdir(parents=True, exist_ok=True)
    return load_split_section(
        section,
        path,
        unit_citation=unit,
        policy_repo_path=root,
        module_path=_resolve_eval_output_path,
    )


def test_only_the_rules_of_the_paragraph_are_offered(tmp_path):
    section = _load(tmp_path)

    names = ["age_limit", "age_exemption", "age_detail"]
    assert [item.name for item in section.names] == names
    assert section.module.path == PATH
    assert section.module.content == SECTION
    assert section.module.carried_names == frozenset(names)
    record = section.record()
    assert record["section"] == PATH
    assert len(record["section_sha256"]) == 64
    assert record["offered"] == names
    assert record["elsewhere"] == ["tenth", "student_exempt", "student_eligible"]
    assert record["unclear"] == ["two_places"]


@pytest.mark.parametrize(
    ("source", "place"),
    [
        ("7 CFR 273.5(b)(1)", "in-unit"),
        ("7 CFR § 273.5(b)(1)(ii)", "in-unit"),
        ("7 U.S.C. 2015(e) and 7 CFR 273.5(b)(1)", "in-unit"),
        ("7 CFR 273.5(b)(1)(i), 7 CFR 273.5(b)(1)(ii)", "in-unit"),
        ("7 CFR 273.5(b)", "elsewhere"),
        ("7 CFR 273.5(b)(10)", "elsewhere"),
        ("7 CFR 273.5(b)(2), 7 CFR 273.5(c)", "elsewhere"),
        ("7 U.S.C. 2015(b)(1) and 7 CFR 273.5(b)(2)", "elsewhere"),
        ("7 CFR 273.5", "elsewhere"),
        ("7 CFR 273.5(b)(1), 7 CFR 273.5(c)", "unclear"),
        ("7 CFR 273.5 and 7 CFR 273.5(b)(1)", "unclear"),
        ("7 CFR 273.5(b)(2) and (1)", "unclear"),
        ("7 CFR 273.5(a)-(c)", "unclear"),
        ("7 CFR 273.5(a) through 273.5(c)", "unclear"),
        ("7 CFR 273.5(b)(1) to (3)", "unclear"),
        ("7 CFR 273.5(b)(1), an amount equal to the total", "in-unit"),
        ("7 CFR 273.5(b)(1) as amended by Pub. L. 119-21", "in-unit"),
        ("7 CFR 273.5(b)(1)(xxxviii)(A)", "in-unit"),
        ("45 CFR part 273.5(b)(1)", "unclear"),
        ("45 CFR Parts 273.5(b)(1)", "unclear"),
        ("7 CFR 273.5(a) to 273.5(c)", "unclear"),
        ("Act section 5(b)(1)", "unclear"),
        ("45 CFR 273.5(b)(1)", "unclear"),
        ("7 CFR 271.5(b)(1)", "unclear"),
        ("7 CFR 273.15(b)(1)", "unclear"),
        ("block-4", "unclear"),
        ("", "unclear"),
    ],
)
def test_the_place_of_a_rule(source, place):
    assert _place(source, UNIT) == place


@pytest.mark.parametrize(
    ("source", "place"),
    [
        ("7 USC 2015(f)(2)", "in-unit"),
        ("7 USC 2015(f)", "elsewhere"),
        ("7 USC 2015(d)(2)", "elsewhere"),
    ],
)
def test_the_place_below_a_section_with_labels_of_its_own(source, place):
    assert _place(source, "us/statute/7/2015/f/2") == place


def test_labels_are_compared_without_case():
    source = "7 CFR 273.9(d)(6)(iii)(A)"

    assert _place(source, "us/regulation/7/273/9/d/6/iii/A") == "in-unit"
    assert _place(source, "us/regulation/7/273/9/d/6/iii/B") == "elsewhere"


def test_a_section_is_not_in_itself():
    assert _place("7 CFR 273.5(b)(1)", "us/regulation/7/273/5") == "elsewhere"


def test_the_file_gives_interface_and_reads_and_no_old_text(tmp_path):
    text = render_split_offer(_load(tmp_path))

    assert (
        "- `age_exemption` (kind=derived; entity=Person; dtype=Judgment; "
        "period=Month); source: 7 CFR 273.5(b)(1); "
        "reads: `household_member`, `kind`, `student_age`; "
        "reads rules of other paragraphs: `tenth`\n"
    ) in text
    assert "- `age_limit` (kind=parameter; dtype=Count); source" in text
    for old in ("'17'", "2019-06-14", "x_y", "own age", "Old words"):
        assert old not in text


def test_no_offered_name_gives_no_file(tmp_path):
    section = _load(tmp_path, "us/regulation/7/273/5/c")

    assert section.names == ()
    assert render_split_offer(section) == ""
    assert render_split_offer(None) == ""


@pytest.mark.parametrize(
    ("unit", "text", "path", "message"),
    [
        ("us/regulation/7/273/5", SECTION, PATH, "is not below it"),
        ("us/regulation/7/273/50/a", SECTION, PATH, "is not below it"),
        # The citation is above the unit, the module is not.
        (UNIT, SECTION, "us/regulations/7-cfr/273/5/c.yaml", "is not below"),
        (UNIT, SECTION, "us/regulations/7-cfr/273/50.yaml", "is not below"),
        (UNIT, SECTION, "us/regulations/7-cfr/273.yaml", "is above"),
        (UNIT, SECTION, "us-zz/regulations/7-cfr/273/5.yaml", "under us/"),
        (UNIT, SECTION, "/us/regulations/7-cfr/273/5.yaml", "under us/"),
        (UNIT, SECTION, "us/../us/regulations/7-cfr/273/5.yaml", "under us/"),
        (UNIT, SECTION, "us/regulations/7-cfr/273/5.test.yaml", "under us/"),
        (
            UNIT,
            SECTION.replace("name: tenth", "name: age_limit"),
            PATH,
            "more than once",
        ),
        (UNIT, SECTION + "rules: []\n", PATH, "unique keys"),
        (
            UNIT,
            SECTION.replace("corpus_citation_path", "corpus_citation_paths"),
            PATH,
            "one corpus citation path",
        ),
        (UNIT, "format: other\n", PATH, "rulespec/v1"),
    ],
)
def test_a_wrong_section_is_refused(tmp_path, unit, text, path, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, unit, text, path)


def test_a_path_above_a_listed_doubtful_module_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(
        split_offer,
        "doubtful_start_modules",
        lambda: frozenset({"us/regulations/7-cfr/273/5/b.yaml"}),
    )
    with pytest.raises(ValueError, match="list of doubtful starts"):
        _load(tmp_path)


def test_a_linked_or_missing_section_file_is_refused(tmp_path):
    _load(tmp_path)
    link = tmp_path / "link.yaml"
    link.symlink_to(tmp_path / "section.yaml")
    for path in (link, tmp_path / "none.yaml"):
        with pytest.raises(ValueError, match="regular file"):
            load_split_section(
                path,
                PATH,
                unit_citation=UNIT,
                policy_repo_path=tmp_path / "rulespec-us" / "us",
                module_path=_resolve_eval_output_path,
            )


@pytest.mark.parametrize(
    "held",
    [
        "5.yaml",
        "5.test.yaml",
        "5/b.yaml",
        "5/b/1.yaml",
        "5/b/1.test.yaml",
        "5/b/1/i.yaml",
    ],
)
def test_a_checkout_that_holds_a_nested_module_is_refused(tmp_path, held):
    path = tmp_path / "rulespec-us" / "us" / "regulations" / "7-cfr" / "273" / held
    path.parent.mkdir(parents=True)
    path.write_text(SECTION, encoding="utf-8")

    with pytest.raises(ValueError, match="still holds us/regulations/7-cfr/273/5"):
        _load(tmp_path)


def test_a_sibling_module_does_not_stop_the_encode(tmp_path):
    root = tmp_path / "rulespec-us" / "us" / "regulations" / "7-cfr" / "273"
    (root / "5" / "b").mkdir(parents=True)
    for sibling in ("5/b/2.yaml", "5/a.yaml", "6.yaml"):
        (root / sibling).write_text(SECTION, encoding="utf-8")

    assert _load(tmp_path).names


OPTIONS = {
    "split_section_file": Path("section.yaml"),
    "split_section_path": Path(PATH),
    "apply": False,
    "replace_rulespec_path": None,
    "replace_legacy_rulespec_path": None,
    "repair_candidate_root": None,
    "generate_from_repair_candidate": False,
    "mode": "repo-augmented",
    "sync": False,
}


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"split_section_path": None}, "together"),
        ({"split_section_file": None}, "together"),
        ({"apply": True}, "--apply"),
        ({"replace_rulespec_path": Path("us/a.yaml")}, "--replace-rulespec-path"),
        (
            {"replace_legacy_rulespec_path": Path("us/a.yaml")},
            "--replace-legacy-rulespec-path",
        ),
        ({"repair_candidate_root": Path("old")}, "--repair-candidate-root"),
        (
            {"generate_from_repair_candidate": True},
            "--generate-from-repair-candidate",
        ),
        ({"mode": "cold"}, "repo-augmented"),
        ({"sync": True}, "--no-sync"),
    ],
)
def test_the_options_are_refused_where_they_cannot_hold(changed, message):
    check_split_section_request(SimpleNamespace(**OPTIONS))
    none = {"split_section_file": None, "split_section_path": None}
    check_split_section_request(SimpleNamespace(**{**OPTIONS, **changed, **none}))

    with pytest.raises(ValueError, match=message):
        check_split_section_request(SimpleNamespace(**{**OPTIONS, **changed}))


def test_only_an_offered_name_may_carry_a_start(tmp_path):
    section = _load(tmp_path)
    fields = {"unit_citation_paths": (UNIT,)}
    offered = sde.offered_carried_starts(
        evidence(replaced_module=section.module, **fields), SILENT
    )
    whole = sde.offered_carried_starts(
        evidence(replaced_module=sde.ReplacedModule(PATH, SECTION), **fields), SILENT
    )

    names = ["age_limit", "age_exemption", "age_detail"]
    assert offered == tuple(
        (name, "versions[0].effective_from", date(2019, 6, 14), None) for name in names
    )
    assert len(whole) == 7
    refusal = sde.replacement_carry_refusal(
        evidence(replaced_module=section.module, **fields),
        source_text=SILENT,
        raw_content=SECTION,
        rule_name="tenth",
        field="versions[0].effective_from",
        start=date(2019, 6, 14),
    )
    assert refusal == "the replaced section does not place `tenth` in this unit"


def _workspace_and_prompt(tmp_path: Path, section):
    root = tmp_path / "rulespec-us" / "us"
    root.mkdir(parents=True, exist_ok=True)
    with evals._split_section_scope(section):
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("openai:gpt-5.4"),
            output_root=tmp_path / "out",
            source_text="Be age 17 or younger or age 50 or older.",
            axiom_rules_path=root,
            mode="repo-augmented",
            extra_context_paths=[],
        )
    prompt = evals._build_eval_prompt(
        citation=UNIT,
        mode="repo-augmented",
        workspace=workspace,
        context_files=workspace.context_files,
        target_file_name="1.yaml",
    )
    return workspace, prompt


def test_the_workspace_and_the_prompt_show_the_names(tmp_path):
    section = _load(tmp_path)
    workspace, prompt = _workspace_and_prompt(tmp_path, section)

    for rule in (
        "The source text decides.",
        "leave the name out",
        "read that exact name as an input",
        "stays forbidden",
    ):
        assert rule in prompt
    text = render_split_offer(section)
    assert (workspace.root / CONTEXT_FILE_NAME).read_text() == text
    manifest = json.loads(workspace.manifest_file.read_text())
    assert manifest["split_section_file"] == CONTEXT_FILE_NAME
    roles = {path: role for path, _chars, role in workspace.input_accounting}
    assert roles[CONTEXT_FILE_NAME] == "required"
    assert f"=== BEGIN {CONTEXT_FILE_NAME} ===\n{text}" in prompt


def test_another_encode_gets_no_file_and_the_same_prompt(tmp_path):
    workspace, prompt = _workspace_and_prompt(tmp_path, None)

    assert not (workspace.root / CONTEXT_FILE_NAME).exists()
    assert "split_section_file" not in json.loads(workspace.manifest_file.read_text())
    assert "landed section" not in prompt
    # A split adds its own block and changes nothing else.
    _split, with_names = _workspace_and_prompt(tmp_path, _load(tmp_path))
    start = with_names.index("\nNames of the landed section")
    end_line = f"=== END {CONTEXT_FILE_NAME} ===\n"
    end = with_names.index(end_line) + len(end_line)
    assert with_names[:start] + with_names[end:] == prompt


@pytest.mark.parametrize("given", [True, False])
def test_the_model_eval_runs_inside_the_scope_of_its_section(tmp_path, given):
    release, source_unit = _write_test_source_unit(
        tmp_path, "authoritative source", citation_path=UNIT
    )
    section = _load(tmp_path)
    seen = []

    def run(**_kwargs):
        seen.append((evals._SPLIT_SECTION.get(), evals._REPLACED_MODULE.get()))
        return Mock()

    with (
        patch.object(evals, "resolve_corpus_source_unit", return_value=source_unit),
        patch.object(evals, "_run_single_eval", side_effect=run),
    ):
        evals.run_model_eval(
            citations=[UNIT],
            runner_specs=["openai:model"],
            output_root=tmp_path / "out",
            policy_path=tmp_path / "rulespec",
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=release,
            **({"split_section": section} if given else {}),
        )
    assert seen == [(section, section.module) if given else (None, None)]
    assert evals._SPLIT_SECTION.get() is None
    assert evals._REPLACED_MODULE.get() is None


@pytest.mark.parametrize(
    "changed",
    [
        {"mode": "cold"},
        {"citations": [UNIT, UNIT]},
        {"target_relative_output": Path("regulations/7-cfr/273/5/b/1.yaml")},
        {"replaced_module": sde.ReplacedModule(PATH, SECTION)},
    ],
    ids=["cold", "two-citations", "other-path", "replaced-module"],
)
def test_the_model_eval_refuses_a_section_beside(tmp_path, changed):
    with pytest.raises(ValueError, match="split section|exactly one citation"):
        evals.run_model_eval(
            **{
                "citations": [UNIT],
                "runner_specs": ["openai:model"],
                "output_root": tmp_path / "out",
                "policy_path": tmp_path / "rulespec",
                "runtime_axiom_rules_path": tmp_path / "engine",
                "corpus_release": Mock(),
                "mode": "repo-augmented",
                "split_section": _load(tmp_path),
                **changed,
            }
        )
