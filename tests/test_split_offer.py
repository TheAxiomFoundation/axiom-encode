"""The rule names of a landed section, offered to one paragraph's encode."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.split_offer import (
    _is_placed,
    check_split_section_request,
    load_split_section,
    render_split_offer,
)
from axiom_encode.rulespec_citation_paths import _resolve_eval_output_path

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
    formula: household_member and max(student_age, 0) <= age_limit and kind != 'x_y'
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


def _load(tmp_path: Path, unit: str = "us/regulation/7/273/5/b/1", text: str = SECTION):
    section = tmp_path / "section.yaml"
    section.write_text(text, encoding="utf-8")
    root = tmp_path / "checkout" / "us"
    root.mkdir(parents=True, exist_ok=True)
    return load_split_section(
        section,
        unit_citation=unit,
        policy_repo_path=root,
        module_path=_resolve_eval_output_path,
    )


def test_only_names_that_can_belong_to_the_paragraph_are_listed(tmp_path):
    section = _load(tmp_path)

    assert section.module.path == "us/regulations/7-cfr/273/5.yaml"
    assert [(item.name, item.placed) for item in section.names] == [
        ("age_limit", True),
        ("age_exemption", True),
        ("age_detail", True),
        ("two_places", False),
        ("student_eligible", False),
    ]


@pytest.mark.parametrize(
    ("source", "placed"),
    [
        ("7 CFR 273.5(b)(1)", True),
        ("7 CFR 273.5(b)(1)(ii)", True),
        ("7 CFR 273.5(b)", False),
        ("7 CFR 273.5(b)(2), 7 CFR 273.5(c)", False),
        ("7 U.S.C. 2015(e) and 7 CFR 273.5(b)(2)", False),
        ("7 CFR 273.5(b)(1), 7 CFR 273.5(c)", None),
        ("7 U.S.C. 2015(e) and 7 CFR 273.5(b)(1)", None),
        ("7 CFR 273.5(b)(2) and (1)", None),
        ("7 CFR 273.5(b)(2)-(b)(4)", None),
        ("7 CFR 271.5(b)(2)", None),
        ("7 CFR 273.15(b)(2)", None),
        ("7 CFR 273.5", None),
        ("block-4", None),
        ("", None),
    ],
)
def test_the_place_of_a_rule(source, placed):
    assert _is_placed(source, "us/regulation/7/273/5", ("b", "1")) is placed


def test_the_label_10_is_not_the_label_1(tmp_path):
    names = _load(tmp_path, "us/regulation/7/273/5/b/10").listed_names()

    assert names == {"tenth", "two_places", "student_eligible"}


def test_a_join_is_offered_to_its_own_paragraph_only(tmp_path):
    names = _load(tmp_path, "us/regulation/7/273/5/b").listed_names()

    assert "student_exempt" in names


def test_the_file_gives_interface_and_inputs_and_no_formula(tmp_path):
    text = render_split_offer(_load(tmp_path))

    assert (
        "- `age_exemption` (kind=derived; entity=Person; dtype=Judgment; "
        "period=Month); source: 7 CFR 273.5(b)(1); reads: `student_age`, `kind`"
    ) in text
    assert "17" not in text.replace("sha256", "").split("\n\n", 1)[1]
    assert "2019-06-14" not in text
    assert "x_y" not in text


def test_no_listed_name_gives_no_file(tmp_path):
    text = SECTION.split("- name: two_places")[0]

    assert render_split_offer(_load(tmp_path, "us/regulation/7/273/5/c", text)) == ""
    assert render_split_offer(None) == ""


@pytest.mark.parametrize(
    ("unit", "text", "message"),
    [
        ("us/regulation/7/273/5", SECTION, "is not below it"),
        ("us/regulation/7/273/50/a", SECTION, "is not below it"),
        (
            "us/regulation/7/273/5/b/1",
            SECTION.replace("name: tenth", "name: age_limit"),
            "more than once",
        ),
        (
            "us/regulation/7/273/5/b/1",
            SECTION + "rules: []\n",
            "unique keys",
        ),
        (
            "us/regulation/7/273/5/b/1",
            SECTION.replace("corpus_citation_path", "corpus_citation_paths"),
            "one corpus citation path",
        ),
        ("us/regulation/7/273/5/b/1", "format: other\n", "rulespec/v1"),
    ],
)
def test_a_wrong_section_is_refused(tmp_path, unit, text, message):
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, unit, text)


def test_a_checkout_that_still_holds_the_section_is_refused(tmp_path):
    held = tmp_path / "checkout" / "us" / "regulations" / "7-cfr" / "273" / "5.yaml"
    held.parent.mkdir(parents=True)
    held.write_text(SECTION, encoding="utf-8")

    with pytest.raises(ValueError, match="still holds"):
        _load(tmp_path)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"apply": True}, "--apply"),
        ({"replace_rulespec_path": Path("us/a.yaml")}, "--replace-rulespec-path"),
        (
            {"replace_legacy_rulespec_path": Path("us/a.yaml")},
            "--replace-legacy-rulespec-path",
        ),
        ({"mode": "cold"}, "repo-augmented"),
        ({"sync": True}, "--no-sync"),
    ],
)
def test_the_option_is_refused_where_it_cannot_hold(changed, message):
    options = {
        "split_section_file": Path("section.yaml"),
        "apply": False,
        "replace_rulespec_path": None,
        "replace_legacy_rulespec_path": None,
        "mode": "repo-augmented",
        "sync": False,
    }
    check_split_section_request(SimpleNamespace(**options))
    check_split_section_request(
        SimpleNamespace(**{**options, **changed, "split_section_file": None})
    )

    with pytest.raises(ValueError, match=message):
        check_split_section_request(SimpleNamespace(**{**options, **changed}))


def test_the_prompt_section_is_empty_outside_a_split(tmp_path):
    assert evals._format_split_section_guidance(None) == ""

    text = evals._format_split_section_guidance(render_split_offer(_load(tmp_path)))
    assert "`./split-section.txt`" in text
    assert "`age_exemption`" in text


def test_the_carried_starts_are_those_of_listed_names(tmp_path, monkeypatch):
    offered = tuple(
        (name, "versions[0].effective_from", date(2019, 6, 14), None)
        for name in ("age_limit", "tenth", "student_exempt", "student_eligible")
    )
    monkeypatch.setattr(evals, "offered_carried_starts", lambda *_args: offered)

    assert evals._offered_starts(None, "") == offered
    with evals._split_section_scope(_load(tmp_path)):
        listed = evals._offered_starts(None, "")
    assert [item[0] for item in listed] == ["age_limit", "student_eligible"]
    assert evals._offered_starts(None, "") == offered


def test_the_run_record_names_the_section_and_the_offer(tmp_path):
    record = _load(tmp_path).record()

    assert record["section"] == "us/regulations/7-cfr/273/5.yaml"
    assert len(record["section_sha256"]) == 64
    assert record["listed"][:2] == ["age_limit", "age_exemption"]
