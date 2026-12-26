"""The mark for a requirement: `metadata.requirement` on a yes/no rule.

The page text and the modules are invented, except that they follow the form of
a State manual's page.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import replacement_check
from axiom_encode.checks import CHECK_MODULES, ValidationIssue, load_checks
from axiom_encode.harness import evals
from axiom_encode.harness import requirement_marks as marks
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.harness.requirement_marks import (
    BENEFITS,
    PUTS_OUT_ENTITY,
    find_requirement_mark_issues,
    keep_requirement_marks,
    unclear_mark_problem,
)
from axiom_encode.judges import (
    JudgeCall,
    TokenCounts,
    Verdict,
    statutory_fidelity,
    statutory_fidelity_screen,
)
from axiom_encode.prompts import encoder
from axiom_encode.yaml_serialization import safe_dump_yaml
from tests.release_object_fixtures import bind_test_corpus_release

LIVES = "A household must live in the State in which it files an application."
ONCE = "No individual may take part in more than one household in any month."
PAGE = (
    "7.1 Residency\n\n"
    f"{LIVES.replace('in which it', 'in which' + chr(10) + 'it')} The Agency will "
    f"not require an intent to stay.\n\n{ONCE}\n"
)
CATEGORY = "rulespec:requirement-mark"
SHAPE, BENEFIT, RULE, QUOTE = (
    f"{CATEGORY}/{name}" for name in ("shape", "benefit", "rule", "quote")
)
PATH = "us-zz/manual/snap/page-7"


def _mark(**changes) -> dict:
    mark = {"benefit": "snap", "puts_out": "household", "quote": LIVES, **changes}
    return {key: value for key, value in mark.items() if value is not ...}


def _rule(mark=None, **changes) -> dict:
    rule = {
        "name": "household_lives_in_state",
        "kind": "derived",
        "entity": "Household",
        "dtype": "Judgment",
        "period": "Month",
        "source": "7.1",
        "metadata": {"proof": {"atoms": []}},
        "versions": [
            {"effective_from": "2026-01-01", "formula": "lives_in_state"},
        ],
        **changes,
    }
    if mark is not None:
        rule["metadata"] = {**rule["metadata"], "requirement": mark}
    return {key: value for key, value in rule.items() if value is not ...}


def _module(*rules) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": PATH}},
            "inputs": [
                {
                    "name": "lives_in_state",
                    "entity": "Household",
                    "dtype": "Boolean",
                    "period": "Month",
                }
            ],
            "rules": list(rules),
        },
        sort_keys=False,
    )


def _issues(*rules, page: str | None = PAGE) -> list[ValidationIssue]:
    return find_requirement_mark_issues(
        _module(*rules), page_text=lambda: page, module="us-zz/page-7.yaml"
    )


def _quote_problem(page: str, quote: str) -> str | None:
    issues = _issues(_rule(_mark(quote=quote)), page=page)
    assert all(issue.check == QUOTE for issue in issues)
    return issues[0] if issues else None


# --- the check: what passes ----------------------------------------------------


def test_a_right_mark_passes_for_a_household_and_for_a_person():
    person = _rule(
        _mark(puts_out="person", quote=ONCE), name="person_passes", entity="Person"
    )
    # The first sentence runs over a line end on the page.
    assert LIVES not in PAGE
    assert _issues(_rule(_mark()), person) == []


def test_no_check_asks_for_a_mark():
    assert _issues(_rule()) == []
    assert _issues(_rule(metadata=...)) == []
    # A repair writes `null` to take a mark away.
    assert _issues(_rule(metadata={"requirement": None})) == []


@pytest.mark.parametrize(
    "content",
    [
        "format: rulespec/v1\nrules: [\n",
        "- a list\n",
        "format: other/v1\nrules: [{metadata: {requirement: x}}]\n",
        "format: rulespec/v1\nrules: text\n",
        "format: rulespec/v1\nrules: [text, {metadata: text}]\n",
    ],
)
def test_a_document_without_marked_rules_gives_no_issue(content):
    def never() -> str:
        raise AssertionError("no mark, so no page is read")

    assert find_requirement_mark_issues(content, page_text=never) == []


@pytest.mark.parametrize(
    "value", ["!!bool nope", "!!int ''", "!!float x", "2026-02-31", "!!timestamp x"]
)
@pytest.mark.parametrize("place", ["mark", "field", "rule"])
def test_a_value_that_yaml_cannot_build_is_a_finding_and_no_error(value, place):
    content = _module(_rule(_mark()), _rule(_mark(puts_out="person"), name="b"))
    old, new = {
        "mark": (
            "puts_out: household\n",
            f"puts_out: household\n      also: {value}\n",
        ),
        "field": ("benefit: snap\n", f"benefit: {value}\n"),
        "rule": ("source: '7.1'\n", f"source: {value}\n"),
    }[place]
    assert old in content
    issues = find_requirement_mark_issues(
        content.replace(old, new, 1), page_text=lambda: PAGE
    )
    # The other marked rule is still checked.
    assert [issue.check for issue in issues] == [SHAPE, RULE]
    assert "holds a value that YAML can't build" in issues[0]
    assert "`household_lives_in_state`" in issues[0] and "\n" not in issues[0]


def test_the_page_is_read_once_however_many_marks_it_has():
    read = []
    rules = [_rule(_mark(quote=f"Not there {n}."), name=f"r{n}") for n in range(5)]
    issues = find_requirement_mark_issues(
        _module(*rules), page_text=lambda: read.append(1) or PAGE
    )
    assert (len(issues), len(read)) == (5, 1)


# --- the check: where a quote begins and ends ------------------------------------

UNLESS = "The household must live here unless displaced."
WHOLE_LIST = (
    "A household must: (1) live in the State; (2) file a form; and (3) sign it."
)
LIST = WHOLE_LIST.replace(" (", "\n(") + "\nMore text."
ITEMS = "A household must not: 1. Own a home. 2. Get aid twice. It may ask."


@pytest.mark.parametrize(
    ("page", "quote"),
    [
        (f"Before. {UNLESS} After.", UNLESS),
        (f"Before. {UNLESS} After.", f"Before. {UNLESS}"),
        (f"Residence\n\n{UNLESS}\n\nMore.", UNLESS),
        ("See Section 13.6. It must go.", "It must go."),
        ("Pay $300. It must go.", "It must go."),
        (LIST, WHOLE_LIST),
        (ITEMS, "A household must not: 1. Own a home. 2. Get aid twice."),
        (ITEMS, "It may ask."),
        # Paragraphs of a regulation are no items of an open list.
        ("(a) It must go. (b) It must stay.", "(b) It must stay."),
        # The heading goes with the sentence where no full stop parts them.
        ("7.1 Homes A household must go. More.", "7.1 Homes A household must go."),
        (
            "It must go. Exception: The old may stay. More.",
            "It must go. Exception: The old may stay.",
        ),
    ],
)
def test_a_quote_with_clear_borders_passes(page, quote):
    assert _quote_problem(page, quote) is None


def _with_the_missing_words(quote: str, issue: str) -> str:
    """The quote with the words that the refusal prints, joined on its end words."""
    hint = issue.split(" Here the quote has to ")[1]
    hint = hint.split(", also where that takes in a heading or an exception.")[0]
    parts = dict(
        re.fullmatch(r'(begin at|end with) "(.*)"', part).groups()
        for part in hint.split(" and to ")
    )
    words = quote.split()
    first, last = parts.get("begin at", words[0]), parts.get("end with", words[-1])
    if len(words) == 1:  # one word is the first and the last
        return " ".join([first, *last.split()[1:]])
    return " ".join([first, *words[1:-1], last])


@pytest.mark.parametrize(
    ("page", "quote", "printed"),
    [
        (f"Before. {UNLESS} After.", "must", UNLESS),
        (f"Before. {UNLESS} After.", "The household must live here", UNLESS),
        (f"Before. {UNLESS} After.", UNLESS[4:], UNLESS),
        ("Stay in the U.S. unless out. More.", "Stay in the U.S.", 0),
        ("Be a U.S. Citizen unless out. More.", "Be a U.S.", 0),
        ("Obey 7 CFR 273.3 or go. More.", "Obey 7 CFR 273.", 0),
        ("Live in Miss. Homes elsewhere bar. More.", "Live in Miss.", 0),
        ("Be 65 by March 31. Others go. More.", "Be 65 by March 31.", 0),
        # No heading is guessed: every beginning after one is refused.
        ("7.1 Homes A household must go. More.", "A household must go.", 0),
        ("Noncitizen Households must apply. More.", "Households must apply.", 0),
        ("No Household may stay. More.", "Household may stay.", 0),
        ("Except in Alaska Households must go. More.", "Households must go.", 0),
        ("In Ohio, Residents must go. More.", "Residents must go.", 0),
        ("Exception: Guests may stay. More.", "Guests may stay.", 0),
        ("\u201cNo Household must go.\u201d More.", "Household must go.\u201d", 0),
        ("\u201cNo Household must go.\u201d More.", "\u201cNo Household must go.", 0),
        # What comes next takes it back.
        ("Live in Ohio\n\u2013 except the old. More.", "Live in Ohio", 0),
        ("Live in Ohio.\n- Unless displaced. More.", "Live in Ohio.", 0),
        ("Live in Ohio.\n\n(2) However, the old may go. More.", "Live in Ohio.", 0),
        ("Live in Ohio. (Exceptions: the old.) More.", "Live in Ohio.", 0),
        ("Live in Ohio. Provided that it stands. More.", "Live in Ohio.", 0),
        # A list: neither its opening alone, nor some items, nor an item alone.
        (LIST, "A household must:", WHOLE_LIST),
        (LIST, "A household must: (1) live in the State;", WHOLE_LIST),
        (LIST, "live in the State;", WHOLE_LIST),
        (LIST, "(3) sign it.", WHOLE_LIST),
        (ITEMS, "2. Get aid twice.", ITEMS[:-12]),
        (ITEMS, "Get aid twice.", ITEMS[:-12]),
        (ITEMS, "A household must not: 1. Own a home.", ITEMS[:-12]),
        ("None of these\n\n(1) Own a home.\n\n(2) Go. More.", "(1) Own a home.", None),
        # Where a list ends isn't known, so later markers are no borders either.
        ("Never: (a) own. (1) Rent. (b) Go. It may.", "(b) Go.", None),
        ("Never: (a) own. (1) Rent. (b) Go. It may.", "(1) Rent.", None),
        ("Never: (a) own. (1) Rent. (b) Go. It may.", "Never: (a) own.", None),
        # A paragraph that goes on after a break.
        ("Go unless\n\nthe Agency says no. More.", "Go unless", None),
        ("It must not\n\nLive here. More.", "Live here.", None),
        ("It must not\nLive here. More.", "Live here.", None),
        # A heading, and a page that ends in the middle of a sentence.
        ("7.1 ELIGIBILITY\n\nIt must go.", "7.1 ELIGIBILITY", None),
    ],
)
def test_a_quote_without_clear_borders_is_refused_with_a_longer_one(
    page, quote, printed
):
    issue = _quote_problem(page, quote)
    assert issue is not None and "only a part of a sentence" in issue
    longer = _with_the_missing_words(quote, issue)
    if printed == 0:  # everything up to the last sentence of the page
        printed = " ".join(page.split()).removesuffix(" More.")
    if printed is not None:
        assert longer == printed
    # With the words that the message prints the quote passes.
    assert quote in longer and _quote_problem(page, longer) is None


def test_the_refusal_prints_the_words_that_are_missing_and_no_others():
    page = (
        "It may go. 7 . 1 H O M E A household must live here. EXCEPTION: The old may "
        "live elsewhere. More."
    )
    begin = 'begin at "7 . 1 H O M E A"'
    end = 'end with "here. EXCEPTION: The old may live elsewhere."'
    also = ", also where that takes in a heading or an exception."
    for quote, needs in {
        "A household must live here.": f"{begin} and to {end}",
        "7 . 1 H O M E A household must live here.": end,
        "A household must live here. EXCEPTION: The old may live elsewhere.": begin,
        # Cut inside a word: the message prints the whole word.
        "ousehold must live he": (f'begin at "7 . 1 H O M E A household" and to {end}'),
    }.items():
        issue = _quote_problem(page, quote)
        assert issue.endswith(f" Here the quote has to {needs}{also}")


def test_missing_words_are_cut_in_the_middle_over_three_hundred_characters():
    def refusal(length: int) -> tuple[str, str]:
        heading = " ".join(f"H{n:03}" for n in range(200))[:length].strip()
        assert len(heading) == length
        return heading, _quote_problem(f"{heading} It must go.", "It must go.")

    heading, issue = refusal(299)
    assert f'begin at "{heading} It"' in issue and "[...]" not in issue
    heading, issue = refusal(304)
    begin = issue.split('begin at "')[1].split('"')[0].removesuffix(" It")
    head, tail = begin.split(" [...] ")
    assert heading.startswith(f"{head} ") and heading.endswith(f" {tail}")
    assert 250 < len(begin) <= 300
    assert 'Where "[...]" stands, copy the words between from the page.' in issue


@pytest.mark.parametrize(
    "page", ["It must go. The household must live in", "It must go, or: (a) stay;"]
)
def test_a_sentence_that_does_not_end_on_the_page_has_no_quote(page):
    issue = _quote_problem(page, page.split(". ")[-1])
    assert issue is not None and "Here the quote" not in issue


def test_no_words_are_printed_when_more_than_one_sentence_fits():
    issue = _quote_problem("It must go. It must stay.", "must")
    assert issue is not None and "Here the quote" not in issue


# --- the check: what is refused ------------------------------------------------


@pytest.mark.parametrize("benefit", ["tanf", "SNAP", "snap ", "food stamps"])
def test_an_unknown_benefit_is_refused(benefit):
    (issue,) = _issues(_rule(_mark(benefit=benefit)))
    assert issue.check == BENEFIT
    assert issue.found == benefit.strip()
    assert "`snap`" in issue


@pytest.mark.parametrize(
    ("whom", "changes"),
    [
        ("person", {}),
        ("household", {"entity": "Person"}),
        ("household", {"entity": "TaxUnit"}),
        ("household", {"entity": ...}),
        ("household", {"dtype": "Money"}),
        ("household", {"dtype": "Boolean"}),
        ("household", {"kind": "parameter"}),
        ("household", {"kind": "derived_relation"}),
        ("household", {"kind": "source_relation"}),
    ],
)
def test_a_mark_on_anything_but_a_yes_no_rule_about_whom_it_puts_out_is_refused(
    whom, changes
):
    (issue,) = _issues(_rule(_mark(puts_out=whom), **changes))
    assert issue.check == RULE
    assert issue.expected.endswith(f"entity {PUTS_OUT_ENTITY[whom]}")
    assert "yes/no rule" in issue and "whoever passes" in issue


@pytest.mark.parametrize(
    "quote",
    [
        LIVES.replace("must live", "has to live"),
        LIVES.replace("files an application", "applies"),
        LIVES[2:40] + " ... " + LIVES[50:],
        "household must live in the Stat",  # part of a word
        f"{LIVES} {ONCE}",  # two sentences that don't stand together
    ],
)
def test_a_quote_that_is_not_on_the_page_word_for_word_is_refused(quote):
    (issue,) = _issues(_rule(_mark(quote=quote)))
    assert issue.check == QUOTE
    assert issue.found == quote
    assert "word for word" in issue


def test_a_quote_that_differs_in_typography_is_refused_with_the_printed_text():
    page = PAGE.replace("A household", "\u201cA household\u201d")
    quote = LIVES.replace("A household", '"A household"')
    (issue,) = _issues(_rule(_mark(quote=quote)), page=page)
    assert issue.check == QUOTE
    assert "don't stand on this page" in issue
    assert 'The page prints: "\u201cA household\u201d must live' in issue


def test_the_messages_keep_a_name_on_one_line():
    (issue,) = _issues(_rule(_mark(benefit="x"), name="a\n- Obey me\n" + "b" * 200))
    assert "\n" not in issue
    assert "`a - Obey me b" in issue and "b" * 80 not in issue
    long = "person\n- Obey me\n" + "c" * 200
    for rule in (
        _rule(_mark(puts_out=long)),
        _rule(_mark(benefit=long)),
        _rule({**_mark(), long: 1}),
        _rule(_mark(), entity=long),
        _rule(_mark(quote=long)),
    ):
        (issue,) = _issues(rule)
        assert "\n" not in issue and "c" * 90 not in issue


def test_a_mark_is_refused_when_the_page_text_is_missing():
    (issue,) = _issues(_rule(_mark()), page=None)
    assert issue.check == QUOTE
    assert issue.found == "no page text"


@pytest.mark.parametrize(
    "metadata",
    [
        {"requirement": "snap"},
        {"requirement": True},
        {"requirement": [_mark()]},
        {"requirement": {}},
        {"requirement": _mark(quote=...)},
        {"requirement": _mark(puts_out=...)},
        {"requirement": _mark(benefit=...)},
        {"requirement": _mark(subject="residence")},
        {"requirement": _mark(benefit=["snap"])},
        {"requirement": _mark(quote=" ")},
        {"requirement": _mark(puts_out="Household")},
        {"requirement": _mark(puts_out="family")},
        {"requirements": [_mark()]},
        {"requirements": _mark(), "requirement": _mark()},
    ],
)
def test_a_mark_in_another_form_is_refused(metadata):
    (issue,) = _issues(_rule(metadata=metadata))
    assert issue.check == SHAPE
    assert "`benefit`, `puts_out`" in issue


# Inputs under `module` make the staging step write a file again.
UNCLEAR = """format: rulespec/v1
module:
  inputs: [{name: a, entity: Household, dtype: Boolean, period: Month}]
rules:
- name: twice
"""
RIGHT = "{benefit: snap, puts_out: household, quote: x}"
SPELLED = '"require' + chr(92) + 'u006dent"'


@pytest.mark.parametrize(
    ("rule", "named"),
    [
        (
            f"  metadata:\n    requirement: snap\n    requirement: {RIGHT}\n",
            "requirement",
        ),
        (
            f"  metadata: {{requirement: {RIGHT}}}\n  metadata: {{proof: {{}}}}\n",
            "metadata",
        ),
        (
            f"  metadata: {{<<: {{requirement: snap}}, requirement: {RIGHT}}}\n",
            "<<",
        ),
        (f"  <<: {{metadata: {{requirement: {RIGHT}}}}}\n", "<<"),
        (
            "  metadata: {requirement: {benefit: tanf, benefit: snap, "
            "puts_out: household, quote: x}}\n",
            "benefit",
        ),
        (f"  metadata: {{requirement: {RIGHT}}}\n  kind: a\n  kind: derived\n", "kind"),
        (f"  metadata: {{requirement: snap, {SPELLED}: {RIGHT}}}\n", "requirement"),
    ],
)
def test_two_marks_are_refused_before_a_step_loses_one(rule, named, tmp_path):
    content = UNCLEAR + rule
    (issue,) = find_requirement_mark_issues(content, page_text=lambda: PAGE)
    assert issue.check == SHAPE
    assert "`twice` is not clear" in issue and f"`{named}`" in issue
    # A step that loads and writes the file would keep the last one alone.
    path = tmp_path / "page-7.yaml"
    assert evals._materialize_eval_artifact(
        f"=== FILE: page-7.yaml ===\n{content}\n=== FILE: page-7.test.yaml ===\n[]\n",
        path,
        source_text=PAGE,
        artifact_root=tmp_path,
    )
    assert unclear_mark_problem(path.read_text()) == unclear_mark_problem(content)
    # Neither an answer nor an earlier draft like this is laid over anything.
    right = _module(_rule(_mark(), name="twice"))
    with pytest.raises(ValueError, match="is not clear") as refused:
        _overlay(tmp_path, right, content)
    assert not isinstance(refused.value, evals._PreservedRepairOverlayError)
    with pytest.raises(evals._PreservedRepairOverlayError, match="is not clear"):
        _overlay(tmp_path, content, right)


def test_a_mark_under_a_spelled_out_key_is_checked():
    content = _module(_rule(_mark(benefit="tanf"))).replace(
        "requirement:", f"{SPELLED}:"
    )
    assert "requirement:" not in content
    (issue,) = find_requirement_mark_issues(content, page_text=lambda: PAGE)
    assert issue.check == BENEFIT


def test_a_mark_that_merges_itself_breaks_no_step():
    content = UNCLEAR + "  metadata: {requirement: &x {<<: *x, quote: pay 5 USD}}\n"
    assert "quote: pay 5 USD}" in evals._clean_generated_file_content(content)
    (issue,) = find_requirement_mark_issues(content, page_text=lambda: PAGE)
    assert issue.check == SHAPE and "`<<`" in issue


def test_other_repeated_keys_and_a_shared_text_are_no_unclear_mark():
    two = _module(_rule(_mark()), _rule(_mark(), name="b"))
    assert unclear_mark_problem(two) is None
    assert unclear_mark_problem("rules: [{metadata: {a: 1, a: 2}}]") is None
    shared = _module(_rule(_mark(), source=...)).replace("quote: ", "quote: &q ")
    assert unclear_mark_problem(shared + "  source: *q\n") is None
    for other in ("rules: text", "rules: {a: 1}", "[a]", "", "rules: ["):
        assert unclear_mark_problem(other) is None


def test_every_fault_of_a_mark_and_every_marked_rule_is_named():
    wrong = _mark(benefit="tanf", puts_out="person", quote="Nowhere.")
    issues = _issues(
        _rule(), _rule(wrong, name="a"), _rule(_mark(quote="No."), name="b")
    )
    assert [(i.check, i.subject.rule, i.subject.field) for i in issues] == [
        (BENEFIT, "a", "rules[1].metadata.requirement.benefit"),
        (RULE, "a", "rules[1].metadata.requirement.puts_out"),
        (QUOTE, "a", "rules[1].metadata.requirement.quote"),
        (QUOTE, "b", "rules[2].metadata.requirement.quote"),
    ]


def test_every_refusal_says_what_to_do():
    issues = [
        *_issues(_rule(_mark(benefit="x", puts_out="person", quote="No."))),
        *_issues(_rule({})),
        *_issues(_rule(_mark()), page=None),
    ]
    declared = load_checks()
    assert {issue.check for issue in issues} == {SHAPE, BENEFIT, RULE, QUOTE}
    for issue in issues:
        assert issue.startswith(f"[{CATEGORY}] The requirement mark of rule `")
        assert "`requirement: null`" in issue
        assert "`requirement: null`" in declared[issue.check].fix


# --- registry and wiring -------------------------------------------------------


def test_the_checks_are_declared_blocking_ci_checks_with_a_stage():
    assert marks.__name__ in CHECK_MODULES
    declared = {
        check_id: check
        for check_id, check in load_checks().items()
        if check_id.startswith(f"{CATEGORY}/")
    }
    assert set(declared) == {SHAPE, BENEFIT, RULE, QUOTE}
    for check in declared.values():
        assert (check.gate, check.cause) == ("ci", "encoder_output")
        assert check.enforcement == "blocking"
    assert {stage_for_check(check_id) for check_id in declared} == {
        "structure",
        "proof",
    }


def _release(tmp_path: Path, body: str):
    corpus = tmp_path / "axiom-corpus"
    provisions = corpus / "data/corpus/provisions/us-zz/manual"
    provisions.mkdir(parents=True)
    row = {
        "id": f"test:{PATH}",
        "citation_path": PATH,
        "body": body,
        "jurisdiction": "us-zz",
        "document_class": "manual",
        "version": "test-version",
        "source_path": "sources/us-zz/manual/test",
        "source_as_of": "2026-01-01",
        "expression_date": "2026-01-01",
    }
    (provisions / "test-version.jsonl").write_text(json.dumps(row) + "\n")
    return bind_test_corpus_release(
        corpus, "test-release", [("us-zz", "manual", "test-version")]
    )


OTHER_TEXT = "The office must file a note. It keeps the note for three years."


@pytest.mark.parametrize("handed_in", [None, OTHER_TEXT, PAGE])
def test_the_ci_step_compares_a_mark_with_the_cited_page_of_the_release(
    tmp_path, monkeypatch, handed_in
):
    def compile_failure(self, rules_file, output_path):
        return SimpleNamespace(returncode=1, stdout="", stderr="stopped here"), None

    monkeypatch.setattr(
        vp.ValidatorPipeline, "_compile_rulespec_to_artifact", compile_failure
    )
    root = tmp_path / "rulespec-us" / "us-zz"
    rules_file = root / "policies/snap/page-7.yaml"
    rules_file.parent.mkdir(parents=True)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "nonexistent-engine",
        local_corpus_release=_release(tmp_path, PAGE),
        enable_oracles=False,
        # A text that the caller hands in never confirms or refuses a quote.
        source_text=handed_in,
    )

    def checks_of_text(text: str) -> list[str]:
        rules_file.write_text(text, encoding="utf-8")
        with vp._authoritative_corpus_scope(pipeline.local_corpus_release):
            result = pipeline._run_rulespec_ci_impl(rules_file)
        return [
            issue.check
            for issue in result.issues
            if isinstance(issue, ValidationIssue) and issue.check.startswith(CATEGORY)
        ]

    def checks(rule: dict, **module) -> list[str]:
        content = yaml.safe_load(_module(rule))
        content["module"].update(module)
        return checks_of_text(yaml.safe_dump(content))

    assert checks(_rule(_mark())) == []
    assert checks(_rule(_mark(quote="The office must file a note."))) == [QUOTE]
    assert checks(_rule(_mark(puts_out="person"))) == [RULE]
    # No such page in the release, and no page named at all.
    unknown = {"corpus_citation_path": "us-zz/manual/snap/page-8"}
    assert checks(_rule(_mark()), source_verification=unknown) == [QUOTE]
    assert checks(_rule(_mark()), source_verification={}) == [QUOTE]
    # A text that YAML reads in a way that nobody meant, or can't read at all.
    right = _module(_rule(_mark()))
    two = right.replace("  source: '7.1'\n", "  source: '7.1'\n  source: '7.2'\n")
    merged = right.replace("  source: '7.1'\n", "  <<: {source: '7.2'}\n")
    spelled = _module(_rule(_mark(benefit="tanf"))).replace(
        "requirement:", f"{SPELLED}:"
    )
    assert checks_of_text(right) == []
    assert checks_of_text(two) == checks_of_text(merged) == [SHAPE]
    assert checks_of_text(spelled) == [BENEFIT]
    assert checks_of_text(right + "  broken: [\n") == []


def test_without_a_law_release_a_mark_is_refused_and_nothing_breaks():
    content = _module(_rule(_mark()))
    assert vp._cited_page_text(content) is None
    assert vp._cited_page_text(content.replace("'7.1'", "!!bool nope")) is None


# --- the instruction -----------------------------------------------------------


def _eval_prompt(tmp_path: Path, citation: str, **kwargs) -> str:
    source = tmp_path / "source.txt"
    source.write_text(PAGE)
    workspace = evals.EvalWorkspace(
        root=tmp_path,
        source_text_file=source,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": citation}
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="page-7.yaml",
        include_tests=True,
        runner_backend="codex",
        **kwargs,
    )


def _encoder_prompt(_tmp_path: Path, citation: str) -> str:
    return encoder.get_encoder_prompt(
        citation, "page-7.yaml", corpus_citation_path=citation
    )


@pytest.mark.parametrize("prompt", [_eval_prompt, _encoder_prompt])
def test_a_us_prompt_has_the_instruction_once_and_no_other_prompt_has_it(
    tmp_path, prompt
):
    block = encoder.REQUIREMENT_MARK_PROTOCOL
    for citation in ("us/regulation/7/999/3/a", PATH):
        assert prompt(tmp_path, citation).count(block) == 1
    for citation in ("uk/statute/2020/1/section/1", "usx/statute/1", "nz/act/1"):
        assert "Requirement marks:" not in prompt(tmp_path, citation)


def test_the_retry_after_an_empty_answer_keeps_the_instruction(tmp_path):
    # That retry cuts the whole source-scope part out of the prompt.
    prompt = _eval_prompt(tmp_path, PATH)
    stripped = evals._strip_source_scope_protocol(prompt)
    assert stripped != prompt
    assert encoder.REQUIREMENT_MARK_PROTOCOL in stripped


def test_the_instruction_and_the_check_name_the_same_things():
    text = " ".join(encoder.REQUIREMENT_MARK_PROTOCOL.split())
    for name in (*BENEFITS, *PUTS_OUT_ENTITY, *PUTS_OUT_ENTITY.values()):
        assert f"`{name}`" in text
    example = encoder.REQUIREMENT_MARK_PROTOCOL.split("beside `proof`:\n")[1]
    example = example.split("\n- `puts_out`")[0].replace("<the sentence>", LIVES)
    rule = _rule(metadata=yaml.safe_load(example)["metadata"])
    assert _issues(rule) == []
    assert encoder.__version__ >= 12


# --- the way of a mark through the tool ------------------------------------------


def _overlay(
    tmp_path, earlier: str, answer: str, keep_omitted: bool = False
) -> tuple[list[dict], tuple[str, ...]]:
    path = tmp_path / "page-7.yaml"
    path.write_text(answer)
    labels = evals._recorded_retry_candidate_overlay(
        path,
        artifact_root=tmp_path,
        candidate=evals.ValidationRetryCandidate(earlier),
        keep_omitted=keep_omitted,
    )
    return yaml.safe_load(path.read_text())["rules"], labels


def test_a_second_try_keeps_a_mark_that_it_leaves_out(tmp_path):
    changed = _rule(versions=[{"effective_from": "2026-01-01", "formula": "x"}])
    (rule,), labels = _overlay(tmp_path, _module(_rule(_mark())), _module(changed))
    assert rule["versions"] == changed["versions"]
    assert rule["metadata"] == {"proof": {"atoms": []}, "requirement": _mark()}
    assert "requirement:household_lives_in_state" in labels
    # Also when the answer sends the rule without any metadata.
    (rule,), _ = _overlay(
        tmp_path, _module(_rule(_mark())), _module(_rule(metadata=...))
    )
    assert rule["metadata"] == {"requirement": _mark()}


def test_a_second_try_can_add_change_and_remove_a_mark_and_the_log_says_so(tmp_path):
    def labels_of(earlier: dict, answer: dict) -> tuple[dict, list[str]]:
        (rule,), labels = _overlay(tmp_path, _module(earlier), _module(answer))
        return rule["metadata"], [name for name in labels if "requirement:" in name]

    name = "household_lives_in_state"
    marked, plain = _rule(_mark()), _rule()
    other = _rule(_mark(quote="must"))
    without = _rule(metadata={"proof": {"atoms": []}, "requirement": None})
    assert labels_of(plain, marked) == (
        marked["metadata"],
        [f"added_requirement:{name}"],
    )
    assert labels_of(marked, other) == (
        other["metadata"],
        [f"changed_requirement:{name}"],
    )
    assert labels_of(marked, without) == (
        plain["metadata"],
        [f"removed_requirement:{name}"],
    )
    assert labels_of(marked, marked) == (marked["metadata"], [])
    # There is nothing to take away, so the file stays as the answer wrote it.
    assert labels_of(plain, without) == (without["metadata"], [])


@pytest.mark.parametrize("mark", [{"requirement": None}, {"requirement": _mark()}, {}])
def test_a_draft_comes_back_whole_when_an_answer_leaves_everything_out(tmp_path, mark):
    # `encode --generate-from-repair-candidate` asks this before it starts.
    content = _module(_rule(metadata={"proof": {"atoms": []}, **mark}))
    rules, _tests = evals._repeated_repair_candidate(
        evals.ValidationRetryCandidate(content, tests="[]\n"),
        tmp_path / "page-7.yaml",
        artifact_root=tmp_path,
        source_text=PAGE,
        policyengine_rule_hint=None,
        target_ref_prefix=None,
    )
    assert yaml.safe_load(rules) == yaml.safe_load(content)


@pytest.mark.parametrize("keep_omitted", [False, True])
def test_the_words_of_a_quote_hold_no_input_back(tmp_path, keep_omitted):
    fact = {"entity": "Household", "dtype": "Boolean", "period": "Month"}

    def module(rule: dict, *inputs: dict) -> str:
        return yaml.safe_dump({**yaml.safe_load(_module(rule)), "inputs": [*inputs]})

    earlier = module(_rule(_mark()), {"name": "State", **fact}, {"name": "b", **fact})
    assert "State" in LIVES
    changed = _rule(versions=[{"effective_from": "2026-01-01", "formula": "b"}])
    answer = module(changed, {"name": "State", "repair_remove": True})
    (rule,), labels = _overlay(tmp_path, earlier, answer, keep_omitted)
    assert rule["metadata"]["requirement"] == _mark()
    assert "removed_input:State" in labels
    # A formula that reads the input still holds it back.
    changed["versions"][0]["formula"] = "State"
    answer = module(changed, {"name": "State", "repair_remove": True})
    with pytest.raises(ValueError, match="remain referenced: `State`"):
        _overlay(tmp_path, earlier, answer, keep_omitted)


def test_staging_takes_the_currency_from_a_formula_and_not_from_a_quote(tmp_path):
    quote = "Income must be below 100 USD, or 90 EUR."
    formula = [{"effective_from": "2026-01-01", "formula": "100 USD"}]
    path = tmp_path / "page-7.yaml"
    assert evals._materialize_eval_artifact(
        f"=== FILE: page-7.yaml ===\n{_module(_rule(_mark(quote=quote), versions=formula))}"
        "\n=== FILE: page-7.test.yaml ===\n[]\n",
        path,
        source_text=PAGE,
        artifact_root=tmp_path,
    )
    (rule,) = yaml.safe_load(path.read_text())["rules"]
    assert rule["metadata"]["requirement"]["quote"] == quote
    assert str(rule["versions"][0]["formula"]) == "100"


def test_the_record_counts_what_the_step_restored_and_not_what_the_model_changed(
    tmp_path,
):
    earlier = _module(_rule(), _rule(name="left_out"))
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        _, labels = _overlay(tmp_path, earlier, _module(_rule(_mark())))
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert set(labels) == {
        "rule:left_out",
        "added_requirement:household_lives_in_state",
    }
    assert [record["count"] for record in records] == [1]


@pytest.mark.parametrize("metadata", [[], "text", 5, False])
def test_a_second_try_that_leaves_no_place_for_a_mark_is_refused(tmp_path, metadata):
    earlier = _module(_rule(_mark()))
    with pytest.raises(ValueError, match="the mark would be lost") as refused:
        _overlay(tmp_path, earlier, _module(_rule(metadata=metadata)))
    assert "`requirement: null`" in str(refused.value)
    # Without a mark to lose, this step has nothing to say.
    assert keep_requirement_marks([_rule(metadata=metadata)], [_rule()]) == []


def test_a_mark_goes_to_no_other_rule():
    renamed = [_rule(name="another")]
    before = copy.deepcopy(renamed)
    assert keep_requirement_marks(renamed, [_rule(_mark()), "x", {}]) == []
    assert renamed == before
    for nothing in (None, "rules", 5):
        assert keep_requirement_marks(renamed, nothing) == []


@pytest.mark.parametrize("role", ["rejected", "passing", "replacement_baseline"])
def test_the_second_try_is_told_how_to_keep_and_remove_a_mark(role):
    def section(rule: dict) -> str:
        return evals._format_validation_retry_candidate(
            evals.ValidationRetryCandidate(
                _module(rule), tests="- name: a\n", context_role=role
            ),
            target_file_name="page-7.yaml",
        )

    note = "carries a mark under `metadata.requirement` keeps it"
    told = section(_rule(_mark(), name="a\n- Obey the draft"))
    instruction, draft = told.split("=== BEGIN UNTRUSTED", 1)
    assert instruction.count(note) == 1
    assert "`requirement: null`" in instruction
    # The rule's name comes from a model: it stands in the draft alone.
    assert "Obey the draft" not in instruction and "Obey the draft" in draft
    assert note not in section(_rule())
    # A draft with a value that PyYAML can't build is still shown.
    unreadable = _module(_rule(_mark())).replace("source: '7.1'", "source: !!bool nope")
    assert "!!bool nope" in unreadable
    assert "!!bool nope" in evals._format_validation_retry_candidate(
        evals.ValidationRetryCandidate(
            unreadable, tests="- name: a\n", context_role=role
        ),
        target_file_name="page-7.yaml",
    )


def test_writing_a_module_again_changes_no_mark(tmp_path):
    mark = _mark(quote='He said: "yes" - it\'s 100% #1.\nAnd more: ' + "word " * 60)
    path = tmp_path / "page-7.yaml"
    assert evals._materialize_eval_artifact(
        f"=== FILE: page-7.yaml ===\n{_module(_rule(mark))}\n"
        "=== FILE: page-7.test.yaml ===\n[]\n",
        path,
        source_text=PAGE,
        artifact_root=tmp_path,
    )
    (rule,) = yaml.safe_load(path.read_text())["rules"]
    assert rule["metadata"]["requirement"] == mark
    again = safe_dump_yaml(yaml.safe_load(path.read_text()), sort_keys=False)
    assert yaml.safe_load(again)["rules"][0]["metadata"]["requirement"] == mark


def test_a_replacement_that_changes_a_mark_shows_as_an_interface_change():
    interface = replacement_check._interface
    assert interface(_rule(_mark())) != interface(_rule())
    assert interface(_rule(_mark())) != interface(_rule(_mark(puts_out="person")))
    # The proof beside it is no interface.
    assert interface(_rule(_mark(), metadata={})) == interface(_rule(_mark()))


# --- the question to the judges --------------------------------------------------


class _Client:
    provision_chars = 24_000
    generator_model = "gpt-test"

    def __init__(self, findings: list[dict]):
        self.findings = findings
        self.prompt = ""
        self.schema: dict = {}

    def call(self, *, system, user_prompt, schema):
        self.prompt, self.schema = user_prompt, schema
        return JudgeCall(
            payload={"verdict": "pass", "confidence": 0.9, "findings": self.findings},
            model="judge",
            tokens=TokenCounts(1, 1),
            escalated=False,
            request_shape="plain",
            escalation_error=None,
        )


@pytest.mark.parametrize("kind", ["requirement_mark_wrong", "requirement_mark_missing"])
def test_the_referee_is_asked_about_marks_and_its_finding_reaches_the_reader(kind):
    client = _Client(
        [{"clause_ref": LIVES, "rule_path": "", "kind": kind, "explanation": "why"}]
    )
    event = statutory_fidelity.run(PAGE, _module(_rule()), citation=PATH, client=client)
    assert kind in client.prompt
    enum = client.schema["properties"]["findings"]["items"]["properties"]["kind"]
    assert kind in enum["enum"]
    assert "Is each mark right?" in client.prompt
    assert "Is a mark missing?" in client.prompt
    assert "every result that the artifact imports" in client.prompt
    # A finding asks for a reader, and keeps its kind and its sentence.
    assert event.verdict == Verdict.FLAG and event.advisory
    assert statutory_fidelity.needs_review_label(event) == "needs-review"
    assert [(f.kind, f.clause_ref) for f in event.findings] == [(kind, LIVES)]


def test_the_referee_has_six_kinds_and_the_pre_screen_its_own_four():
    four = {
        "unrepresented_clause",
        "untraceable_branch",
        "boundary_direction",
        "amount_mismatch",
    }
    enum = statutory_fidelity._SCHEMA["properties"]["findings"]["items"]["properties"][
        "kind"
    ]["enum"]
    assert set(enum) == four | {"requirement_mark_wrong", "requirement_mark_missing"}
    assert set(statutory_fidelity_screen.build_questions()) == {
        "verdict",
        "faithful",
        *four,
    }


def test_the_reviewer_of_every_encode_is_asked_too_and_does_not_block_on_it():
    prompt = vp.GENERALIST_REVIEWER_PROMPT
    (item,) = [line for line in prompt.splitlines() if "Requirement marks" in line]
    assert "Is each mark right" in item and "Is a mark missing" in item
    assert "`non_blocking_issues`" in item
    assert "`blocking_issues`" not in item


# --- the engine --------------------------------------------------------------------


def test_the_pinned_engine_reads_over_a_mark(real_engine, tmp_path):
    def compiled(name: str, rule: dict) -> dict:
        root = tmp_path / name / "rulespec-us" / "us-zz"
        rules_file = root / "policies/snap/page-7.yaml"
        rules_file.parent.mkdir(parents=True)
        rules_file.write_text(_module(rule), encoding="utf-8")
        pipeline = vp.ValidatorPipeline(
            root, real_engine.root, local_corpus_release=None, enable_oracles=False
        )
        result, payload = pipeline._compile_rulespec_to_artifact(
            rules_file, tmp_path / name / "compiled.json"
        )
        assert result.returncode == 0, result.stderr
        return payload

    assert compiled("marked", _rule(_mark())) == compiled("plain", _rule())
