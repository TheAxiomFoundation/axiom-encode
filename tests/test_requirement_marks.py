"""The mark for a requirement: `metadata.requirement` on a yes/no rule.

The page text and the modules are invented, except that they follow the form of
a State manual's page.
"""

from __future__ import annotations

import copy
import json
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
    repeated_mark_problem,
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
        # Values that PyYAML refuses with a plain Python error.
        "format: rulespec/v1\nrules: [{metadata: {requirement: {a: !!bool nope}}}]\n",
        "format: rulespec/v1\nrules: [{metadata: {requirement: {a: !!int ''}}}]\n",
        "format: rulespec/v1\nrules: [{metadata: {requirement: {a: 2026-02-31}}}]\n",
    ],
)
def test_a_document_without_marked_rules_gives_no_issue(content):
    def never() -> str:
        raise AssertionError("no mark, so no page is read")

    assert find_requirement_mark_issues(content, page_text=never) == []


def test_the_page_is_read_once_however_many_marks_it_has():
    read = []
    rules = [_rule(_mark(quote=f"Not there {n}."), name=f"r{n}") for n in range(5)]
    issues = find_requirement_mark_issues(
        _module(*rules), page_text=lambda: read.append(1) or PAGE
    )
    assert (len(issues), len(read)) == (5, 1)


# --- the check: a whole sentence ------------------------------------------------

UNLESS = "The household must live here unless displaced."
LIST = (
    "A household must:\n(1) live in the State;\n(2) file a form; and\n"
    "(3) sign it.\nMore text."
)
RUN_IN = "7 . 1 R E S I D E N C E A household must live here. See 8.2. More."


@pytest.mark.parametrize(
    ("page", "quote"),
    [
        (f"Before. {UNLESS} After.", UNLESS),
        (f"Before. {UNLESS} After.", f"Before. {UNLESS}"),
        (f"{UNLESS[:-1]}\n\nNext paragraph.", UNLESS[:-1]),
        (LIST, "(2) file a form; and"),
        (LIST, "live in the State;"),
        (
            LIST,
            "A household must: (1) live in the State; (2) file a form; and (3) sign it.",
        ),
        ("No one may if: (A) out; or (B) barred. More.", "(A) out;"),
        # A heading without a full stop stands in the same stored paragraph.
        (RUN_IN, "A household must live here."),
        ("1.2 Limits of Resources The limit is $5. More.", "The limit is $5."),
        # The end of the page ends every quote.
        (
            "The person: (A) is out; (B) is barred;",
            "The person: (A) is out; (B) is barred;",
        ),
    ],
)
def test_a_whole_sentence_or_list_item_passes(page, quote):
    assert _quote_problem(page, quote) is None


@pytest.mark.parametrize(
    ("page", "quote", "printed"),
    [
        (f"Before. {UNLESS} After.", "must", UNLESS),
        (f"Before. {UNLESS} After.", "The household must live here", UNLESS),
        (f"Before. {UNLESS} After.", UNLESS[4:], UNLESS),
        (
            "Live in the U.S. unless out. More.",
            "Live in the U.S.",
            "Live in the U.S. unless out.",
        ),
        (
            "Be a U.S. Citizen unless out. More.",
            "Be a U.S.",
            "Be a U.S. Citizen unless out.",
        ),
        ("Obey 7 CFR 273.3 or go. More.", "Obey 7 CFR 273.", "Obey 7 CFR 273.3 or go."),
        # A word that turns the meaning is no heading.
        (
            "No Household may live there. More.",
            "Household may live there.",
            "No Household may live there.",
        ),
        (
            "Some Households must go. More.",
            "Households must go.",
            "Some Households must go.",
        ),
        (
            "In Ohio Guests may stay. More.",
            "Guests may stay.",
            "In Ohio Guests may stay.",
        ),
        (
            "In Ohio, Residents must live here. More.",
            "Residents must live here.",
            "In Ohio, Residents must live here.",
        ),
        (
            "EXCEPTION: Guests may stay. More.",
            "Guests may stay.",
            "EXCEPTION: Guests may stay.",
        ),
        # The opening of a list alone, or with its first item only.
        (
            LIST,
            "A household must:",
            "A household must: (1) live in the State; (2) file a form; and (3) sign it.",
        ),
        (
            LIST,
            "A household must: (1) live in the State;",
            "A household must: (1) live in the State; (2) file a form; and (3) sign it.",
        ),
        # A paragraph that goes on after a line break or a page's end.
        (
            "Live here unless\n\nthe Agency says no. More.",
            "Live here unless",
            "Live here unless the Agency says no.",
        ),
    ],
)
def test_a_part_of_a_sentence_is_refused_with_the_whole_one(page, quote, printed):
    issue = _quote_problem(page, quote)
    assert issue is not None and "only a part of a sentence" in issue
    assert issue.endswith(f'The page prints: "{printed}"')
    # What the message prints is accepted.
    assert _quote_problem(page, printed) is None


def test_no_sentence_is_printed_when_more_than_one_fits():
    issue = _quote_problem("It must go. It must stay.", "must")
    assert issue is not None and "The page prints" not in issue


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
TWO_MARKS = """format: rulespec/v1
module:
  inputs: [{name: a, entity: Household, dtype: Boolean, period: Month}]
rules:
- name: twice
  kind: derived
  metadata:
    requirement: snap
    requirement: {benefit: snap, puts_out: household, quote: x}
"""
TWO_METADATA = """format: rulespec/v1
module:
  inputs: [{name: a, entity: Household, dtype: Boolean, period: Month}]
rules:
- name: twice
  metadata:
    requirement: {benefit: snap, puts_out: household, quote: x}
  metadata: {proof: {atoms: []}}
"""


@pytest.mark.parametrize("content", [TWO_MARKS, TWO_METADATA])
def test_two_marks_in_one_rule_are_refused_before_a_step_loses_one(content, tmp_path):
    (issue,) = find_requirement_mark_issues(content, page_text=lambda: PAGE)
    assert issue.check == SHAPE
    assert "`twice`" in issue and "Write it once." in issue
    # A step that loads and writes the file would keep the last one alone.
    path = tmp_path / "page-7.yaml"
    assert evals._materialize_eval_artifact(
        f"=== FILE: page-7.yaml ===\n{content}\n=== FILE: page-7.test.yaml ===\n[]\n",
        path,
        source_text=PAGE,
        artifact_root=tmp_path,
    )
    assert repeated_mark_problem(path.read_text()) is not None
    # Neither an answer nor an earlier draft like this is laid over anything.
    right = _module(_rule(_mark(), name="twice"))
    with pytest.raises(ValueError, match="Write it once") as refused:
        _overlay(tmp_path, right, content)
    assert not isinstance(refused.value, evals._PreservedRepairOverlayError)
    with pytest.raises(evals._PreservedRepairOverlayError, match="Write it once"):
        _overlay(tmp_path, content, right)


def test_two_other_keys_or_two_marked_rules_are_no_repeated_mark():
    assert (
        repeated_mark_problem(_module(_rule(_mark()), _rule(_mark(), name="b"))) is None
    )
    assert repeated_mark_problem("rules: [{metadata: {a: 1, a: 2}}]") is None
    for other in ("rules: text", "rules: {a: 1}", "[a]", "", "rules: ["):
        assert repeated_mark_problem(other) is None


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

    def checks(rule: dict, **module) -> list[str]:
        content = yaml.safe_load(_module(rule))
        content["module"].update(module)
        rules_file.write_text(yaml.safe_dump(content), encoding="utf-8")
        with vp._authoritative_corpus_scope(pipeline.local_corpus_release):
            result = pipeline._run_rulespec_ci_impl(rules_file)
        return [
            issue.check
            for issue in result.issues
            if isinstance(issue, ValidationIssue) and issue.check.startswith(CATEGORY)
        ]

    assert checks(_rule(_mark())) == []
    assert checks(_rule(_mark(quote="The office must file a note."))) == [QUOTE]
    assert checks(_rule(_mark(puts_out="person"))) == [RULE]
    # No such page in the release, and no page named at all.
    unknown = {"corpus_citation_path": "us-zz/manual/snap/page-8"}
    assert checks(_rule(_mark()), source_verification=unknown) == [QUOTE]
    assert checks(_rule(_mark()), source_verification={}) == [QUOTE]


def test_without_a_law_release_a_mark_is_refused_and_nothing_breaks():
    assert vp._cited_page_text(_module(_rule(_mark()))) is None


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


def _overlay(tmp_path, earlier: str, answer: str) -> tuple[list[dict], tuple[str, ...]]:
    path = tmp_path / "page-7.yaml"
    path.write_text(answer)
    labels = evals._recorded_retry_candidate_overlay(
        path, artifact_root=tmp_path, candidate=evals.ValidationRetryCandidate(earlier)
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
    assert labels_of(plain, without) == (plain["metadata"], [])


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
