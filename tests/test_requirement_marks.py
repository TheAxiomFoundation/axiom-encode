"""The mark for a requirement: `metadata.requirement` on a yes/no rule.

The page text and the modules are invented, except that they follow the form of
a State manual's page.
"""

from __future__ import annotations

import copy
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
        _module(*rules), source_text=page, module="us-zz/page-7.yaml"
    )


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
    assert find_requirement_mark_issues(content, source_text=PAGE) == []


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
    assert 'The page prints: "\u201cA household\u201d must live' in issue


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


@pytest.mark.parametrize("given", [True, False])
def test_the_ci_step_compares_a_mark_with_the_page(tmp_path, monkeypatch, given):
    def compile_failure(self, rules_file, output_path):
        return SimpleNamespace(returncode=1, stdout="", stderr="stopped here"), None

    monkeypatch.setattr(
        vp.ValidatorPipeline, "_compile_rulespec_to_artifact", compile_failure
    )
    # The page's text comes from the caller, or from the law release.
    monkeypatch.setattr(
        vp,
        "_extract_source_verification_text",
        lambda content, source_texts=None: None if given else PAGE,
    )
    root = tmp_path / "rulespec-us" / "us-zz"
    rules_file = root / "policies/snap/page-7.yaml"
    rules_file.parent.mkdir(parents=True)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "nonexistent-engine",
        local_corpus_release=None,
        enable_oracles=False,
        source_text=PAGE if given else None,
    )

    def checks(rule: dict) -> list[str]:
        module = yaml.safe_load(_module(rule))
        del module["module"]  # its path would need a law release here
        rules_file.write_text(yaml.safe_dump(module), encoding="utf-8")
        return [
            issue.check
            for issue in pipeline._run_rulespec_ci_impl(rules_file).issues
            if isinstance(issue, ValidationIssue) and issue.check.startswith(CATEGORY)
        ]

    assert checks(_rule(_mark())) == []
    assert checks(_rule(_mark(quote="Not there."))) == [QUOTE]
    assert checks(_rule(_mark(puts_out="person"))) == [RULE]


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


def test_a_second_try_can_change_a_mark_and_take_it_away(tmp_path):
    other = _mark(quote="The Agency will not require an intent to stay.")
    (rule,), labels = _overlay(tmp_path, _module(_rule(_mark())), _module(_rule(other)))
    assert rule["metadata"]["requirement"] == other
    assert not [label for label in labels if "requirement:" in label]
    without = _rule(metadata={"proof": {"atoms": []}, "requirement": None})
    (rule,), labels = _overlay(tmp_path, _module(_rule(_mark())), _module(without))
    assert rule["metadata"] == {"proof": {"atoms": []}}
    assert "removed_requirement:household_lives_in_state" in labels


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

    note = "carry a mark under `metadata.requirement`: `household_lives_in_state`"
    told = section(_rule(_mark()))
    assert told.count(note) == 1
    assert "`requirement: null`" in told
    assert "carry a mark" not in section(_rule())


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


@pytest.mark.parametrize("kind", statutory_fidelity.REQUIREMENT_MARK_KINDS)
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


def test_the_pre_screen_keeps_its_own_four_questions():
    questions = statutory_fidelity_screen.build_questions()
    assert not set(questions) & set(statutory_fidelity.REQUIREMENT_MARK_KINDS)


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
