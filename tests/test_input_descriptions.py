"""Each fact that a new file asks for has a description. The law here is made up."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.checks import issue_is_advisory
from axiom_encode.harness import evals, input_descriptions
from axiom_encode.harness.input_descriptions import (
    CHECK_CHOICES,
    CHECK_LOOK_AGAIN,
    CHECK_MISSING,
    checked_for_descriptions,
    find_input_description_issues,
)
from axiom_encode.harness.validator_pipeline import ValidationResult
from axiom_encode.prompts import encoder
from tests import test_check_enforcement as enforcement
from tests import test_generate_from_repair_candidate as repair

MODULE = "us-zz:policies/heating/grant"
WORDS = "Whether this child is under 16 on the first day of the month."


def _fact(name="child_counts", **fields):
    entry = {"name": name, "entity": "Person", "dtype": "Judgment", "period": "Month"}
    return {**entry, **fields}


def _file(*facts, imports=None, rules=None, **extra):
    payload = {
        "format": "rulespec/v1",
        **({"imports": imports} if imports else {}),
        "inputs": list(facts),
        "rules": rules or [{"name": "grant", "kind": "derived"}],
        **extra,
    }
    return yaml.safe_dump(payload, sort_keys=False)


def _read(*names, module=MODULE):
    return [{"slot": n, "request_names": [f"{module}#input.{n}"]} for n in names]


def _find(content, catalog=None, tests=None, **run):
    return checked_for_descriptions(find_input_description_issues, **run)(
        content,
        module=MODULE,
        catalog=catalog,
        tests=tests,
        module_path="us-zz/grant.yaml",
    )


def _checks(issues):
    return [issue.check for issue in issues]


@pytest.mark.parametrize("words", [None, "", "  \n ", 5, [WORDS]])
def test_a_fact_without_words_is_refused(words):
    fact = _fact() if words is None else _fact(description=words)
    [issue] = _find(_file(fact), _read("child_counts"))
    assert issue.check == CHECK_MISSING.id and not issue_is_advisory(issue)
    assert issue.startswith("[rulespec:input-description] These facts have no ")
    assert "`child_counts`" in issue
    assert issue.subject.module == "us-zz/grant.yaml"


@pytest.mark.parametrize("catalog", [None, _read("child_counts")])
def test_a_described_fact_passes(catalog):
    assert _find(_file(_fact(description=WORDS)), catalog) == []


def test_the_mapping_form_of_the_list_is_read():
    block = {"child_counts": {"entity": "Person"}, "b": {"description": WORDS}}
    [issue] = _find(_file(inputs=block), _read("child_counts", "b"))
    assert "`child_counts`." in issue and "`b`" not in issue


def test_one_finding_names_every_fact_once():
    facts = [_fact("a"), _fact("a"), _fact("b", description=WORDS), _fact("c")]
    [issue] = _find(_file(*facts), _read("a", "b", "c"))
    assert "These facts have no description: `a`, `c`." in issue


def test_a_fact_that_the_list_leaves_out_is_refused():
    [issue] = _find(_file(_fact(description=WORDS)), _read("child_counts", "rent"))
    assert issue.check == CHECK_MISSING.id
    assert "`inputs` doesn't list them: `rent`." in issue
    assert "have no description" not in issue


def test_a_fact_of_an_imported_file_is_not_asked_for():
    others = _read("income", "rent", module="us-zz:policies/heating/income")
    catalog = [*_read("child_counts"), *others]
    content = _file(_fact(description=WORDS), _fact("income"))
    # `income` stands in the list although only the other file reads it.
    [issue] = _find(content, catalog)
    assert issue.check == CHECK_LOOK_AGAIN.id
    assert "No rule of this file reads these listed facts: `income`." in issue


def test_a_fact_that_both_files_read_belongs_to_this_one_too():
    names = ["us-zz:policies/heating/income#input.child_counts"]
    names.append(f"{MODULE}#input.child_counts")
    catalog = [{"slot": "child_counts", "request_names": names}]
    assert _checks(_find(_file(_fact()), catalog)) == [CHECK_MISSING.id]


@pytest.mark.parametrize("imports", [None, ["us-zz:policies/heating/income"]])
def test_a_table_key_that_is_a_rule_is_no_fact(imports):
    table = {"name": "amounts", "kind": "parameter", "indexed_by": "size_used"}
    rules = [table] if imports else [table, {"name": "size_used", "kind": "derived"}]
    content = _file(_fact(description=WORDS), imports=imports, rules=rules)
    assert _find(content, _read("child_counts", "size_used")) == []


def test_a_table_key_that_can_only_be_a_fact_is_one():
    table = {"name": "amounts", "kind": "parameter", "indexed_by": "size"}
    content = _file(_fact(description=WORDS), rules=[table])
    [issue] = _find(content, _read("child_counts", "size"))
    assert "`size`" in issue and issue.check == CHECK_MISSING.id


def test_words_that_only_repeat_the_name_are_reported():
    fact = _fact(
        "child_counts_for_grant", description="Whether the child counts for a grant."
    )
    [issue] = _find(_file(fact), _read("child_counts_for_grant"))
    assert issue.check == CHECK_LOOK_AGAIN.id and issue_is_advisory(issue)
    assert "only repeat the name: `child_counts_for_grant`" in issue


def test_a_failed_compile_leaves_the_list_to_look_at():
    [issue] = _find(_file(_fact(), _fact("rent", description=WORDS)), None)
    assert issue.check == CHECK_MISSING.id and "`rent`" not in issue


@pytest.mark.parametrize("catalog", [{}, [{"slot": 1}], [{"slot": "x"}], ["x"]])
def test_an_unreadable_catalog_counts_as_none(catalog):
    assert _find(_file(_fact(description=WORDS)), catalog) == []


@pytest.mark.parametrize(
    "content",
    [
        "a: [",
        "- a",
        "format: rulespec/v1\n",
        "inputs: 3\n",
        _file(_fact(), module={"kind": "composition"}),
    ],
)
def test_other_files_give_nothing(content):
    assert _find(content) == []


def test_only_a_run_of_encode_has_the_check():
    content = _file(_fact())
    assert find_input_description_issues(content, module=MODULE) == []

    def broken():
        assert input_descriptions.check_is_on()
        raise OSError

    with pytest.raises(OSError):
        checked_for_descriptions(broken)()
    assert not input_descriptions.check_is_on()


ASKED = "us-zz/grant.yaml: ci: [rulespec:input-description] These facts have …"


@pytest.mark.parametrize(
    "candidate, findings, check",
    [
        (_file(_fact()), (), CHECK_LOOK_AGAIN),
        (_file(_fact()), ("ci: [proof:evidence] Something else",), CHECK_LOOK_AGAIN),
        (_file(_fact()), (ASKED,), CHECK_MISSING),
        (_file(_fact(description=WORDS)), (), CHECK_MISSING),
        ("a: [", (), CHECK_MISSING),
    ],
)
def test_an_earlier_candidate_without_words_gets_a_report(candidate, findings, check):
    issues = _find(
        _file(_fact("rent")),
        _read("rent"),
        candidate=candidate,
        candidate_findings=findings,
    )
    assert _checks(issues) == [check.id]


def test_a_fact_that_the_earlier_candidate_never_listed_gets_a_report():
    rule = {"name": "grant", "versions": [{"formula": "rent + 1"}]}
    candidate = _file(_fact(description=WORDS), rules=[rule])
    content = _file(_fact(description=WORDS))
    for name, check in [("rent", CHECK_LOOK_AGAIN), ("ren", CHECK_MISSING)]:
        issues = _find(content, _read("child_counts", name), candidate=candidate)
        assert _checks(issues) == [check.id]


# Words that a fact can have

METERED = {"value": "metered", "label": "A bill for the amount used."}
STORED = {"value": "delivered", "label": "Fuel bought in advance, such as oil."}
FORMULA = 'if heating == "metered": 40 else: 25'


def _heating(formula=FORMULA, **fields):
    fact = _fact("heating", dtype="String", description="What the heating bill is for.")
    rule = {"name": "grant", "kind": "derived", "versions": [{"formula": formula}]}
    return _file({**fact, **fields}, rules=[rule])


def _case(*words, name="heating", module=MODULE):
    key = f"{module}#input.{name}"
    return yaml.safe_dump([{"name": w, "input": {key: w}} for w in words])


def test_a_fact_compared_with_a_word_needs_choices():
    [issue] = _find(_heating(), _read("heating"), _case("metered", "delivered"))
    assert issue.check == CHECK_CHOICES.id and not issue_is_advisory(issue)
    assert "A formula compares `heating` with a word." in issue
    assert "The words in use: 'metered', 'delivered'." in issue


@pytest.mark.parametrize(
    "formula",
    [
        FORMULA,
        "if heating != 'metered': 40 else: 25",
        'if "metered" == heating: 40 else: 25',
        'match heating:\n  "metered" => 40\n  _ => 25',
        'if (cold and heating == "metered"): 40 else: 25',
    ],
)
def test_each_form_of_the_comparison_is_read(formula):
    assert _checks(_find(_heating(formula))) == [CHECK_CHOICES.id]
    choices = [METERED, STORED]
    assert _find(_heating(formula, choices=choices), tests=_case("delivered")) == []


@pytest.mark.parametrize(
    "formula",
    [
        "if heating == other: 40 else: 25",
        "if heating: 40 else: 25",
        '# heating == "metered"\n40',
        'if grant_kind == "metered": 40 else: 25',
        "",
    ],
)
def test_without_a_comparison_with_a_word_nothing_is_asked(formula):
    assert _find(_heating(formula)) == []


def test_a_rule_compared_with_a_word_is_no_fact():
    rules = [
        {"name": "kind", "kind": "derived"},
        {"name": "grant", "versions": [{"formula": 'if kind == "a": 1 else: 2'}]},
    ]
    content = _file(_fact(description=WORDS), rules=rules)
    assert _find(content, _read("child_counts")) == []


@pytest.mark.parametrize(
    "choices",
    [
        [],
        "metered",
        ["metered"],
        [{"value": "metered"}],
        [{**METERED, "label": " "}],
        [{**METERED, "note": "x"}],
        [{"value": True, "label": "Yes."}],
        [METERED, {**METERED, "label": "Again."}],
        {"metered": "A bill for the amount used."},
    ],
)
def test_choices_in_another_form_are_refused(choices):
    [issue] = _find(_heating(choices=choices), tests=_case("metered"))
    assert issue.check == CHECK_CHOICES.id and "exactly `value` and `label`" in issue


def test_an_unlisted_fact_needs_choices_too():
    rule = {"name": "grant", "kind": "derived", "versions": [{"formula": FORMULA}]}
    unlisted, choices = _find(_file(rules=[rule]), _read("heating"))
    assert _checks([unlisted, choices]) == [CHECK_MISSING.id, CHECK_CHOICES.id]
    assert "The words in use: 'metered'." in choices


def test_a_word_of_a_formula_or_a_test_has_to_be_among_them():
    [issue] = _find(_heating(choices=[STORED]), tests=_case("delivered", "wood"))
    assert issue.check == CHECK_CHOICES.id
    assert "`choices` of `heating` leave out 'metered', 'wood'" in issue


def test_words_of_other_facts_in_the_tests_do_not_count():
    other = _case("coal", module="us-zz:policies/heating/income")
    more = _case("oil", name="heating_before")
    [issue] = _find(_heating(), tests=other + more)
    assert "The words in use: 'metered'." in issue


def test_a_word_in_a_row_of_a_list_counts():
    row = {f"{MODULE}#input.heating": "wood"}
    tests = yaml.safe_dump([{"input": {f"{MODULE}#relation.homes": [row]}}])
    [issue] = _find(_heating(choices=[METERED]), tests=tests)
    assert "leave out 'wood'" in issue


def test_an_unused_choice_and_a_bare_label_are_reported():
    bare = {"value": "metered", "label": "Metered."}
    issues = _find(_heating(choices=[bare, STORED]), tests=_case("metered"))
    assert _checks(issues) == [CHECK_LOOK_AGAIN.id] * 2
    assert "uses these choices of `heating`: 'delivered'" in issues[0]
    assert "only repeat the word: 'metered'" in issues[1]


@pytest.mark.parametrize(
    "candidate, findings, check",
    [
        (_heating(), (), CHECK_LOOK_AGAIN),
        (_heating(), ("[rulespec:input-choices] A formula …",), CHECK_CHOICES),
        (_heating(), (ASKED,), CHECK_LOOK_AGAIN),
        (_heating(choices=[METERED]), (), CHECK_CHOICES),
        (_file(_fact()), (), CHECK_CHOICES),
    ],
)
def test_an_earlier_candidate_without_choices_gets_a_report(candidate, findings, check):
    issues = _find(_heating(), candidate=candidate, candidate_findings=findings)
    assert _checks(issues) == [check.id]


# The place in `encode`


def _judge(tmp_path, monkeypatch, content, *, existing=False, on=True):
    """What the encoder's own judgement of a draft says, without engine or model."""
    monkeypatch.setattr(enforcement, "CONTENT", content)
    run = enforcement._evaluate
    ci = ValidationResult("ci", passed=True)
    if not existing:
        monkeypatch.setattr(
            evals, "_relative_rulespec_source_path", lambda _path: tmp_path / "none"
        )
    if on:
        run = checked_for_descriptions(run)
    return run(tmp_path, monkeypatch, ci)


def test_encode_refuses_the_draft_of_a_new_file(tmp_path, monkeypatch, caplog):
    fact = _fact("rent", description="Rent.")
    with caplog.at_level("WARNING"):
        metrics = _judge(tmp_path, monkeypatch, _file(_fact(), fact))
    assert metrics.ci_pass is False
    [issue] = metrics.ci_issues
    assert issue.check == CHECK_MISSING.id and "`child_counts`" in issue
    [record] = metrics.advisory_issues
    assert record["check"] == CHECK_LOOK_AGAIN.id and "`rent`" in record["message"]
    assert [r.name for r in caplog.records if CHECK_LOOK_AGAIN.id in r.message] == [
        "axiom_encode.harness.input_descriptions"
    ]


@pytest.mark.parametrize("case", [{"existing": True}, {"on": False}])
def test_an_existing_file_and_other_callers_are_left_alone(tmp_path, monkeypatch, case):
    metrics = _judge(tmp_path, monkeypatch, _file(_fact()), **case)
    assert (metrics.ci_pass, metrics.ci_issues, metrics.advisory_issues) == (
        True,
        [],
        [],
    )


@pytest.mark.parametrize("first", [None, "older finding"])
def test_an_earlier_error_of_the_step_stays_the_first(first):
    result = ValidationResult(
        "ci", first is None, issues=[first] if first else [], error=first
    )
    [issue] = _find(_file(_fact()))
    input_descriptions.add_to_ci_result(result, [issue], unit=None)
    assert result.passed is False and result.issues[-1] is issue
    assert result.error == (first or issue)


def test_encode_starts_each_try_with_its_candidate(tmp_path):
    seen = []

    def look(*_args, **_kwargs):
        seen.append(input_descriptions._RUN.get())
        raise RuntimeError("seen")

    with patch("axiom_encode.cli.run_model_eval", side_effect=look):
        with contextlib.suppress(RuntimeError, SystemExit):
            repair._encode(repair._args(tmp_path), [])
    assert seen and seen[0].candidate == repair.MODULE and seen[0].findings == ()


# What the encoder is told

SENTENCE = (
    "The `description` of an input says what counts, whose fact it is, and for which "
    "day or month where that matters. Whoever enters the fact doesn't see the page."
)

CHOICES_SENTENCE = (
    "An input that a formula compares with a word also has `choices` in its entry: a "
    "list of `value` and `label` with every word that a formula or a test uses, and no "
    "other. The `label` says what belongs under the word."
)


def test_both_prompts_say_it_once(tmp_path):
    from tests.test_range_bound_prompt_rule import _copies

    for prompt in _copies(tmp_path).values():
        flat = " ".join(prompt.split())
        assert flat.count(SENTENCE) == 1
        assert "`entity`, `dtype`, `period`, and `description`" in flat
        assert flat.count(CHOICES_SENTENCE) == 1
    assert encoder.__version__ >= 15


def test_the_rule_reads_the_catalog_of_the_compile_step(tmp_path):
    """The names come from the draft's place in the checkout."""
    root = tmp_path / "rulespec-us" / "us-zz"
    draft = root / "policies" / "heating" / "grant.yaml"
    draft.parent.mkdir(parents=True)
    draft.write_text(_heating(choices=[METERED]))
    draft.with_name("grant.test.yaml").write_text(_case("wood"))
    pipeline = SimpleNamespace(
        policy_repo_path=root,
        source_citation_path=None,
        _compile_issue_module=lambda path: path.name,
    )
    ci = ValidationResult("ci", passed=True)
    compiled = ValidationResult(
        "compile", True, details={"input_catalog": _read("heating", "rent")}
    )
    checked_for_descriptions(evals._apply_input_description_issues)(
        ci,
        compiled,
        rulespec_file=tmp_path / "out" / "policies" / "heating" / "grant.yaml",
        policy_repo_root=tmp_path / "empty",
        validation_file=draft,
        pipeline=pipeline,
    )
    first, second = ci.issues
    assert "`rent`" in first and "`heating`" not in first
    assert second.check == CHECK_CHOICES.id and "leave out 'wood'" in second
