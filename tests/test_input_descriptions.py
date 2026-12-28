"""Each fact that a new file asks for has a description. The law here is made up."""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.checks import issue_is_advisory
from axiom_encode.harness import evals, input_descriptions, validator_pipeline
from axiom_encode.harness.evals import EvalPromptResponse
from axiom_encode.harness.input_descriptions import (
    CHECK_LOOK_AGAIN,
    CHECK_MISSING,
    checked_for_descriptions,
    find_input_description_issues,
)
from axiom_encode.harness.source_statement_checks import floor_constructs
from axiom_encode.harness.validator_pipeline import ValidationResult
from axiom_encode.prompts import encoder
from tests import test_check_enforcement as enforcement
from tests import test_encode_unread_input_apply as unread
from tests import test_evals as full_run
from tests import test_generate_from_repair_candidate as repair

run_encode_apply = unread.run_encode_apply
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


def _find(content, catalog=None, rule_names=(), new_file=True):
    return find_input_description_issues(
        content,
        module=MODULE,
        compiled={"input_catalog": catalog, "rule_names": list(rule_names)},
        module_path="us-zz/grant.yaml",
        new_file=new_file,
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


def test_a_fact_that_an_import_lists_is_listed_here_too():
    names = ["us-zz:policies/heating/income#input.rent", f"{MODULE}#input.rent"]
    catalog = [*_read("child_counts"), {"slot": "rent", "request_names": names}]
    [issue] = _find(_file(_fact(description=WORDS)), catalog)
    assert "`inputs` doesn't list them: `rent`." in issue
    assert (
        "If an imported file lists one already, list it here too, with its description."
    ) in issue


def test_a_fact_that_both_files_read_belongs_to_this_one_too():
    names = ["us-zz:policies/heating/income#input.child_counts"]
    names.append(f"{MODULE}#input.child_counts")
    catalog = [{"slot": "child_counts", "request_names": names}]
    assert _checks(_find(_file(_fact()), catalog)) == [CHECK_MISSING.id]


@pytest.mark.parametrize("imported", [False, True])
def test_a_table_key_that_is_a_rule_is_no_fact(imported):
    table = {"name": "amounts", "kind": "parameter", "indexed_by": "size_used"}
    reader = {"name": "grant", "versions": [{"formula": "amounts[size_used]"}]}
    rules = [table, reader]
    if not imported:
        rules.append({"name": "size_used", "kind": "derived"})
    content = _file(_fact(description=WORDS), rules=rules)
    names = ["amounts", "grant", "size_used"] if imported else []
    assert _find(content, _read("child_counts", "size_used"), rule_names=names) == []


def _table(*formulas, imports=None, label="size"):
    """A table, a listed fact, one rule."""
    table = {"name": "amounts", "kind": "parameter", "indexed_by": label}
    versions = [{"formula": formula} for formula in formulas]
    rules = [table, {"name": "grant", "kind": "derived", "versions": versions}]
    return _file(_fact("people", description=WORDS), imports=imports, rules=rules)


@pytest.mark.parametrize(
    "formulas",
    [
        (),
        (40,),
        ("amounts[people]",),
        ("amounts[min(people, 8)]", "people + 1"),
        ("# by size\namounts[people]",),
        ('if people == "size": 1 else: 2',),
        # Not parsed: no read.
        ("amounts[size",),
    ],
)
@pytest.mark.parametrize("label", ["size", ["size"]])
def test_the_label_of_a_table_alone_is_no_fact(formulas, label):
    """The compiled file lists it anyway."""
    assert _find(_table(*formulas, label=label), _read("people", "size")) == []


@pytest.mark.parametrize(
    "formulas",
    [
        ("amounts[size]",),
        ("if people > 2: amounts[min(size, 8)] else: 0",),
        ("amounts[people]", "size * 2"),
        ("amounts[size", "amounts[size]"),
    ],
)
def test_a_label_that_a_formula_reads_is_a_fact(formulas):
    [issue] = _find(_table(*formulas), _read("people", "size"))
    assert issue.check == CHECK_MISSING.id and "list them: `size`." in issue


DEEP = ["(" * 151 + "size" + ")" * 151, "-" * 21 + "size", "not " * 21 + "size"]


@pytest.mark.parametrize("deep", DEEP, ids=["brackets", "minus", "not"])
def test_a_formula_that_is_too_deep_shows_no_read(deep):
    catalog = _read("people", "size")
    assert _find(_table(deep), catalog) == []
    [issue] = _find(_table(deep, "amounts[size]"), catalog)
    assert "list them: `size`." in issue


def test_an_import_of_something_else_does_not_excuse_a_label_that_is_read():
    content = _table(
        "amounts[size]", imports=["us-zz:policies/heating/income#supplement"]
    )
    names = ["amounts", "grant", "supplement"]
    [issue] = _find(content, _read("people", "size"), rule_names=names)
    assert issue.check == CHECK_MISSING.id and "list them: `size`." in issue


@pytest.mark.parametrize("versions", [None, 3, [3], [{}], {"formula": "size"}])
def test_a_damaged_rule_shows_no_read(versions):
    table = {"name": "amounts", "kind": "parameter", "indexed_by": "size"}
    content = _file(_fact(description=WORDS), rules=[{**table, "versions": versions}])
    assert _find(content, _read("child_counts", "size")) == []


def test_a_listed_label_needs_its_words_and_is_no_unused_fact():
    table = {"name": "amounts", "kind": "parameter", "indexed_by": "size"}
    [issue] = _find(_file(_fact("size"), rules=[table]), _read("size"))
    assert issue.check == CHECK_MISSING.id and "no description: `size`." in issue
    assert (
        _find(_file(_fact("size", description=WORDS), rules=[table]), _read("size"))
        == []
    )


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


@pytest.mark.parametrize("words", [None, WORDS])
def test_a_file_that_is_not_new_gets_reports_only(words):
    content = _file(_fact(description=words))
    catalog = _read("child_counts", "heating")
    old = _find(content, catalog, new_file=False)
    new = _find(content, catalog)
    assert [str(issue) for issue in old] == [str(issue) for issue in new] != []
    assert not any(map(issue_is_advisory, new)) and all(map(issue_is_advisory, old))


HEATING = 'if heating == "metered": 40 else: 25'


@pytest.mark.parametrize(
    "choices", [None, [], "metered", [{"value": "metered", "label": "A bill."}]]
)
def test_no_check_demands_choices(choices):
    fact = _fact("heating", dtype="String", description=WORDS)
    if choices is not None:
        fact["choices"] = choices
    rule = {"name": "grant", "versions": [{"formula": HEATING}]}
    assert _find(_file(fact, rules=[rule]), _read("heating")) == []


def test_the_check_is_on_during_a_try_only():
    assert not input_descriptions.check_is_on()

    def broken():
        assert input_descriptions.check_is_on()
        raise OSError

    with pytest.raises(OSError):
        checked_for_descriptions(broken)()
    assert not input_descriptions.check_is_on()


# The place in `encode`


def _judge(
    tmp_path, monkeypatch, content, *, target=Path("policies/new.yaml"), found=()
):
    """What the encoder's own judgement of a draft says, without engine or model."""
    monkeypatch.setattr(enforcement, "CONTENT", content)
    options = {} if target is None else {"target_relative_output": target}
    ci = ValidationResult("ci", passed=not found, issues=list(found))
    return enforcement._evaluate(tmp_path, monkeypatch, ci, **options)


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


@pytest.mark.parametrize("deep", DEEP, ids=["brackets", "minus", "not"])
def test_a_formula_that_is_too_deep_keeps_the_other_findings(
    tmp_path, monkeypatch, deep
):
    [construct] = floor_constructs(deep, {})
    found = [f"{construct.kind}: {construct.text[:20]}"]
    metrics = _judge(tmp_path, monkeypatch, _table(deep), found=found)
    assert (metrics.ci_pass, metrics.ci_issues) == (False, found)


def test_an_existing_file_gets_a_report(tmp_path, monkeypatch):
    target = Path("policies/guidance/candidate.yaml")
    metrics = _judge(tmp_path, monkeypatch, _file(_fact()), target=target)
    assert (metrics.ci_pass, metrics.ci_issues) == (True, [])
    [record] = metrics.advisory_issues
    assert record["check"] == CHECK_LOOK_AGAIN.id
    assert "have no description: `child_counts`" in record["message"]


def test_other_callers_get_nothing(tmp_path, monkeypatch):
    metrics = _judge(tmp_path, monkeypatch, _file(_fact()), target=None)
    assert (metrics.ci_pass, metrics.ci_issues) == (True, [])
    assert metrics.advisory_issues == []


@pytest.mark.parametrize("first", [None, "older finding"])
def test_an_earlier_error_of_the_step_stays_the_first(first):
    result = ValidationResult(
        "ci", first is None, issues=[first] if first else [], error=first
    )
    [issue] = _find(_file(_fact()))
    input_descriptions.add_to_ci_result(result, [issue], unit=None)
    assert result.passed is False and result.issues[-1] is issue
    assert result.error == (first or issue)


def test_encode_has_the_check_on_in_each_try(tmp_path):
    seen = []

    def look(*_args, **_kwargs):
        seen.append(input_descriptions.check_is_on())
        raise RuntimeError("seen")

    with patch("axiom_encode.cli.run_model_eval", side_effect=look):
        with contextlib.suppress(RuntimeError, SystemExit):
            repair._encode(repair._args(tmp_path), [])
    assert seen and all(seen)


@pytest.mark.parametrize("retained", [None, "kept", "rebound"])
@pytest.mark.parametrize("on", [False, True])
def test_a_run_judges_by_the_path_of_its_rule_file(tmp_path, monkeypatch, on, retained):
    """Not by its output folder, which can have the name of a rule folder."""
    page, target = "us-nc/statute/105/105-153.7", Path("statutes/42/x.yaml")
    release, _unit = full_run._write_test_source_unit(
        tmp_path, "Authoritative source.", citation_path=page
    )
    seen = []

    def judge(**kwargs):
        seen.append(kwargs.get("target_relative_output"))
        return full_run._yaml_parse_only_metrics(**kwargs)

    def generate(output_file, **_kwargs):
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text("rules: []\n")
        return EvalPromptResponse("x", 1), True, 0, frozenset({output_file})

    monkeypatch.setattr(evals, "_evaluate_artifact_in_scope", judge)
    monkeypatch.setattr(evals, "_run_prompt_eval_with_empty_artifact_retry", generate)
    options = {}
    if retained:
        options["validation_retry_candidate"] = evals.ValidationRetryCandidate(
            "rules: []\n", "[]\n"
        )
        options["accept_valid_retry_candidate"] = True
    if retained == "rebound":
        monkeypatch.setattr(
            evals,
            "_rebind_retained_candidate_proof_import_hashes",
            lambda **_kwargs: ["hash"],
        )
    run = evals.run_model_eval
    (checked_for_descriptions(run) if on else run)(
        citations=[page],
        runner_specs=["openai:model-a"],
        output_root=tmp_path / "policies" / "run",
        policy_path=full_run._canonical_rulespec_content_root(tmp_path, "us-nc"),
        runtime_axiom_rules_path=tmp_path / "engine",
        corpus_release=release,
        mode="repo-augmented",
        target_relative_output=target,
        **options,
    )
    judged = 2 if retained == "rebound" else 1
    assert seen == [target if on else None] * judged


def _heat_rule(description=None, formula="heat_requested"):
    payload = yaml.safe_load(unread._rulespec(formula))
    payload["inputs"][0]["description"] = description
    return yaml.safe_dump(payload)


def _apply_heat_rule(run_encode_apply, final, extra=(), more=None, **options):
    """One `encode --apply` whose overlay repairs a described draft to ``final``."""

    def validate(result, **kwargs):
        if observer := kwargs.get("validation_observer"):
            catalog = [unread._catalog_entry("heat_requested"), *extra]
            observer([(Path(result.output_file), unread._validation(catalog))])
        return True, [], {unread.RELATIVE_TARGET: final, **(more or {})}

    return run_encode_apply(
        _heat_rule("Whether the household asks for heat in the month of the claim."),
        unread._tests(),
        finding=False,
        validate=validate,
        **options,
    )


ASKED = "Whether the household asked for heat in the month."
ALSO = Path("statutes/26/1/j/3.yaml")


def _assert_refused(result, *words):
    outcome = result.run.outcome
    assert result.exit_code == 1, outcome
    assert outcome["status"] == "apply_blocked_validation"
    for text in words:
        assert text in outcome["apply_error"]
    result.apply.assert_not_called()
    result.signer.apply_ed25519_sign.assert_not_called()


def test_apply_refuses_final_files_that_lost_their_words(run_encode_apply):
    result = _apply_heat_rule(run_encode_apply, _heat_rule())
    _assert_refused(
        result, "[rulespec:input-description] These facts", "`heat_requested`"
    )


@pytest.mark.parametrize("shared", [False, True])
def test_apply_refuses_a_fact_that_only_the_compiled_list_shows(
    run_encode_apply, shared
):
    entry = unread._catalog_entry("rooms")
    if shared:
        entry = unread._catalog_entry("rooms", "us:statutes/other")
        entry["request_names"].append(f"{unread.ANCHOR}#input.rooms")
    result = _apply_heat_rule(run_encode_apply, _heat_rule(ASKED), [entry])
    _assert_refused(result, "`inputs` doesn't list them: `rooms`.")


def test_apply_stops_when_the_plan_of_a_new_file_cannot_be_read(
    run_encode_apply, monkeypatch
):
    """Also when a second look could read it."""
    read, calls = cli._planned_apply_file_bytes, []

    def fails_once(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise OSError("read error")
        return read(*args, **kwargs)

    monkeypatch.setattr(cli, "_planned_apply_file_bytes", fails_once)
    result = _apply_heat_rule(run_encode_apply, _heat_rule(ASKED))
    _assert_refused(result, "read error")


@pytest.mark.parametrize("existing", [False, True])
def test_apply_takes_described_and_existing_files(run_encode_apply, existing):
    if existing:
        result = _apply_heat_rule(
            run_encode_apply,
            _heat_rule(formula="not heat_requested"),
            replaced_rulespec=_heat_rule(),
            replaced_tests=unread._tests(),
        )
    else:
        # Words that only repeat the name are a report and stop nothing.
        result = _apply_heat_rule(
            run_encode_apply,
            _heat_rule("Heat is requested."),
            more={ALSO: "rules: []\n"},
        )
    assert result.exit_code == 0, result.run.outcome
    assert result.run.outcome["status"] == "apply_applied"
    result.apply.assert_called_once()
    plan = result.apply.call_args.kwargs["apply_plan"]
    if existing:
        assert plan is None
    else:
        # The writer gets the bytes that the check has read, with every other file.
        assert plan[0][ALSO] == b"rules: []\n"
        assert (
            plan[0][unread.RELATIVE_TARGET] == _heat_rule("Heat is requested.").encode()
        )


# What the encoder is told

SENTENCE = (
    "Every input has a `description`, whatever its `dtype`. It says what counts, whose "
    "fact it is, and for which day or month where that matters. Whoever enters the fact "
    "doesn't see the page. Descriptions and labels rest on the page's own words and add "
    "no condition that it doesn't state."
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
        assert (
            "keys referenced directly by formulas where the fact is true or false. A "
            "fact with `choices` gets one of its words."
        ) in flat
    assert encoder.__version__ >= 15


@pytest.mark.parametrize("role", ["rejected", "passing"])
def test_a_repair_is_told_to_add_what_no_finding_names(role):
    candidate = evals.ValidationRetryCandidate(
        _file(_fact()), "[]\n", context_role=role
    )

    def told(**options):
        text = evals._format_validation_retry_candidate(
            candidate, target_file_name="grant.yaml", **options
        )
        flat = " ".join(text.split())
        # The rule that the rest stays as it is, with this exception next to it.
        stays = flat.find("the findings do not name stays word for word")
        assert (stays >= 0) == (role == "passing")
        if stays >= 0:
            exception = (
                "One exception: an input that `inputs` leaves out gets an entry, and "
                "one without a `description` gets that"
            )
            assert 0 < flat.index(exception) - stays < 300
        return "Every input of the result needs its `description`" in flat

    assert told()
    # Such a repair can't change the module.
    assert role == "passing" or not told(tests_only=True)


def test_the_compile_step_hands_on_every_rule_name():
    program = {
        "parameters": [{"name": "rate"}, {"id": "us-zz:a#b"}],
        "derived": [{"name": "grant"}, {"name": "rate"}],
        "relations": [{"name": "homes"}],
    }
    names = validator_pipeline._compiled_rule_names({"program": program})
    assert names == ["grant", "rate"]
    assert validator_pipeline._compiled_rule_names({}) == []
    assert validator_pipeline._compiled_rule_names(None) == []


def test_the_rule_reads_the_catalog_of_the_compile_step(tmp_path):
    """The names come from the draft's place in the checkout."""
    root = tmp_path / "rulespec-us" / "us-zz"
    draft = root / "policies" / "heating" / "grant.yaml"
    draft.parent.mkdir(parents=True)
    draft.write_text(_file(_fact("heating", description=WORDS)))
    pipeline = SimpleNamespace(
        policy_repo_path=root,
        source_citation_path=None,
        _compile_issue_module=lambda path: path.name,
    )
    ci = ValidationResult("ci", passed=True)
    compiled = ValidationResult(
        "compile", True, details={"input_catalog": _read("heating", "rent")}
    )
    evals._apply_input_description_issues(
        ci,
        compiled,
        target=Path("policies/heating/grant.yaml"),
        policy_repo_root=tmp_path / "empty",
        validation_file=draft,
        pipeline=pipeline,
    )
    [issue] = ci.issues
    assert "`rent`" in issue and "`heating`" not in issue
