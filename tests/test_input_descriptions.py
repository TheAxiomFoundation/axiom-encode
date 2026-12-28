"""Each fact that a new file asks for has a description. The law here is made up."""

from __future__ import annotations

import contextlib
import re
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
from axiom_encode.harness.validator_pipeline import ValidationResult
from axiom_encode.program_formula_use import formula_names
from axiom_encode.prompts import encoder
from tests import test_check_enforcement as enforcement
from tests import test_encode_unread_input_apply as unread
from tests import test_evals as full_run
from tests import test_generate_from_repair_candidate as repair
from tests.environment_assertions import hides_environment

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


def _requests(catalog):
    return [name for entry in catalog for name in entry["request_names"]]


def _find(content, catalog=None, labels=(), new_file=True):
    """``labels`` stand in the catalog and no formula reads them."""
    compiled = {}
    if catalog is not None:
        alone = {f"{MODULE}#input.{label}" for label in labels}
        reads = sorted({*_requests(catalog)} - alone)
        compiled = {"input_catalog": catalog, "input_reads": reads}
    return find_input_description_issues(
        content,
        module=MODULE,
        compiled=compiled,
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


@pytest.mark.parametrize("name", ["on", "off", "yes", "no"])
def test_a_listed_name_that_yaml_reads_as_true_or_false_is_let_be(name):
    fact = {"description": WORDS}
    for listed in (_file(_fact("WORD", **fact)), _file(inputs={"WORD": fact})):
        content = listed.replace("WORD", name)
        assert input_descriptions.listed_facts(yaml.safe_load(content)) == []
        assert _find(content, _read(name)) == []
        # Another fact that the list leaves out is still named.
        [issue] = _find(content, _read(name, "rent"))
        assert "doesn't list them: `rent`." in issue
    [issue] = _find(_file(), _read(name))
    assert f"doesn't list them: `{name}`." in issue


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


def test_a_label_that_no_formula_reads_is_no_fact():
    content = _file(_fact(description=WORDS))
    assert _find(content, _read("child_counts", "size"), labels=["size"]) == []
    [issue] = _find(content, _read("child_counts", "size"))
    assert issue.check == CHECK_MISSING.id and "list them: `size`." in issue


@pytest.mark.parametrize("words", [None, WORDS])
def test_a_listed_label_needs_its_words_and_is_no_unused_fact(words):
    fact = _fact("size") if words is None else _fact("size", description=words)
    found = _find(_file(fact), _read("size"), labels=["size"])
    assert _checks(found) == ([CHECK_MISSING.id] if words is None else [])


def test_a_listed_label_that_only_an_import_reads_needs_its_words():
    names = ["us-zz:policies/heating/income#input.size", f"{MODULE}#input.size"]
    catalog = [{"slot": "size", "request_names": names}]
    [issue] = _find(_file(_fact("size")), catalog, labels=["size"])
    assert issue.check == CHECK_MISSING.id and "no description: `size`." in issue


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


def _judge(tmp_path, monkeypatch, content, *, target=Path("policies/new.yaml")):
    """What the encoder's own judgement of a draft says, without engine or model."""
    monkeypatch.setattr(enforcement, "CONTENT", content)
    options = {} if target is None else {"target_relative_output": target}
    ci = ValidationResult("ci", passed=True)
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

    @hides_environment
    def validate(result, **kwargs):
        if observer := kwargs.get("validation_observer"):
            catalog = [unread._catalog_entry("heat_requested"), *extra]
            seen = unread._validation(catalog)
            seen.results["compile"].details["input_reads"] = _requests(catalog)
            observer([(Path(result.output_file), seen)])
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


BY_STATUS = (
    "snap_member_eligible",
    {"member_has_required_status", "member_is_excluded_student"},
)
BY_SIZE = ("example_amount_by_household_size", {"household_size"})
BY_CONDITION = ("example_amount", {"example_condition"})
#: The first rule of each example that reads a fact, in order, and its facts. The
#: encoder's prompt has its examples twice.
EXAMPLES = {
    "encoder": [BY_SIZE, BY_STATUS, BY_SIZE, BY_STATUS],
    "eval-openai": [BY_CONDITION, BY_STATUS],
    "eval-claude-api": [BY_CONDITION, BY_STATUS],
}
#: Results of other files in the example that imports them.
IMPORTED = {"tier_1_employee_tax", "tier_2_employee_tax"}


def test_each_example_describes_every_fact_that_it_reads(tmp_path):
    from tests.test_range_bound_prompt_rule import _copies

    copies = _copies(tmp_path)
    assert copies.keys() == EXAMPLES.keys()
    for copy, prompt in copies.items():
        examples = []
        for text in re.findall(
            r"^(?:inputs:\n(?:[ ].*\n)+)?rules:\n(?:[ ].*\n)+", prompt, re.M
        ):
            block = yaml.safe_load(text)
            rules = block["rules"]
            read = {
                name
                for rule in rules
                for version in rule.get("versions", ())
                if "formula" in version
                for name in formula_names(str(version["formula"]))
            } - {rule["name"] for rule in rules}
            read -= IMPORTED
            facts = block.get("inputs", ())
            assert read == {fact["name"] for fact in facts if fact["description"]}
            if read:
                examples.append((rules[0]["name"], read))
        assert examples == EXAMPLES[copy]


# What the formulas read: the compile step's hand-over


WAGE = f"{MODULE}#input.wage"


def _node(name, kind="input", **more):
    return {"kind": kind, "name": name, **more}


def test_the_compile_step_hands_on_what_the_formulas_read():
    grant = {
        "id": f"{MODULE}#grant",
        "name": "grant",
        "expr": _node("first"),
        "versions": [
            {"expr": {"kind": "sum_related", "value": _node("pay"), "where": None}},
            {"expr": {"kind": "add", "items": [_node("a"), _node("b", "derived")]}},
            {"expr": _node("late", "input_or_else", default={"kind": "integer"})},
            {"expr": {"kind": "input_for_year", "input": WAGE, "year": 2025}},
        ],
    }
    homes = {
        "name": f"{MODULE}#relation.homes",
        "derivation": {
            "predicate": {
                "kind": "comparison",
                "left": _node("warm"),
                "right": _node("near", "role_input", term="anchor"),
                "extra": _node("grown", "role_derived", term="candidate"),
            }
        },
    }
    program = {
        "derived": [grant, {"name": "plain", "expr": _node("bare")}],
        "relations": [homes, {"name": "all"}],
        "parameters": [{"name": "rate", "id": f"{MODULE}#rate", "indexed_by": "size"}],
    }
    reads = validator_pipeline._compiled_input_reads({"program": program})
    names = ("a", "first", "late", "near", "pay", "wage", "warm")
    own = [f"{MODULE}#input.{name}" for name in names]
    assert reads == ["bare", *own]
    assert validator_pipeline._compiled_input_reads({}) is None
    assert validator_pipeline._compiled_input_reads(None) is None


KITES = "us-zz:policies/kites/season"
OTHER = """\
format: rulespec/v1
inputs:
  - {name: wind, entity: Household, dtype: Integer, period: Month}
rules:
  - name: pay
    kind: parameter
    dtype: Money
    unit: USD
    versions: [{effective_from: '2026-01-01', formula: '7'}]
  - name: size
    kind: derived
    entity: Household
    dtype: Integer
    period: Month
    versions: [{effective_from: '2026-01-01', formula: wind + 1}]
"""
MEMBERS = {
    "name": "members",
    "kind": "data_relation",
    "data_relation": {
        "predicate": "members",
        "arity": 2,
        "arguments": ["Person", "Household"],
    },
}


@pytest.fixture
def compile_and_judge(tmp_path, real_engine):
    """The findings on a new file, from the engine's own compiled file."""

    def run(
        formula, *, label=None, imports=False, on_the_rule=False, rules=(), listed=""
    ):
        root = tmp_path / "rulespec-us" / "us-zz"
        draft = root / "policies/kites/season.yaml"
        draft.parent.mkdir(parents=True, exist_ok=True)
        draft.with_name("other.yaml").write_text(OTHER)
        version = {"effective_from": "2026-01-01", "formula": formula}
        kite = {"name": "kite", "kind": "derived", "entity": "Household"}
        kite |= {"dtype": "Money", "unit": "USD", "period": "Month"}
        kite |= version if on_the_rule else {"versions": [version]}
        found = [MEMBERS, *rules, kite]
        if label is not None:
            table = {"name": "rate", "kind": "parameter", "dtype": "Money"}
            table |= {"unit": "USD", "indexed_by": label}
            values = {"effective_from": "2026-01-01", "values": {1: 5, 30: 6}}
            found.append({**table, "versions": [values]})
        imported = ["us-zz:policies/kites/other"] if imports else None
        content = _file(imports=imported, rules=found)
        draft.write_text(content.replace("inputs: []\n", f"inputs: [{listed}]\n"))
        pipeline = validator_pipeline.ValidatorPipeline(
            policy_repo_path=root,
            axiom_rules_path=real_engine.root,
            enable_oracles=False,
            local_corpus_release=None,
        )
        compiled = pipeline._run_rulespec_compile_check(draft)
        assert compiled.passed, compiled.issues
        found = find_input_description_issues(
            draft.read_text(), module=KITES, compiled=compiled.details
        )
        assert _checks(found) in ([], [CHECK_MISSING.id])
        return re.findall(r"list them: (.*?)\.", str(found[0])) if found else []

    return run


ADULTS = {
    "name": "adults",
    "kind": "derived_relation",
    "derived_relation": {
        "arity": 2,
        "source_relation": "members",
        "current_slot": 1,
        "related_slot": 0,
    },
    "versions": [{"effective_from": "2026-01-01", "formula": "years > 17"}],
}
GROWN = {
    "name": "grown",
    "kind": "derived",
    "entity": "Person",
    "dtype": "Judgment",
    "period": "Month",
    "versions": [{"effective_from": "2026-01-01", "formula": "years > 17"}],
}
#: The ends of a pair by name: a fact of each end, and a rule of one.
BIG = {
    **ADULTS,
    "name": "big",
    "derived_relation": {
        **ADULTS["derived_relation"],
        "slot_entities": ["Person", "Household"],
    },
    "versions": [
        {
            "effective_from": "2026-01-01",
            "formula": "candidate.height > anchor.least and candidate.grown",
        }
    ],
}
#: One entry, described, whose name stands there without quotes.
ENTRY = "{name: %s, entity: Household, dtype: %s, period: %s, description: Made up.}"
MATCH = "match people:\n    colour => 1\n    _ => 2\n"


@pytest.mark.parametrize(
    ("formula", "options", "asked"),
    [
        # The engine gives the dates and the number of rows.
        ("rate[days_between(period_start, period_end)]", {"label": "period_start"}, ""),
        ("rate[len(members)]", {"label": "members"}, ""),
        ("rate[class]", {"label": "class"}, "`class`"),
        ("rate[size] + 08", {"label": "size"}, "`size`"),
        ("rate[size]", {"label": "size", "on_the_rule": True}, "`size`"),
        (MATCH, {"label": "colour"}, "`colour`, `people`"),
        # `pay` is an amount of the imported file, and here a fact of each member.
        ("sum(members.pay)", {"imports": True}, "`pay`"),
        # `size` is a rule of the imported file.
        ("rate[size]", {"label": "size", "imports": True}, ""),
        ("rate[size]", {"label": "size"}, "`size`"),
        ("rate[people]", {"label": "size"}, "`people`"),
        ("count_where(members, adult)", {}, "`adult`"),
        ("sum_where(members, wage, works)", {}, "`wage`, `works`"),
        ("len(adults)", {"rules": [ADULTS], "label": "years"}, "`years`"),
        ("(" * 151 + "size" + ")" * 151, {"label": "size"}, "`size`"),
        ("len(big)", {"rules": [GROWN, BIG]}, "`height`, `least`, `years`"),
        ("if on: 1 else: 2", {}, "`on`"),
        ("if on: 1 else: 2", {"listed": ENTRY % ("on", "Judgment", "Month")}, ""),
        ("if no: 1 else: 2", {"listed": ENTRY % ("no", "Judgment", "Month")}, ""),
        (
            "input_for_year(cost, 2025)",
            {"listed": ENTRY % ("cost", "Integer", "Year")},
            "",
        ),
    ],
)
def test_real_engine_says_what_a_formula_reads(
    compile_and_judge, formula, options, asked
):
    assert compile_and_judge(formula, **options) == ([asked] if asked else [])


# The place in `encode` again: the draft's own name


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
    catalog = _read("heating", "rent")
    details = {"input_catalog": catalog, "input_reads": _requests(catalog)}
    compiled = ValidationResult("compile", True, details=details)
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
