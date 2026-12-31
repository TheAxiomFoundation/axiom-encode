"""An imported module without an ``inputs:`` list still says which facts it reads.

A pair of cases may keep an imported result only when the changed fact is no input of
that result. Most modules have no ``inputs:`` list; their inputs are the names that
the formulas read and that the module does not define.
"""

import json

import pytest

from axiom_encode.harness import source_completeness as c
from axiom_encode.harness.validator_pipeline import numeric_value_is_grounded
from tests.test_judgment_assertion_bridge import (
    EXTRACT_NUMERIC_OCCURRENCES,
    IMPORTED,
    rule,
    rules_for,
)

CITATION = "us/statute/2/2"
SOURCE = "A household is eligible unless disabled."


def provider(*rules, **fields):
    return {"format": "rulespec/v1", "rules": list(rules), **fields}


def reads(module, name=IMPORTED):
    return c._closed_provider_input_reads(module, name, undeclared_inputs=True)


def pair_is_missing(module, changed="disabled"):
    """The finding on two cases that change one fact and keep the imported result."""

    rules = rules_for(f"trigger and not {changed}")
    content = json.dumps(module)
    digest = c.hashlib.sha256(content.encode()).hexdigest()
    (atom,) = rules["trigger"]["metadata"]["proof"]["atoms"]
    atom["import"]["hash"] = f"sha256:{digest}"
    target = atom["import"]["target"]
    bindings = [
        c.ResolvedImportedExport(
            import_uri=target,
            canonical_target=target,
            export_name=IMPORTED,
            resolved_path="/provider.yaml",
            jurisdiction_root=None,
            content_sha256=digest,
            content=content,
            consumer_imports=(target,),
        )
    ]
    branches = c.recognize_source_structure(SOURCE, corpus_citation_path=CITATION)
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, changed: value},
            "output": {
                "us:statutes/2/2#trigger": "holds",
                "us:statutes/2/2#duty": "not_holds" if value else "holds",
            },
        }
        for value in (False, True)
    ]
    issues = c._companion_test_issues(
        rules,
        parameter_rules={},
        principal_rule_paths={"duty": {branch.path for branch in branches}},
        principal_formula_clause_rules={},
        formula_branches=(),
        branches=branches,
        source_text=SOURCE,
        corpus_citation_path=CITATION,
        deferred_paths=set(),
        test_cases=cases,
        extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
        numeric_value_is_grounded=numeric_value_is_grounded,
        formula_environment={},
        source_bound_constant_occurrences={},
        declared_input_names={"local_fact", changed},
        imported_input_reads=c._resolved_imported_input_reads(rules, bindings),
    )
    return any(
        getattr(issue, "check", None) == c.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        for issue in issues
    )


def test_a_fact_that_the_import_does_not_read():
    assert not pair_is_missing(provider(rule(IMPORTED, "provider_fact")))
    declared = provider(rule(IMPORTED, "provider_fact"), inputs=[{"name": "disabled"}])
    assert not pair_is_missing(declared)


@pytest.mark.parametrize(
    "rules",
    [
        [rule(IMPORTED, "provider_fact and not disabled")],
        [rule(IMPORTED, "if provider_fact: true else: disabled")],
        [rule(IMPORTED, "other_rule"), rule("other_rule", "disabled")],
    ],
)
def test_a_fact_that_the_import_reads_proves_nothing(rules):
    assert pair_is_missing(provider(*rules))


def test_a_fact_that_a_later_version_reads_proves_nothing():
    exported = rule(IMPORTED, "provider_fact")
    exported["versions"].append({"formula": "disabled"})
    assert pair_is_missing(provider(exported))


@pytest.mark.parametrize(
    "module",
    [
        provider(rule(IMPORTED, "provider_fact"), imports=["us:statutes/3/3#x"]),
        provider(rule(IMPORTED, "provider_fact"), module={"kind": "composition"}),
        provider(rule(IMPORTED, "any(people, provider_fact)")),
        provider(rule(IMPORTED, "person.provider_fact")),
        provider(rule(IMPORTED, "other_rule"), rule("other_rule", IMPORTED)),
        provider(rule("another_export", "provider_fact")),
        provider(rule(IMPORTED, "provider_fact"), rule(IMPORTED, "provider_fact")),
        *(
            provider(rule(IMPORTED, "provider_fact"), {"name": "member", "kind": kind})
            for kind in ("data_relation", "derived_relation", "source_relation", None)
        ),
    ],
)
def test_a_module_that_does_not_show_its_inputs(module):
    assert reads(module) is None
    assert pair_is_missing(module)


def test_the_inputs_are_the_names_that_the_module_does_not_define():
    module = provider(
        rule(IMPORTED, "if age >= limit: other_rule else: listed_fact"),
        rule("other_rule", "own_fact and period_start >= 2020"),
        {"name": "limit", "kind": "parameter", "versions": [{"formula": "60"}]},
        rule("unread", "unread_fact"),
        inputs=[{"name": "listed_fact"}],
    )
    assert reads(module) == {"age", "own_fact", "listed_fact"}
    # Other readers of the inputs still ask for the list.
    assert c._closed_provider_input_reads(module, IMPORTED) is None
    module["inputs"] += [{"name": "age"}, {"name": "own_fact"}]
    assert c._closed_provider_input_reads(module, IMPORTED) == reads(module)
