"""An imported module without an ``inputs:`` list still says which facts it reads.

A pair of cases may keep an imported result only when the changed fact is no input of
that result. Most modules have no ``inputs:`` list; their inputs are the names that
the formulas read and that the module does not define.
"""

import json

import pytest

from axiom_encode.harness import source_completeness as c
from axiom_encode.harness.validator_pipeline import numeric_value_is_grounded
from tests.pair_cases import pair_finding
from tests.test_judgment_assertion_bridge import (
    EXTRACT_NUMERIC_OCCURRENCES,
    IMPORTED,
    provider_input_reads,
    rule,
    rules_for,
)

CITATION = "us/statute/2/2"
SOURCE = "A household is eligible unless disabled."


def provider(*rules, **fields):
    return {"format": "rulespec/v1", "rules": list(rules), **fields}


def reads(module, name=IMPORTED):
    return c._closed_provider_input_reads(module, name, undeclared_inputs=True)


def pair_is_missing(module, *others, changed="disabled", own_rules=(), imports=()):
    """The finding on two cases that change one fact and keep the imported result.

    ``others`` are further imported modules, ``own_rules`` further rules of the
    importing module, and ``imports`` further imports that could not be read.
    """

    rules = rules_for(f"trigger and not {changed}")
    (atom,) = rules["trigger"]["metadata"]["proof"]["atoms"]
    target = atom["import"]["target"]
    targets = [target, *(f"us:statutes/4/{n}#other" for n in range(len(others)))]
    contents = [
        item if isinstance(item, str) else json.dumps(item)
        for item in (module, *others)
    ]
    digests = [c.hashlib.sha256(text.encode()).hexdigest() for text in contents]
    atom["import"]["hash"] = f"sha256:{digests[0]}"
    bindings = [
        c.ResolvedImportedExport(
            import_uri=uri,
            canonical_target=uri,
            export_name=uri.rpartition("#")[2],
            resolved_path="/provider.yaml",
            jurisdiction_root=None,
            content_sha256=digest,
            content=content,
            consumer_imports=tuple(targets),
        )
        for uri, digest, content in zip(targets, digests, contents, strict=True)
    ]
    importing = {
        "imports": [*targets, *imports],
        "rules": [*rules.values(), *own_rules],
    }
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
        imported_input_reads=c._resolved_imported_input_reads(
            rules, bindings, module=importing
        ),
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


@pytest.mark.parametrize("fields", [{}, {"inputs": [{"name": "provider_fact"}]}])
def test_a_name_that_another_file_defines_is_no_input(fields):
    """The engine reads the file and its imports with one list of names."""

    module = provider(rule(IMPORTED, "provider_fact"), **fields)
    feeding = rule("provider_fact", "not disabled")
    assert not pair_is_missing(module, own_rules=[rule("other", "not disabled")])
    assert not pair_is_missing(module, provider(rule("other", "not disabled")))
    assert pair_is_missing(module, own_rules=[feeding])
    assert pair_is_missing(module, provider(rule("other", "true"), feeding))
    assert pair_is_missing(module, provider(feeding), provider(rule("other", "true")))
    assert pair_is_missing(module, own_rules=[feeding], imports=["us:statutes/5/5#y"])
    assert pair_is_missing(module, own_rules=[{**feeding, "name": " provider_fact "}])
    assert pair_is_missing(
        module, own_rules=[{"name": "provider_fact", "kind": "parameter"}]
    )


def sets(target, value):
    """A record that puts the formula of ``value`` in the place of ``target``."""

    record = {"type": "sets", "target": target, "value": value, "authority": "state"}
    return {"name": "a_record", "kind": "source_relation", "source_relation": record}


@pytest.mark.parametrize("fields", [{}, {"inputs": [{"name": "provider_fact"}]}])
def test_a_record_that_replaces_a_rule_of_the_import(fields):
    """The engine then computes the import with a formula of another file."""

    exported = provider(rule(IMPORTED, "provider_fact"), **fields)
    inner = provider(
        rule(IMPORTED, "other_rule"), rule("other_rule", "provider_fact"), **fields
    )
    feeding, target = rule("feeding", "not disabled"), "us:statutes/3/3#"
    for module, name in ((exported, IMPORTED), (inner, "other_rule")):
        own = [feeding, sets(target + name, "us:statutes/2/2#feeding")]
        assert pair_is_missing(module, own_rules=own)
        other = [feeding, sets(target + name, "us:statutes/4/0#feeding")]
        assert pair_is_missing(module, provider(rule("other", "true"), *other))
    # A record for another rule, and a record of another type, replace nothing here.
    elsewhere = sets("us:statutes/6/6#elsewhere", "us:statutes/2/2#feeding")
    assert not pair_is_missing(exported, own_rules=[feeding, elsewhere])
    cites = sets(target + IMPORTED, "us:statutes/2/2#feeding")
    cites["source_relation"]["type"] = "implements"
    assert not pair_is_missing(exported, own_rules=[feeding, cites])


@pytest.mark.parametrize(
    "others",
    [
        {"others": ['rules: [{name: !!bool "maybe"}]']},
        {"others": ['rules: []\nx: !!int ""']},
        {"others": [provider(rule("other", "x"), imports=["us:statutes/5/5#y"])]},
        {"others": ["rules: [\n"]},
        {"others": ["rules: 1"]},
        {"others": ["rules: []\nrules: []"]},
        {"others": ["rules: [{name: on, kind: derived}]"]},
        {"own_rules": [{"name": True, "kind": "derived"}]},
        {"others": ["rules: []\nx: 1" + ":00" * 180 + ".0"]},
        {"others": ["- rules"]},
        {"imports": ["us:statutes/5/5#y"]},
        {"imports": [{"from": "us:statutes/5/5"}]},
    ],
)
def test_names_that_are_not_all_known(others):
    module = provider(rule(IMPORTED, "provider_fact"))
    others = dict(others)
    further = others.pop("others", ())
    assert pair_is_missing(module, *further, **others)
    # A list of inputs says it without the other files.
    module["inputs"] = [{"name": "provider_fact"}]
    assert not pair_is_missing(module, *further, **others)


@pytest.mark.parametrize("second", ["us:statutes/2/2", "us:statutes/4/4"])
def test_another_import_feeds_the_import_in_the_complete_check(second):
    law = "The household is eligible unless the member is disabled."
    first, member = "us:statutes/3/3", "member_is_disabled"

    def finding(formula, other):
        """``status`` has this formula; a second import defines ``other``."""

        files = {
            first: json.dumps(provider(rule("status", formula))),
            second: json.dumps(provider(rule(other, f"not {member}"))),
        }

        def used(base, name):
            digest = c.hashlib.sha256(files[base].encode()).hexdigest()
            return {
                "target": f"{base}#{name}",
                "output": name,
                "hash": f"sha256:{digest}",
            }

        rules = {
            "able": [("2020-01-01", other, "The household is eligible")],
            "household_is_eligible": f"status and not {member}",
        }
        cases = [
            ("2021", {member: value}, dict.fromkeys(rules, not value))
            for value in (False, True)
        ]
        imports = {
            "able": [used(second, other)],
            "household_is_eligible": [used(first, "status")],
        }
        return pair_finding(law, rules, cases, imports=imports, context=files)

    assert finding("filed", "other") is None
    assert finding("filed", "filed")
    assert finding(f"not {member}", "other")


def test_an_import_that_cannot_be_read_has_unknown_inputs():
    text = json.dumps(provider(rule(IMPORTED, "provider_fact")))
    assert pair_is_missing(text[:-1] + ', "x": 1' + ":00" * 180 + ".0}")


def test_without_the_importing_file_only_a_list_counts():
    rules = rules_for("trigger")
    assert set(provider_input_reads(rules).values()) == {frozenset({"provider_fact"})}


@pytest.mark.parametrize(
    "module",
    [
        provider(rule(IMPORTED, "provider_fact"), imports=["us:statutes/3/3#x"]),
        provider(rule(IMPORTED, "provider_fact"), module={"kind": "composition"}),
        provider(rule(IMPORTED, "any(people, provider_fact)")),
        provider(rule(IMPORTED, "person.provider_fact")),
        provider(rule(IMPORTED, "provider_fact and other/fact")),
        provider(rule(IMPORTED, "provider_fact and facts[0]")),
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
