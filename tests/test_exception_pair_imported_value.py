"""The exception-pair finding names imported values that rules read (#2835).

A test case can't set another module's output, so a pair of cases that depends on
one may not be counted. The finding says so as a possible reason. Whether there is a
finding stays the same. The sources and modules are made up.
"""

from __future__ import annotations

import hashlib

import pytest
import yaml

from axiom_encode.checks import ValidationIssue, issue_fix_feedback
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport

CITATION = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
PROVIDER = "us:statutes/99/9998"
SOURCE = (
    "Each class of income keeps its proportion unless the terms of the trust "
    "allocate classes of income to beneficiaries."
)
GATE = "trust_is_covered"
TERMS = "trust_terms_allocate_classes_of_income_to_beneficiaries"
NOTE = " Rules here read values imported from another module: "


def _judgment(name, formula, **fields):
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": "Judgment",
        "period": "Year",
        "source": CITATION,
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
        **fields,
    }


def _issues(rules, cases, *, exports=None, local=(), provider=None, declared=(TERMS,)):
    exports = exports or [_judgment(GATE, "fact")]
    symbols = ()
    if provider is None:
        provider = yaml.safe_dump({"format": "rulespec/v1", "rules": exports})
        symbols = tuple((export["name"], provider) for export in exports)
    uris = [f"{PROVIDER}#{export['name']}" for export in exports]
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "imports": uris,
            "inputs": [
                {"name": n, "entity": "TaxUnit", "dtype": "Boolean", "period": "Year"}
                for n in (*declared, *local)
            ],
            "rules": rules,
        },
        sort_keys=False,
    )
    return sc.analyze_complete_source_unit(
        content,
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        imported_symbol_contents=symbols,
        imported_export_bindings=tuple(
            ResolvedImportedExport(
                import_uri=uri,
                canonical_target=uri,
                export_name=export["name"],
                resolved_path="/provider.yaml",
                jurisdiction_root=None,
                content_sha256=hashlib.sha256(provider.encode()).hexdigest(),
                content=provider,
                consumer_imports=tuple(uris),
            )
            for uri, export in zip(uris, exports)
        ),
    ).issues


def _finding(*args, **options):
    found = [
        issue
        for issue in _issues(*args, **options)
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]
    assert len(found) < 2
    return found[0] if found else None


def _case(inputs, outputs, period="2025"):
    return {
        "period": period,
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {
            f"{MODULE}#{key}": "holds" if value else "not_holds"
            for key, value in outputs.items()
        },
    }


def _pair(name="proportion_applies"):
    return [_case({TERMS: terms}, {name: not terms}) for terms in (False, True)]


def _rule(formula=f"{GATE} and not {TERMS}"):
    return _judgment("proportion_applies", formula)


def test_the_finding_names_the_import_as_a_possible_reason():
    finding = str(_finding([_rule()], _pair()))
    assert finding.count(NOTE) == 1
    assert f"{NOTE}`{GATE}`. A test case can't set such a value directly" in finding
    assert finding.endswith("which may be the reason here.")


def test_every_imported_value_of_a_condition_is_named_in_order():
    exports = [_judgment("trust_is_old", "fact"), _judgment(GATE, "fact")]
    rule = _rule(f"if trust_is_old: {GATE} and not {TERMS} else: false")
    assert f"{NOTE}`{GATE}`, `trust_is_old`." in _finding(
        [rule], _pair(), exports=exports
    )


def test_an_import_that_is_only_a_result_is_named():
    exports = [_judgment("imported_tax", "fact", dtype="Money")]
    rule = _judgment("tax", f"if {TERMS}: 0 else: imported_tax", dtype="Money")
    finding = _finding([rule], _pair("tax")[:1], exports=exports)
    assert f"{NOTE}`imported_tax`." in finding


@pytest.mark.parametrize(
    ("name", "condition"),
    [
        ("single", 'filing_status == "single"'),
        ("max", "max(balance, 0) > 0"),
    ],
    ids=["quoted-text", "function-name"],
)
def test_text_and_function_names_are_not_imported_values(name, condition):
    rule = _rule(f"if {condition}: not {TERMS} else: false")
    finding = _finding([rule], _pair()[:1], exports=[_judgment(name, "fact")])
    assert NOTE not in finding


def test_an_import_that_is_read_and_also_quoted_is_named():
    rule = _rule(f'if single and filing_status == "single": not {TERMS} else: false')
    finding = _finding([rule], _pair()[:1], exports=[_judgment("single", "fact")])
    assert f"{NOTE}`single`." in finding


def test_an_import_that_no_rule_reads_is_not_named():
    exports = [_judgment("trust_is_old", "fact"), _judgment(GATE, "fact")]
    finding = _finding([_rule()], _pair(), exports=exports)
    assert "trust_is_old" not in finding
    assert NOTE not in _finding([_rule(f"not {TERMS}")], _pair()[:1])


@pytest.mark.parametrize("kind", ["rule", "parameter", "input"])
def test_a_name_that_the_module_declares_is_not_called_imported(kind):
    rules = [_rule()]
    if kind == "rule":
        rules.append(_judgment(GATE, TERMS))
    if kind == "parameter":
        rules.append(_judgment(GATE, "false", kind="parameter", dtype="Boolean"))
    finding = _finding(rules, _pair()[:1], local=(GATE,) if kind == "input" else ())
    assert NOTE not in finding


def test_an_imported_constant_with_a_known_value_is_not_named():
    limit = _judgment("income_limit", "100", kind="parameter", dtype="Money")
    rule = _rule(f"trust_income < income_limit and not {TERMS}")
    assert NOTE not in _finding([rule], _pair(), exports=[limit])


CASES = {
    "pair": _pair(),
    "one-case": _pair()[:1],
    "two-years": [_pair()[0], {**_pair()[1], "period": "2026"}],
    "no-case": [],
}


@pytest.mark.parametrize("cases", CASES.values(), ids=CASES)
@pytest.mark.parametrize(
    "formula",
    [
        f"{GATE} and not {TERMS}",
        f"{GATE} and {TERMS}",
        f"not {TERMS}",
        f"if {GATE}: not {TERMS} else: false",
        f"{GATE} and (",
    ],
)
def test_only_the_note_differs_from_the_finding_without_it(monkeypatch, formula, cases):
    """The note is the whole change: patched out, the check is the one on main."""

    def shape(issues):
        return [
            (
                str(issue).partition(NOTE)[0],
                *(
                    getattr(issue, field, None)
                    for field in ("check", "subject", "expected", "found", "evidence")
                ),
            )
            for issue in issues
        ]

    new = _issues([_rule(formula)], cases)
    monkeypatch.setattr(sc, "_imported_condition_note", lambda *_: "")
    old = _issues([_rule(formula)], cases)
    assert not any(NOTE in str(issue) for issue in old)
    assert shape(new) == shape(old)


@pytest.mark.parametrize("value", ["2025-02-30", "1" + ":00" * 180 + ".0", "[" * 3000])
def test_the_note_never_reads_the_provider(value):
    provider = f"format: rulespec/v1\nrules: [{{name: {GATE}, x: {value}}}]\n"
    assert f"{NOTE}`{GATE}`." in _finding([_rule()], _pair(), provider=provider)


def test_two_versions_that_do_not_parse_as_one_text_are_read_alone():
    rule = _rule(f"local_gate and not {TERMS}")
    rule["versions"].append(
        {"effective_from": "2026-01-01", "formula": f"{GATE} or not {TERMS}"}
    )
    finding = _finding([rule], _pair()[:1], local=("local_gate",))
    assert f"{NOTE}`{GATE}`." in finding


@pytest.mark.parametrize("imports", [None, 7, [7, None, GATE], {GATE: 1}])
def test_odd_imports_add_no_note(imports):
    rules = {"proportion_applies": _rule()}
    assert sc._imported_condition_note(rules, imports, set()) == ""


@pytest.mark.parametrize("versions", [None, 7, "x", {"formula": GATE}, [None, 7]])
def test_odd_versions_add_no_note(versions):
    rules = {"proportion_applies": {**_rule(), "versions": versions}}
    imports = [f"{PROVIDER}#{GATE}"]
    assert sc._imported_condition_note(rules, imports, set()) == ""


def test_an_import_read_only_inside_arithmetic_is_left_out():
    # A known limit: the note covers conditions and plain results.
    exports = [_judgment("imported_tax", "fact", dtype="Money")]
    rule = _judgment("tax", f"if {TERMS}: 0 else: imported_tax * 2", dtype="Money")
    assert NOTE not in _finding([rule], _pair("tax")[:1], exports=exports)


def test_a_formula_that_cannot_be_read_names_nothing():
    rule = _rule('match code % "single":\n  1 => 0\n  2 => 1')
    imports = [f"{PROVIDER}#single"]
    assert sc._imported_condition_note({"rule": rule}, imports, set()) == ""


@pytest.mark.parametrize("result", ["rate * 2", "max(rate, 2)"])
def test_quoted_text_does_not_stand_in_for_a_condition(result):
    rule = _judgment(
        "tax", f'if status == "rate" and not {TERMS}: 1 else: {result}', dtype="Money"
    )
    exports = [_judgment("rate", "fact", dtype="Rate")]
    assert NOTE not in _finding([rule], _pair("tax")[:1], exports=exports)


def test_a_declared_input_with_spaces_around_its_name_is_not_called_imported():
    assert NOTE not in _finding([_rule()], _pair()[:1], local=(f" {GATE} ",))


@pytest.mark.parametrize(
    ("name", "formula"),
    [
        ("max", "if max(balance, 0) > 0: 1 else: max * 2"),
        ("rate", 'if eligible """rate""": 1 else: rate * 2'),
        ("rate", "if eligible: 1 # rate\nelse: rate * 2"),
    ],
    ids=["function-name", "comment", "line-comment"],
)
def test_each_condition_and_result_is_read_on_its_own(name, formula):
    exports = [_judgment(name, "fact", dtype="Money")]
    rule = _judgment("tax", formula, dtype="Money")
    assert NOTE not in _finding([rule], _pair("tax")[:1], exports=exports)


def test_a_comment_in_the_formula_does_not_hide_the_import():
    rule = _rule(f'{GATE} """ section 651 """ and not {TERMS} # see (a)')
    assert f"{NOTE}`{GATE}`." in _finding([rule], _pair())


@pytest.mark.parametrize("asserted", [True, False])
def test_a_rule_that_is_exactly_the_import_gives_the_condition_its_pair(asserted):
    imported, fact = "trust_terms_allocate_income", "allocation_is_in_the_terms"
    export = _judgment(imported, fact)
    provider = yaml.safe_dump({"format": "rulespec/v1", "rules": [export]})
    atom = {
        "path": "versions[0].formula",
        "kind": "import",
        "import": {
            "target": f"{PROVIDER}#{imported}",
            "output": imported,
            "hash": f"sha256:{hashlib.sha256(provider.encode()).hexdigest()}",
        },
    }
    handed_on = _judgment(TERMS, imported, metadata={"proof": {"atoms": [atom]}})
    result = _judgment("proportion_applies", f"not {TERMS}")
    cases = [
        {
            "period": "2025",
            "input": {f"{PROVIDER}#input.{fact}": terms},
            "output": {
                f"{MODULE}#proportion_applies": "not_holds" if terms else "holds",
                **(
                    {f"{MODULE}#{TERMS}": "holds" if terms else "not_holds"}
                    if asserted
                    else {}
                ),
            },
        }
        for terms in (False, True)
    ]
    finding = _finding([handed_on, result], cases, exports=[export], declared=())
    assert (finding is None) is asserted


def test_the_repair_hint_says_how_an_imported_condition_gets_its_pair():
    hint = "let a rule of its own be exactly that import"
    finding = _finding([_rule()], _pair())
    assert hint not in finding
    assert hint in "\n".join(issue_fix_feedback([finding]))
